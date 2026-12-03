"""Load only the Llama/Mistral implementations needed by SnapKV and LaProx."""

from importlib import import_module


_LLAMA_PATCHES = {
    "laprox": {
        "LlamaModel.forward": "llama_model_laprox.adaptive_llama_model_forward_laprox",
        "LlamaFlashAttention2.forward": "llama_model_laprox.adaptive_llama_flash_attn2_forward_laprox",
    },
    "snapkv": {
        "LlamaModel.forward": "llama_model_laprox.llama_model_forward_laprox",
        "LlamaFlashAttention2.forward": "llama_model_baseline.llama_attn_forward_snapkv",
    },
}

_MISTRAL_PATCHES = {
    "laprox": {
        "MistralModel.forward": "mistral_model_laprox.adaptive_mistral_model_forward_laprox",
        "MistralFlashAttention2.forward": "mistral_model_laprox.adaptive_mistral_attn_forward_laprox",
    },
    "snapkv": {
        "MistralModel.forward": "mistral_model_laprox.mistral_model_forward_laprox",
        "MistralFlashAttention2.forward": "mistral_model_baseline.mistral_attn_forward_snapkv",
    },
}


def _load_implementation(reference, family, method):
    module_name, name = reference.rsplit(".", 1)
    module_path = f"laprox.{module_name}"
    try:
        module = import_module(module_path)
    except ModuleNotFoundError as error:
        if error.name != module_path:
            raise
        raise NotImplementedError(
            f"{family} method {method!r} requires missing module {module_path}"
        ) from error
    try:
        return getattr(module, name)
    except AttributeError as error:
        raise NotImplementedError(
            f"{family} method {method!r} requires missing implementation {module_path}.{name}"
        ) from error


def _replace(family, method, methods, prepare=None):
    method = method.lower()
    if method == "fullkv":
        return
    if method not in methods:
        raise ValueError(f"Unsupported {family} compression method: {method}")

    references = dict(methods[method])
    if prepare is not None:
        target, reference = prepare
        references[target] = reference
    # Resolve every implementation and target before changing transformer classes.
    implementations = {
        target: _load_implementation(reference, family, method)
        for target, reference in references.items()
    }
    modeling = import_module(f"transformers.models.{family}.modeling_{family}")
    replacements = []
    for target, implementation in implementations.items():
        class_name, attribute = target.split(".")
        replacements.append((getattr(modeling, class_name), attribute, implementation))
    for model_class, attribute, implementation in replacements:
        setattr(model_class, attribute, implementation)
    print(f"Using {method}!")


def replace_llama(method, model_name=None):
    _replace("llama", method, _LLAMA_PATCHES, prepare=(
        "LlamaForCausalLM.prepare_inputs_for_generation",
        "llama_model.prepare_inputs_for_generation_llama_new",
    ))


def replace_mistral(method):
    _replace("mistral", method, _MISTRAL_PATCHES, prepare=(
        "MistralForCausalLM.prepare_inputs_for_generation",
        "mistral_model.prepare_inputs_for_generation_mistral_new",
    ))


def replace_model(model_type, method, model_name=None):
    """Patch Llama/Mistral eviction methods; FullKV keeps any model unchanged."""
    if method.lower() == "fullkv":
        return
    if model_type == "llama":
        return replace_llama(method, model_name=model_name)
    if model_type == "mistral":
        return replace_mistral(method)
    raise ValueError(f"Unsupported model type {model_type!r} for method {method!r}; expected llama or mistral")
