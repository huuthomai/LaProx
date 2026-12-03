"""Generation helpers that avoid computing discarded prompt logits."""


def generate_last_token_logits(model, *args, **kwargs):
    """Project only the last prompt token, then remove the hook before decoding.

    Ordinary forward calls and training are unchanged. The first language-model
    head call in generate is prefill; subsequent calls use the unmodified head.
    """
    head = model.get_output_embeddings()
    if head is None or model.training:
        return model.generate(*args, **kwargs)

    def last_prompt_token(module, inputs):
        handle.remove()
        hidden_states = inputs[0]
        if hidden_states.ndim == 3 and hidden_states.shape[1] > 1:
            return (hidden_states[:, -1:, :],) + inputs[1:]
        return inputs

    handle = head.register_forward_pre_hook(last_prompt_token)
    try:
        return model.generate(*args, **kwargs)
    finally:
        handle.remove()
