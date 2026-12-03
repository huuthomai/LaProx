"""Official LaProx implementation of per-head ``||V W_o||_2`` scores.

For one query head, ``||v W||_2**2 = v (W W.T) v.T``.  The head-sized
Gram matrix removes the model-width projected-value temporary and most of the
projection work.  Square roots are taken before averaging GQA groups, matching
the LaProx score definition. The default FP16/BF16 CUDA inference path fuses
the contraction, norm and GQA mean into one measured/tuned Triton kernel.
CPU, double precision and gradient-enabled calls retain a PyTorch fallback.
Accumulation is float32 (float64 for double inputs), so results need not be
bit-identical to a projection rounded to fp16/bf16 first.
"""

from functools import lru_cache

import torch

from laprox.scoring_direct import direct_vwo_l2_norm
from laprox.scoring_gram import gram_vwo_l2_norm, triton


_NORM_CHUNK_TOKENS = 4096


@lru_cache(maxsize=None)
def _cuda_capability(device_index):
    return torch.cuda.get_device_capability(device_index)


def _select_backend(values, weight, backend):
    if backend not in ("auto", "torch", "triton_gram", "triton_direct"):
        raise ValueError(f"Unknown LaProx scoring backend: {backend}")
    if backend == "torch":
        return "torch"
    cuda_supported = (
        values.is_cuda and triton is not None
        and values.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype == values.dtype and values.shape[-1] <= 128
        and not (torch.is_grad_enabled() and (values.requires_grad or weight.requires_grad))
    )
    if cuda_supported:
        cuda_supported = _cuda_capability(values.device.index)[0] >= 8
    if backend == "auto":
        return "triton_gram" if cuda_supported else "torch"
    if backend != "torch" and not cuda_supported:
        raise ValueError("Triton scoring requires inference on CUDA with FP16/BF16 heads of dimension <= 128")
    return backend


def _gram_launch_options(sequence):
    # Measured on GPU 1 (RTX 6000 Ada), with Mistral/Llama Hq32/Hkv8/D128.
    # Use a small tile for short prompts to keep enough independent programs.
    if sequence <= 256:
        return dict(block_m=16, num_warps=4, input_precision="split")
    if sequence <= 2048:
        return dict(block_m=32, block_n=64, num_warps=4, input_precision="split")
    if sequence <= 8192:
        return dict(block_m=64, block_n=64, num_warps=4, input_precision="split")
    return dict(block_m=64, num_warps=4, input_precision="split")


def build_vwo_gram(o_proj_weight, head_dim):
    """Return ``[query_heads, head_dim, head_dim]`` projection Gram matrices."""
    if o_proj_weight.ndim != 2 or head_dim <= 0 or o_proj_weight.shape[1] % head_dim:
        raise ValueError("Output projection must contain complete attention heads")
    dtype = torch.float64 if o_proj_weight.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=o_proj_weight.device.type, enabled=False):
        weights = o_proj_weight.to(dtype).transpose(0, 1).reshape(
            -1, head_dim, o_proj_weight.shape[0]
        )
        return torch.bmm(weights, weights.transpose(1, 2))


def grouped_vwo_l2_norm(values, o_proj_weight, num_key_value_groups, *, gram=None, backend="auto"):
    """Compute mean per-query-head projection norms without repeating GQA values.

    ``values`` is ``[batch, kv_heads, sequence, head_dim]`` and the output is
    ``[batch, kv_heads, sequence]`` in the values' dtype.  Sequence chunks bound
    the fallback scratch allocation independently of prompt length. ``gram`` can be
    reused while the output projection remains unchanged.
    """
    if values.ndim != 4 or num_key_value_groups < 1:
        raise ValueError("Expected 4D values and a positive GQA group count")
    batch, kv_heads, sequence, head_dim = values.shape
    query_heads = kv_heads * num_key_value_groups
    if o_proj_weight.ndim != 2 or o_proj_weight.shape[1] != query_heads * head_dim:
        raise ValueError("Output projection dimensions do not match the KV heads")
    if values.device != o_proj_weight.device:
        raise ValueError("Values and output projection must be on the same device")
    if sequence == 0:
        return values.new_empty((batch, kv_heads, 0))
    if gram is not None and gram.requires_grad and torch.is_grad_enabled():
        if backend == "auto":
            backend = "torch"
        elif backend != "torch":
            raise ValueError("Triton scoring does not support gradients through a supplied Gram matrix")
    backend = _select_backend(values, o_proj_weight, backend)
    if backend == "triton_direct":
        return direct_vwo_l2_norm(values, o_proj_weight, num_key_value_groups,
                                 block_m=128, block_n=64, num_warps=4, num_stages=3,
                                 fuse_gqa=False)
    if gram is None:
        gram = build_vwo_gram(o_proj_weight, head_dim)
    if gram.shape != (query_heads, head_dim, head_dim) or gram.device != values.device:
        raise ValueError("Projection Gram matrices do not match the values")
    if backend == "triton_gram":
        return gram_vwo_l2_norm(values, gram, num_key_value_groups,
                               **_gram_launch_options(sequence))
    dtype = torch.float64 if values.dtype == torch.float64 or gram.dtype == torch.float64 else torch.float32
    grouped_gram = gram.to(dtype).reshape(1, kv_heads, num_key_value_groups, head_dim, head_dim)
    chunks = []
    with torch.autocast(device_type=values.device.type, enabled=False):
        for start in range(0, sequence, _NORM_CHUNK_TOKENS):
            chunk = values[:, :, start:start + _NORM_CHUNK_TOKENS].to(dtype).unsqueeze(2)
            projected = torch.matmul(chunk, grouped_gram)
            if torch.is_grad_enabled():
                quadratic = (projected * chunk).sum(dim=-1)
            else:
                quadratic = projected.mul_(chunk).sum(dim=-1)
            # The original projection path also rounds individual head norms
            # before averaging query heads belonging to one KV head.
            norms = quadratic.clamp_min_(0).sqrt_().to(values.dtype).mean(dim=2)
            chunks.append(norms)
            del projected, quadratic, chunk
    return torch.cat(chunks, dim=-1)


def vwo_l2_norm(values, module, *, backend=None):
    """Evaluate a module's norms, caching Gram matrices during inference only.

    Tensor identity, mutation version, placement and layout are checked before
    reuse.  The cache is rebuilt after parameter replacement, in-place weight
    updates, dtype conversion or device movement.  Gradient-enabled execution
    computes fresh matrices, avoiding stale autograd graphs.
    ``backend`` overrides ``module.config.laprox_scoring_backend``; its default
    "auto" uses fused Triton Gram scoring on supported CUDA inference tensors.
    """
    weight = module.o_proj.weight
    if backend is None:
        backend = getattr(module, "_laprox_scoring_backend", None)
    if backend is None:
        backend = getattr(getattr(module, "config", None), "laprox_scoring_backend", "auto")
    backend = _select_backend(values, weight, backend)
    if backend == "triton_direct":
        return grouped_vwo_l2_norm(values, weight, module.num_key_value_groups, backend=backend)
    cache_allowed = not torch.is_grad_enabled() and not getattr(module, "training", True)
    try:
        version = weight._version
    except RuntimeError:
        # Inference-created tensors do not have a version counter.
        version = None
        cache_allowed = False
    key = (
        id(weight), weight.data_ptr(), version, weight.device, weight.dtype,
        tuple(weight.shape), tuple(weight.stride()), values.shape[-1],
    )
    cached = getattr(module, "_laprox_vwo_gram_cache", None) if cache_allowed else None
    if cached is None or cached[0] != key:
        gram = build_vwo_gram(weight, values.shape[-1])
        if cache_allowed:
            module._laprox_vwo_gram_cache = (key, gram)
    else:
        gram = cached[1]
    return grouped_vwo_l2_norm(
        values, weight, module.num_key_value_groups, gram=gram, backend=backend
    )
