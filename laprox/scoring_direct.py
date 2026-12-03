"""Fused ``mean_g ||V W_o[g]||_2`` using direct tensor-core projection.

This is the direct-projection alternative to the cached Gram implementation.
It keeps projection tiles in registers, shares values between GQA heads, and
stores only the final ``[batch, kv_heads, sequence]`` norms.  Importing this
module does not require Triton or a working CUDA runtime.
"""

from contextlib import nullcontext

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:

    @triton.jit(do_not_specialize=[
        "SEQLEN", "stride_v_batch", "stride_v_head", "stride_v_token",
        "stride_v_dim", "stride_w_output", "stride_w_input",
    ])
    def _direct_vwo_l2_norm_kernel(
        V, W, OUT,
        SEQLEN,
        stride_v_batch, stride_v_head, stride_v_token, stride_v_dim,
        stride_w_output, stride_w_input,
        KV_HEADS: tl.constexpr,
        GROUPS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        OUTPUT_DIM: tl.constexpr,
        FUSE_GQA: tl.constexpr,
        V_DIM_UNIT: tl.constexpr,
        V_TOKEN_DENSE: tl.constexpr,
        W_INPUT_UNIT: tl.constexpr,
        W_OUTPUT_DENSE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        token = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        batch_head = tl.program_id(1)
        if FUSE_GQA:
            batch = batch_head // KV_HEADS
            kv_head = batch_head % KV_HEADS
            first_query_head = kv_head * GROUPS
            groups_to_reduce: tl.constexpr = GROUPS
        else:
            batch = batch_head // (KV_HEADS * GROUPS)
            first_query_head = batch_head % (KV_HEADS * GROUPS)
            kv_head = first_query_head // GROUPS
            groups_to_reduce: tl.constexpr = 1
        dims = tl.arange(0, BLOCK_D)
        columns = tl.arange(0, BLOCK_N)
        v_dim_stride = 1 if V_DIM_UNIT else stride_v_dim
        v_token_stride = HEAD_DIM if V_TOKEN_DENSE else stride_v_token
        w_input_stride = 1 if W_INPUT_UNIT else stride_w_input
        w_output_stride = KV_HEADS * GROUPS * HEAD_DIM if W_OUTPUT_DENSE else stride_w_output

        v = tl.load(
            V + batch * stride_v_batch + kv_head * stride_v_head
            + token[:, None] * v_token_stride + dims[None, :] * v_dim_stride,
            (token[:, None] < SEQLEN) & (dims[None, :] < HEAD_DIM),
            other=0,
        )
        grouped_norm = tl.full((BLOCK_M,), 0, tl.float32)
        for group in range(groups_to_reduce):
            query_head = first_query_head + group
            norm_squared = tl.full((BLOCK_M,), 0, tl.float32)
            for start_n in range(tl.cdiv(OUTPUT_DIM, BLOCK_N)):
                output_columns = start_n * BLOCK_N + columns
                w = tl.load(
                    W + output_columns[None, :] * w_output_stride
                    + (query_head * HEAD_DIM + dims[:, None]) * w_input_stride,
                    (dims[:, None] < HEAD_DIM)
                    & (output_columns[None, :] < OUTPUT_DIM),
                    other=0,
                )
                projected = tl.dot(v, w)
                norm_squared += tl.sum(projected * projected, axis=1)
            # Individual query-head norms are rounded before the GQA mean,
            # matching the rounding order of the existing LaProx score.
            norm = tl.sqrt(norm_squared).to(V.dtype.element_ty).to(tl.float32)
            grouped_norm += norm
        tl.store(
            OUT + batch_head * SEQLEN + token,
            (grouped_norm / groups_to_reduce).to(V.dtype.element_ty),
            token < SEQLEN,
        )


def _validate(values, weight, groups):
    if values.ndim != 4 or not isinstance(groups, int) or groups < 1:
        raise ValueError("Expected 4D values and a positive integer GQA group count")
    batch, kv_heads, sequence, head_dim = values.shape
    if head_dim < 1:
        raise ValueError("The attention head dimension must be positive")
    if weight.ndim != 2 or weight.shape[1] != kv_heads * groups * head_dim:
        raise ValueError("Output projection dimensions do not match the KV heads")
    if weight.shape[0] < 1:
        raise ValueError("The projection output dimension must be positive")
    if values.device != weight.device:
        raise ValueError("Values and output projection must be on the same device")
    if values.dtype not in (torch.float16, torch.bfloat16) or weight.dtype != values.dtype:
        raise TypeError("The direct Triton projection requires matching fp16/bf16 inputs")
    return batch, kv_heads, sequence, head_dim


def _default_config(values):
    """Conservative launch defaults; benchmarks may supply each setting."""
    _, _, sequence, head_dim = values.shape
    capability = torch.cuda.get_device_capability(values.device) if values.is_cuda else None
    if capability == (8, 0):
        if head_dim <= 64:
            return 128, 64, 4, 3
        if sequence <= 1024:
            return 128, 32, 4, 3
        return 128, 128, 8, 3
    if capability == (8, 6):
        return (128, 64, 4, 3) if head_dim <= 64 else (128, 32, 4, 2)
    return 32, 32, 4, 1


def _launch_direct_vwo_l2_norm(
    values, weight, groups, *, block_m=None, block_n=None,
    num_warps=None, num_stages=None, fuse_gqa=True,
):
    """Launch helper, also usable with CPU tensors under TRITON_INTERPRET=1.

    The block/configuration arguments are explicit so benchmark callers can
    compare launch settings without adding a tuning pass to every evaluation.
    """
    batch, kv_heads, sequence, head_dim = _validate(values, weight, groups)
    if triton is None:
        raise RuntimeError("Triton is required for direct projection scoring")
    output_heads = kv_heads if fuse_gqa else kv_heads * groups
    output = values.new_empty((batch, output_heads, sequence))
    if output.numel() == 0:
        return output if fuse_gqa else output.reshape(batch, kv_heads, groups, sequence).mean(2)
    defaults = _default_config(values)
    block_m = defaults[0] if block_m is None else block_m
    block_n = defaults[1] if block_n is None else block_n
    num_warps = defaults[2] if num_warps is None else num_warps
    num_stages = defaults[3] if num_stages is None else num_stages
    for name, value in (("block_m", block_m), ("block_n", block_n)):
        if not isinstance(value, int) or value < 16 or value & (value - 1):
            raise ValueError(f"{name} must be a power of two of at least 16")
    if num_warps not in (4, 8):
        raise ValueError("num_warps must be 4 or 8")
    if not isinstance(num_stages, int) or num_stages < 1:
        raise ValueError("num_stages must be a positive integer")
    # Respect the input device without initializing CUDA for interpreter tests.
    context = torch.cuda.device(values.device) if values.is_cuda else nullcontext()
    with context:
        _direct_vwo_l2_norm_kernel[(triton.cdiv(sequence, block_m), batch * output_heads)](
            values, weight, output, sequence,
            *values.stride(), *weight.stride(),
            KV_HEADS=kv_heads,
            GROUPS=groups,
            HEAD_DIM=head_dim,
            OUTPUT_DIM=weight.shape[0],
            FUSE_GQA=fuse_gqa,
            V_DIM_UNIT=values.stride(3) == 1,
            V_TOKEN_DENSE=values.stride(2) == head_dim,
            W_INPUT_UNIT=weight.stride(1) == 1,
            W_OUTPUT_DENSE=weight.stride(0) == weight.shape[1],
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=max(16, triton.next_power_of_2(head_dim)),
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return output if fuse_gqa else output.reshape(batch, kv_heads, groups, sequence).mean(2)


def direct_vwo_l2_norm(
    values, weight, groups, *, block_m=None, block_n=None,
    num_warps=None, num_stages=None, fuse_gqa=True,
):
    """Return GQA-averaged projection norms using a fused CUDA Triton kernel.

    ``values`` has shape ``[B, Hkv, S, D]``, ``weight`` is the unmodified linear
    projection weight ``[output_dim, Hkv * groups * D]``.  Both must have the same
    fp16/bf16 dtype; arbitrary positive tensor strides and prompt tails are
    supported.  Projection dot products and squared norms accumulate in fp32.
    No tensor of projected values is allocated and no Gram matrix is needed.
    ``fuse_gqa=False`` uses one query head per program, like the original
    reference kernel, and averages its norms in a separate Torch operation.
    """
    if not values.is_cuda:
        raise ValueError("Direct Triton projection scoring requires CUDA tensors")
    return _launch_direct_vwo_l2_norm(
        values, weight, groups, block_m=block_m, block_n=block_n,
        num_warps=num_warps, num_stages=num_stages, fuse_gqa=fuse_gqa,
    )
