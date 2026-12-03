"""Fused projection norms from cached per-query-head Gram matrices.

The only global output is one score per KV token.  Projection, quadratic
reduction, square root and GQA averaging stay inside one Triton program.
"""

from contextlib import nullcontext

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit(do_not_specialize=[
        "SEQ", "VS0", "VS1", "VS2", "VS3", "GS0", "GS1", "GS2",
    ])
    def _gram_vwo_l2_norm_kernel(
        V, GRAM, OUT, SEQ,
        VS0, VS1, VS2, VS3, GS0, GS1, GS2,
        KV_HEADS: tl.constexpr, DIM: tl.constexpr, GROUPS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
        V_UNIT_DIM: tl.constexpr, V_ALIGNED_ROWS: tl.constexpr,
        GRAM_CONTIGUOUS: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        tokens = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        batch_head = tl.program_id(1)
        batch = batch_head // KV_HEADS
        head = batch_head % KV_HEADS
        dims = tl.arange(0, BLOCK_D)
        value_rows = batch * VS0 + head * VS1 + tokens * VS2
        if V_ALIGNED_ROWS:
            value_rows = tl.multiple_of(value_rows, 16)
        if V_UNIT_DIM:
            value_dims = dims
        else:
            value_dims = dims * VS3
        values = tl.load(
            V + value_rows[:, None] + value_dims[None, :],
            (tokens[:, None] < SEQ) & (dims[None, :] < DIM), other=0,
        )
        values_float = values.to(tl.float32)
        norm_sum = tl.full((BLOCK_M,), 0, tl.float32)
        # Keep one Gram tile live instead of unrolling GQA groups, which can
        # multiply shared-memory use and lower occupancy for long prompts.
        for group in range(GROUPS):
            quadratic = tl.full((BLOCK_M,), 0, tl.float32)
            for column_tile in range(tl.cdiv(DIM, BLOCK_N)):
                columns = column_tile * BLOCK_N + tl.arange(0, BLOCK_N)
                if GRAM_CONTIGUOUS:
                    gram_offsets = (
                        (head * GROUPS + group) * DIM * DIM
                        + dims[:, None] * DIM + columns[None, :]
                    )
                else:
                    gram_offsets = (
                        (head * GROUPS + group) * GS0
                        + dims[:, None] * GS1 + columns[None, :] * GS2
                    )
                gram = tl.load(
                    GRAM + gram_offsets,
                    (dims[:, None] < DIM) & (columns[None, :] < DIM), other=0,
                )
                if INPUT_PRECISION == "split":
                    # Values are exact in their native format. Two native
                    # tensor-core products recover the FP32 Gram's high and
                    # low parts without TF32's repeated decomposition.
                    gram_hi = gram.to(V.dtype.element_ty)
                    gram_lo = (gram - gram_hi.to(tl.float32)).to(V.dtype.element_ty)
                    projected = tl.dot(values, gram_lo, acc=tl.dot(values, gram_hi))
                else:
                    projected = tl.dot(values_float, gram, input_precision=INPUT_PRECISION)
                if BLOCK_N == BLOCK_D:
                    output_values = values_float
                else:
                    if V_UNIT_DIM:
                        value_columns = columns
                    else:
                        value_columns = columns * VS3
                    output_values = tl.load(
                        V + value_rows[:, None] + value_columns[None, :],
                        (tokens[:, None] < SEQ) & (columns[None, :] < DIM), other=0,
                    ).to(tl.float32)
                quadratic += tl.sum(projected * output_values, axis=1)
            # Match torch's cast-before-mean semantics for grouped head norms.
            norm = tl.sqrt(tl.maximum(quadratic, 0)).to(OUT.dtype.element_ty)
            norm_sum += norm.to(tl.float32)
        tl.store(OUT + batch_head * SEQ + tokens, norm_sum / GROUPS, tokens < SEQ)


def _launch_gram_vwo_l2_norm(
    values, gram, groups, *, block_m=32, block_n=None, num_warps=4,
    input_precision="tf32x3",
):
    """Launch the fused kernel; CPU tensors are useful with Triton interpreter."""
    if triton is None:
        raise RuntimeError("Triton is required for fused Gram scoring")
    batch, kv_heads, sequence, head_dim = values.shape
    output = values.new_empty((batch, kv_heads, sequence))
    if batch == 0 or kv_heads == 0 or sequence == 0:
        return output
    block_d = max(16, triton.next_power_of_2(head_dim))
    if block_n is None:
        block_n = block_d
    guard = torch.cuda.device(values.device) if values.is_cuda else nullcontext()
    with guard:
        _gram_vwo_l2_norm_kernel[(triton.cdiv(sequence, block_m), batch * kv_heads)](
            values, gram, output, sequence, *values.stride(), *gram.stride(),
            KV_HEADS=kv_heads, DIM=head_dim, GROUPS=groups,
            BLOCK_M=block_m, BLOCK_D=block_d, BLOCK_N=block_n,
            V_UNIT_DIM=values.stride(-1) == 1,
            V_ALIGNED_ROWS=all(stride % 16 == 0 for stride in values.stride()[:-1]),
            GRAM_CONTIGUOUS=gram.is_contiguous(),
            INPUT_PRECISION=input_precision, num_warps=num_warps, num_stages=1,
        )
    return output


def gram_vwo_l2_norm(
    values, gram, groups, *, block_m=32, block_n=None, num_warps=4,
    input_precision="tf32x3",
):
    """Return ``[batch, kv_heads, sequence]`` norms using one CUDA kernel.

    ``values`` contains unrepeated KV values and ``gram`` has shape
    ``[kv_heads * groups, head_dim, head_dim]``.  FP32 Gram matrices retain
    the cached quadratic formulation's accuracy; ``tf32x3`` uses three
    tensor-core products to approximate each FP32 matrix product.  Shapes,
    batch sizes, strides and final partial token tiles are supported without
    making the prompt length a kernel compilation key.
    """
    if values.ndim != 4 or not isinstance(groups, int) or groups < 1:
        raise ValueError("Expected 4D values and a positive integer GQA group count")
    _, kv_heads, _, head_dim = values.shape
    if head_dim < 1 or gram.shape != (kv_heads * groups, head_dim, head_dim):
        raise ValueError("Projection Gram matrices do not match the values")
    if values.device != gram.device or not values.is_cuda:
        raise ValueError("Fused Gram scoring requires tensors on the same CUDA device")
    if values.dtype not in (torch.float16, torch.bfloat16, torch.float32) or gram.dtype != torch.float32:
        raise ValueError("Fused Gram scoring requires FP16/BF16/FP32 values and FP32 Gram matrices")
    if input_precision == "split" and values.dtype == torch.float32:
        raise ValueError("Split Gram products require native FP16 or BF16 values")
    if block_m < 16 or block_m & (block_m - 1):
        raise ValueError("block_m must be a power of two of at least 16")
    if block_n is not None and (block_n < 16 or block_n & (block_n - 1)):
        raise ValueError("block_n must be a power of two of at least 16")
    if num_warps not in (4, 8, 16):
        raise ValueError("num_warps must be 4, 8 or 16")
    if input_precision not in ("tf32x3", "ieee", "tf32", "split"):
        raise ValueError("Unsupported dot input precision")
    if input_precision == "split" and values.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Split-Gram products require FP16 or BF16 values")
    return _launch_gram_vwo_l2_norm(
        values, gram, groups, block_m=block_m, block_n=block_n, num_warps=num_warps,
        input_precision=input_precision,
    )
