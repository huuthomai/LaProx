"""Append generated KV to packed heads without a device-wide synchronization."""

from contextlib import nullcontext

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit(do_not_specialize=["NROWS"])
    def _append_packed_kernel(
        K, V, NEW_K, NEW_V, CU, OUT_K, OUT_V,
        NROWS,
        DIM: tl.constexpr, HEADS: tl.constexpr,
        KS0: tl.constexpr, KS1: tl.constexpr,
        VS0: tl.constexpr, VS1: tl.constexpr,
        NKS0: tl.constexpr, NKS1: tl.constexpr,
        NVS0: tl.constexpr, NVS1: tl.constexpr,
        BLOCK_ROWS: tl.constexpr, BLOCK_DIM: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        columns = tl.arange(0, BLOCK_DIM)
        valid_rows = rows < NROWS
        # Packed head h starts at cu[h] + h after one token is appended
        # to each preceding head. Compute the head only once per output row.
        heads = tl.full((BLOCK_ROWS,), 0, tl.int32)
        for head in tl.static_range(1, HEADS):
            heads += (rows >= tl.load(CU + head) + head).to(tl.int32)
        insertion_rows = tl.load(CU + heads + 1, valid_rows, other=0) + heads
        insert = rows == insertion_rows
        old_rows = rows - heads
        valid = valid_rows[:, None] & (columns[None, :] < DIM)
        old_mask = valid & ~insert[:, None]
        new_mask = valid & insert[:, None]

        old_k = tl.load(K + old_rows[:, None] * KS0 + columns[None, :] * KS1, old_mask, other=0)
        old_v = tl.load(V + old_rows[:, None] * VS0 + columns[None, :] * VS1, old_mask, other=0)
        new_k = tl.load(NEW_K + heads[:, None] * NKS0 + columns[None, :] * NKS1, new_mask, other=0)
        new_v = tl.load(NEW_V + heads[:, None] * NVS0 + columns[None, :] * NVS1, new_mask, other=0)
        output = rows[:, None] * DIM + columns[None, :]
        tl.store(OUT_K + output, tl.where(insert[:, None], new_k, old_k), valid)
        tl.store(OUT_V + output, tl.where(insert[:, None], new_v, old_v), valid)


def _launch_append(keys, values, new_keys, new_values, cu_klen):
    """Launch one fused copy/append kernel on the tensors' current CUDA stream."""
    heads, head_dim = new_keys.shape
    rows = keys.shape[0] + heads
    output_keys = keys.new_empty((rows, head_dim))
    output_values = values.new_empty((rows, head_dim))
    guard = torch.cuda.device(keys.device) if keys.is_cuda else nullcontext()
    with guard:
        _append_packed_kernel[(triton.cdiv(rows, 16),)](
            keys, values, new_keys, new_values, cu_klen, output_keys, output_values,
            rows, head_dim, heads,
            *keys.stride(), *values.stride(), *new_keys.stride(), *new_values.stride(),
            BLOCK_ROWS=16, BLOCK_DIM=triton.next_power_of_2(head_dim), num_warps=4,
        )
    return output_keys, output_values


def append_packed_kv(keys, values, new_keys, new_values, head_lens, cu_klen):
    """Append one token per KV head; CPU and missing-Triton paths use PyTorch.

    Existing packed tensors are [sum(head_lens), head_dim], new tensors are
    [kv_heads, head_dim], and cu_klen is the int32 prefix sum of head_lens.
    No metadata values are read back to the CPU. NROWS is a runtime kernel
    argument, so increasing the cache on each decode step does not recompile it.
    """
    tensors = (keys, values, new_keys, new_values)
    if any(tensor.ndim != 2 for tensor in tensors):
        raise ValueError("Packed KV append requires two-dimensional tensors")
    if keys.shape != values.shape or new_keys.shape != new_values.shape or keys.shape[1] != new_keys.shape[1]:
        raise ValueError("Incompatible packed KV tensor shapes")
    if any(tensor.device != keys.device or tensor.dtype != keys.dtype for tensor in tensors):
        raise ValueError("Packed KV tensors must share a device and dtype")
    heads, head_dim = new_keys.shape
    if heads == 0 or head_dim == 0 or head_lens.numel() != heads or cu_klen.numel() != heads + 1:
        raise ValueError("Packed KV metadata does not match the heads")
    if head_lens.dtype != torch.int32 or cu_klen.dtype != torch.int32:
        raise ValueError("Packed KV metadata must use int32")
    if head_lens.device != keys.device or cu_klen.device != keys.device or not cu_klen.is_contiguous():
        raise ValueError("Packed KV metadata must be on the cache device with contiguous offsets")
    if keys.is_cuda and triton is not None:
        return _launch_append(keys, values, new_keys, new_values, cu_klen)

    # A tensor-only fallback also avoids the old extension's global sync.
    rows = torch.arange(keys.shape[0] + heads, device=keys.device)
    ends = cu_klen[1:].to(torch.int64) + torch.arange(1, heads + 1, device=keys.device)
    head_ids = torch.bucketize(rows, ends, right=True)
    insert = rows == cu_klen[head_ids + 1] + head_ids
    source = torch.where(insert, keys.shape[0] + head_ids, rows - head_ids)
    return (
        torch.cat((keys, new_keys)).index_select(0, source),
        torch.cat((values, new_values)).index_select(0, source),
    )
