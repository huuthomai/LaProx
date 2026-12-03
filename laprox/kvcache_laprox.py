"""Dense SnapKV caches and global, cascading LaProx prefill eviction."""

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from transformers.cache_utils import Cache, DynamicCache

from laprox.utils_laprox import adjust_budgets


class LaProxCache(Cache):
    """
    Dense KV storage used by SnapKV during prefill and decoding.

    It stores the Key and Value states as a list of tensors, one for each layer. The expected shape for each tensor is
    `[batch_size, num_heads, seq_len, head_dim]`.
    """

    def __init__(self) -> None:
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []
        self._seen_tokens = 0  # Used in `generate` to keep tally of how many tokens the cache has seen
        self.pref_scores = []
        self.evict_scores = []
        self.layer_budget = []

    def __len__(self):
        """
        Support for backwards-compatible `past_key_value` length, e.g. `len(past_key_value)`. This value corresponds
        to the number of layers in the model.
        """
        return len(self.key_cache)

    def __iter__(self):
        """
        Support for backwards-compatible `past_key_value` iteration, e.g. `for x in past_key_value:` to iterate over
        keys and values
        """
        for layer_idx in range(len(self)):
            yield (self.key_cache[layer_idx], self.value_cache[layer_idx])

    def __getitem__(self, layer_idx: int) -> List[Tuple[torch.Tensor]]:
        """
        Support for backwards-compatible `past_key_value` indexing, e.g. `past_key_value[0][0].shape[2]` to get the
        sequence length.
        """
        if layer_idx < len(self):
            return (self.key_cache[layer_idx], self.value_cache[layer_idx])
        else:
            raise KeyError(f"Cache only has {len(self)} layers, attempted to access layer with index {layer_idx}")

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Updates the cache with the new `key_states` and `value_states` for the layer `layer_idx`.

        Parameters:
            key_states (`torch.Tensor`):
                The new key states to cache.
            value_states (`torch.Tensor`):
                The new value states to cache.
            layer_idx (`int`):
                The index of the layer to cache the states for.
            cache_kwargs (`Dict[str, Any]`, `optional`):
                Additional arguments for the cache subclass. No additional arguments are used in `LaProxCache`.

        Return:
            A tuple containing the updated key and value states.
        """
        # Update the number of seen tokens
        if layer_idx == 0:
            self._seen_tokens += key_states.shape[-2]

        # Update the cache
        if len(self.key_cache) <= layer_idx:
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)

        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def update_score(
        self,
        pref_score: torch.Tensor,
        evict_score: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    ):
        self.pref_scores.append(pref_score)
        self.evict_scores.append(evict_score)

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Returns the sequence length of the cached states. A layer index can be optionally passed."""
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]

    def get_max_length(self) -> Optional[int]:
        """Returns the maximum sequence length of the cached states. LaProxCache does not have a maximum length."""
        return None

    def to_legacy_cache(self) -> Tuple[Tuple[torch.Tensor], Tuple[torch.Tensor]]:
        """Converts the `LaProxCache` instance into the its equivalent in the legacy cache format. Used for
        backward compatibility."""
        legacy_cache = ()
        for layer_idx in range(len(self)):
            legacy_cache += ((self.key_cache[layer_idx], self.value_cache[layer_idx]),)
        return legacy_cache

    @classmethod
    def from_legacy_cache(cls, past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None) -> "LaProxCache":
        """Converts a cache in the legacy cache format into an equivalent `LaProxCache`. Used for
        backward compatibility."""
        cache = cls()
        if past_key_values is not None:
            for layer_idx in range(len(past_key_values)):
                key_states, value_states = past_key_values[layer_idx]
                cache.update(key_states, value_states, layer_idx)
        return cache

    @classmethod
    def from_dynamic_cache(cls, past_key_values: Optional[DynamicCache] = None) -> "LaProxCache":
        cache = cls()
        if past_key_values is not None:
            cache.key_cache = past_key_values.key_cache
            cache.value_cache = past_key_values.value_cache

        return cache


class LaProxPrefillKVCache:
    def __init__(
        self,
        method=None,
        cache_size=512,
        window_size=512,
        k_seq_dim=2,
        v_seq_dim=2,
        num_heads=32,
        num_layers=32,
    ):
        self.method        = method
        self.window_size   = window_size
        self.total_size    = (cache_size-window_size) * num_layers
        self.cache_size    = cache_size
        self.k_seq_dim     = k_seq_dim
        self.v_seq_dim     = v_seq_dim
        self.num_heads     = num_heads
        self.num_layers    = num_layers
        if method == "laprox" and (window_size < 0 or cache_size < window_size):
            raise ValueError("LaProx requires 0 <= window_size <= cache_size")

        # Per-layer metadata for packed variable-length attention.
        self.head_lens     = [None] * self.num_layers
        self.max_seqlen_k  = [0]    * self.num_layers
        self.klen_sum      = [0]    * self.num_layers
        self.cu_klen       = [0]    * self.num_layers
        self.cu_qlen       = [0]    * self.num_layers
        self.cu_offset     = [None] * self.num_layers
        self.cu_headlens   = [None] * self.num_layers

    def __call__(self, past_key_values, seq_len):
        if self.method == "laprox":
            return self._evict_laprox_cache(past_key_values, seq_len)

        pref_scores = past_key_values.pref_scores

        # Higher max score means attentions are local (focus on some specific tokens) -> require less budget
        layer_scores = [score for score in pref_scores]
        assert all(x != 0 and not math.isinf(x) for x in layer_scores)
        layer_budgets = [int(score / sum(layer_scores) * self.total_size) for score in layer_scores]
        layer_budgets = adjust_budgets(layer_budgets, self.total_size, seq_len-self.window_size)

        # Cascade: Help to reduce peak memory usage
        # Later layers will take budget, so previous layers will be pruned further
        layer_idx = 0
        for budget in layer_budgets:
            if budget >= seq_len - self.window_size:
                budget = seq_len - self.window_size
            past_key_values = self.evict_layer_kvcache(past_key_values, layer_idx, budget)
            past_key_values.layer_budget[layer_idx] = budget
            layer_idx += 1

        return past_key_values

    def _evict_laprox_cache(self, past_key_values, seq_len):
        """Keep the global top-K historical tokens after every prefill layer.

        K is fixed for the whole model. Adding a layer can only raise the cutoff,
        so previous layers can be pruned again without keeping their full KV.
        Recent-window tokens are reserved separately for every KV head.
        """
        num_seen = len(past_key_values.evict_scores)
        if not num_seen:
            return past_key_values
        if num_seen > self.num_layers:
            raise ValueError("More prefill score layers than configured num_layers")

        window_size = min(self.window_size, seq_len)
        score_lengths = [score.numel() for score in past_key_values.evict_scores]
        for keys in past_key_values.key_cache[:num_seen]:
            if keys.ndim == 4 and keys.shape[0] != 1:
                raise ValueError("LaProx variable-length caching requires batch size 1")

        first_keys = past_key_values.key_cache[0]
        if first_keys.ndim == 4:
            num_kv_heads = first_keys.shape[1]
        else:
            num_kv_heads = self.head_lens[0].numel()

        global_capacity = self.total_size * num_kv_heads
        if sum(score_lengths) <= global_capacity:
            # Prefixes below the model-wide budget need no selection or revisits.
            for layer_idx in range(num_seen):
                if past_key_values.key_cache[layer_idx].ndim == 4:
                    self._pack_laprox_layer(past_key_values, layer_idx, None, window_size)
            return past_key_values

        # Only scores cross devices when the model is split across GPUs.
        selection_device = past_key_values.evict_scores[-1].device
        if global_capacity == 0:
            selected = torch.empty(0, dtype=torch.int64, device=selection_device)
            head_counts = torch.zeros(num_seen, num_kv_heads, dtype=torch.int32, device=selection_device)
            summaries = [(0, 0)] * num_seen
        else:
            all_scores = torch.cat([
                score.reshape(-1).to(selection_device)
                for score in past_key_values.evict_scores
            ])
            threshold = torch.topk(all_scores, global_capacity, sorted=False).values.min()
            above = all_scores > threshold
            # Resolve ties in layer/head/token order to enforce the memory cap.
            # Keep the cutoff accounting on-device instead of synchronizing its
            # count, then performing a second dynamic nonzero for the ties.
            tied = all_scores == threshold
            remaining = global_capacity - above.sum()
            keep = above | (tied & (tied.cumsum(0) <= remaining))
            selected = keep.nonzero(as_tuple=True)[0]
            del all_scores, above, tied, keep

            history_lens = []
            for layer_idx in range(num_seen):
                keys = past_key_values.key_cache[layer_idx]
                if keys.ndim == 4:
                    lengths = torch.full((num_kv_heads,), keys.shape[2] - window_size,
                                         dtype=torch.int64, device=selection_device)
                else:
                    lengths = self.head_lens[layer_idx].to(selection_device, dtype=torch.int64) - window_size
                history_lens.append(lengths)
            # One global head-count pass replaces per-head sum().item() calls.
            head_ends = torch.cat(history_lens).cumsum(0)
            selected_heads = torch.bucketize(selected, head_ends, right=True)
            head_counts = torch.bincount(selected_heads, minlength=num_seen * num_kv_heads)
            head_counts = head_counts.view(num_seen, num_kv_heads).to(torch.int32)
            summaries = torch.stack((head_counts.sum(1), head_counts.amax(1)), dim=1).tolist()

        offset = selected_offset = 0
        for layer_idx, (kept_count, max_kept) in enumerate(summaries):
            keys = past_key_values.key_cache[layer_idx]
            if keys.ndim == 4 or kept_count != score_lengths[layer_idx]:
                layer_selected = selected[selected_offset:selected_offset + kept_count] - offset
                self._pack_laprox_layer(
                    past_key_values, layer_idx, layer_selected, window_size,
                    head_counts[layer_idx], max_kept,
                )
            offset += score_lengths[layer_idx]
            selected_offset += kept_count
        return past_key_values

    def _set_varlen_metadata(self, layer_idx, head_lens, device, total_length=None, max_length=None):
        """Describe the packed KV-head sequences consumed by varlen attention."""
        lengths = torch.as_tensor(head_lens, dtype=torch.int32, device=device)
        self.head_lens[layer_idx] = lengths
        self.klen_sum[layer_idx] = int(lengths.sum().item()) if total_length is None else total_length
        self.max_seqlen_k[layer_idx] = int(lengths.max().item()) if max_length is None else max_length
        self.cu_headlens[layer_idx] = lengths.cumsum(0, dtype=torch.int32)
        self.cu_klen[layer_idx] = torch.cat([
            lengths.new_zeros(1), self.cu_headlens[layer_idx]
        ])
        if self.cu_offset[layer_idx] is None:
            offsets = torch.arange(lengths.numel() + 1, dtype=torch.int32, device=device)
            self.cu_qlen[layer_idx] = offsets.clone()
            self.cu_offset[layer_idx] = offsets
            self.layer_qlens = lengths.new_ones(lengths.numel())
            self.qlen_sum = lengths.numel()
            self.cu_head_offset = offsets[1:]

    def _pack_laprox_layer(self, past_key_values, layer_idx, keep, window_size,
                           head_counts=None, max_kept=None):
        """Prune dense or already-packed KV directly, preserving token order."""
        keys = past_key_values.key_cache[layer_idx]
        values = past_key_values.value_cache[layer_idx]
        scores = past_key_values.evict_scores[layer_idx].reshape(-1)
        if keys.ndim == 4:
            if keys.shape[0] != 1:
                raise ValueError("LaProx variable-length caching requires batch size 1")
            num_heads, seq_len = keys.shape[1:3]
            head_lens = torch.full((num_heads,), seq_len, dtype=torch.int32, device=keys.device)
            expected_scores = num_heads * (seq_len - window_size)
            if expected_scores < 0 or expected_scores != scores.numel():
                raise ValueError("LaProx scores do not match historical KV lengths")
            if keep is None:
                # No selected tokens are lost here; a strided dense head layout
                # can be copied directly to the final packed layout in one op.
                past_key_values.key_cache[layer_idx] = keys[0].reshape(-1, keys.shape[-1])
                past_key_values.value_cache[layer_idx] = values[0].reshape(-1, values.shape[-1])
                past_key_values.evict_scores[layer_idx] = scores
                past_key_values.layer_budget[layer_idx] = seq_len - window_size
                self._set_varlen_metadata(layer_idx, head_lens, keys.device,
                                          num_heads * seq_len, seq_len)
                return
        elif keys.ndim == 2 and self.head_lens[layer_idx] is not None:
            head_lens = self.head_lens[layer_idx]
            num_heads = head_lens.numel()
            expected_scores = keys.shape[0] - num_heads * window_size
            if keep is None:
                return
        else:
            raise ValueError("Expected dense or initialized packed LaProx KV cache")

        if expected_scores < 0 or expected_scores != scores.numel():
            raise ValueError("LaProx scores do not match historical KV lengths")
        keep = keep.to(keys.device)
        indices = keep.nonzero(as_tuple=True)[0] if keep.dtype == torch.bool else keep
        if keys.ndim == 2 and indices.numel() == scores.numel():
            return

        score_ends = (head_lens - window_size).cumsum(0)
        selected_heads = torch.bucketize(indices, score_ends, right=True)
        if head_counts is None:
            head_counts = torch.bincount(selected_heads, minlength=num_heads).to(torch.int32)
            max_kept = int(head_counts.max().item())
        else:
            head_counts = head_counts.to(keys.device)
        row_indices = indices + selected_heads * window_size
        if window_size:
            # History and window destinations are disjoint, so merge the two
            # ordered segments with linear scatters instead of sorting KV rows.
            packed_rows = row_indices.new_empty(indices.numel() + num_heads * window_size)
            history_positions = torch.arange(indices.numel(), device=keys.device) + selected_heads * window_size
            packed_rows.scatter_(0, history_positions, row_indices)
            window_offsets = torch.arange(window_size, device=keys.device)
            window_rows = head_lens.cumsum(0)[:, None] - window_size + window_offsets
            window_positions = (head_counts + window_size).cumsum(0)[:, None] - window_size + window_offsets
            packed_rows.scatter_(0, window_positions.reshape(-1), window_rows.reshape(-1))
            row_indices = packed_rows

        if keys.ndim == 4:
            # Advanced indexing respects dense projection strides without making
            # a full contiguous KV copy before gathering the retained rows.
            heads = torch.div(row_indices, seq_len, rounding_mode="floor")
            positions = row_indices.remainder(seq_len)
            new_keys = keys[0, heads, positions]
            new_values = values[0, heads, positions]
        else:
            new_keys = keys.index_select(0, row_indices)
            new_values = values.index_select(0, row_indices)
        past_key_values.key_cache[layer_idx] = new_keys
        past_key_values.value_cache[layer_idx] = new_values
        past_key_values.evict_scores[layer_idx] = scores.index_select(0, indices)
        past_key_values.layer_budget[layer_idx] = indices.numel() // num_heads
        self._set_varlen_metadata(layer_idx, head_counts + window_size, keys.device,
                                  new_keys.shape[0], max_kept + window_size)

    def evict_layer_kvcache(self, past_key_values, layer_idx, budget):
        bsz, num_key_value_heads, seq_len, head_dim = past_key_values.key_cache[layer_idx].shape
        hh_score = past_key_values.evict_scores[layer_idx]

        if budget > hh_score.shape[-1]:
            budget = hh_score.shape[-1]

        indices = hh_score.topk(budget, dim=-1).indices
        hh_score_compress = hh_score.gather(dim=2, index=indices)
        past_key_values.evict_scores[layer_idx] = hh_score_compress

        indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)

        k_past_compress = past_key_values.key_cache[layer_idx][:, :, :-self.window_size, :].gather(dim=2, index=indices)
        v_past_compress = past_key_values.value_cache[layer_idx][:, :, :-self.window_size, :].gather(dim=2, index=indices)
        k_cur = past_key_values.key_cache[layer_idx][:, :, -self.window_size:, :]
        v_cur = past_key_values.value_cache[layer_idx][:, :, -self.window_size:, :]
        key_states = torch.cat([k_past_compress, k_cur], dim=2)
        value_states = torch.cat([v_past_compress, v_cur], dim=2)
        
        past_key_values.key_cache[layer_idx] = key_states
        past_key_values.value_cache[layer_idx] = value_states

        return past_key_values
