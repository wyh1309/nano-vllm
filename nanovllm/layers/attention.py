"""Paged attention: writes the new K/V pages, then reads the whole cache.

The cache is not allocated here. `ModelRunner.allocate_kv_cache` reserves one
tensor for the engine and binds `k_cache` / `v_cache` on every attention layer as
4-D views of it:

    [num_blocks, block_size, num_kv_heads, head_dim]

A token's key lives at the flat slot `block_table[b] * block_size + offset`, so
the store kernel may treat the view as a 2-D table whose rows are
D = num_kv_heads * head_dim wide. See docs/paged_attention.md for the layout and
for how the index tensors are built each step.
"""

import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context


# One program per token: `idx` indexes the token, not the slot. A slot of -1 is
# padding left by the CUDA-graph buffers for rows beyond the real batch, and is
# skipped instead of written. Both caches are addressed as [slots, D].
@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    """Scatter this batch's K/V into the paged cache.

    `key` and `value` are [num_tokens, num_kv_heads, head_dim]; the kernel reads
    D contiguous floats per token, hence the stride asserts below. `slot_mapping`
    holds one destination slot per token and may contain -1 for padded rows.
    """
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):
    """Attention over a paged KV cache; one implementation for prefill and decode."""

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        # Placeholders until allocate_kv_cache binds the per-layer views; forward()
        # tests numel() so warmup can run before any cache exists.
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        # Write before reading: decode reads the cache back in this same call, so
        # the current token has to be stored first.
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.is_prefill:
            if context.block_tables is not None:    # prefix cache
                # Part of the prompt is already cached, so read keys/values from
                # the paged cache and let the block table span prefix and chunk.
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:    # decode
            # One token per sequence: the query becomes [batch, 1, heads, dim] and
            # the kernel gathers context_lens[i] cached keys per row.
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables, 
                                        softmax_scale=self.scale, causal=True)
        return o
