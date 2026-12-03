# Paged attention in nano-vLLM

This note walks through the paged attention path: how the KV cache is laid out,
which index tensors describe it, and what `nanovllm/layers/attention.py` does on
each step. It is meant to be read with the code open; every claim below maps to a
line in `attention.py`, `model_runner.py` or `block_manager.py`.

## Why pages

A naive KV cache reserves `max_model_len` slots per sequence, so memory is sized
for the worst case and mostly idle. Paged attention instead splits the cache into
fixed-size blocks (`kvcache_block_size`, a multiple of 256) and gives each
sequence a *block table* that maps its logical block index to a physical block
id. Blocks are allocated on demand by `BlockManager`, so a sequence only owns the
pages its current length actually needs.

## Storage layout

`ModelRunner.allocate_kv_cache` reserves one tensor for the whole engine and then
hands each layer a view of it, so the cache is sized exactly once at startup:

```python
block_bytes = 2 * num_hidden_layers * block_size * num_kv_heads * head_dim * dtype.itemsize
num_kvcache_blocks = int(total * gpu_memory_utilization - used - peak + current) // block_bytes
kv_cache = torch.empty(2, num_hidden_layers, num_kvcache_blocks, block_size, num_kv_heads, head_dim)
```

Each `Attention` module then receives two 4-D views:

| tensor | shape | meaning |
| --- | --- | --- |
| `k_cache` | `[num_blocks, block_size, num_kv_heads, head_dim]` | keys, one page per entry of the first dim |
| `v_cache` | same | values |

A token in logical block `b` at offset `o` inside that block lives at

```
slot = b * block_size + o
```

and its `num_kv_heads * head_dim` floats start at `slot * (num_kv_heads * head_dim)`.
That flattening is why `store_kvcache` requires
`k_cache.stride(1) == num_kv_heads * head_dim`: the kernel treats the 4-D view as
a 2-D `[num_blocks * block_size, D]` table.

## The four index tensors

They are rebuilt every step in `ModelRunner.prepare_prefill` / `prepare_decode`
and published through `nanovllm/utils/context.py`.

| tensor | shape | role |
| --- | --- | --- |
| `slot_mapping` | `[num_tokens]` int32 | where the K/V computed *in this forward pass* must be written; `-1` means "skip this token" |
| `block_tables` | `[num_seqs, max_blocks]` int32 | logical block index to physical block id, padded with `-1` |
| `context_lens` | `[num_seqs]` int32 | tokens already in the cache per sequence (decode only) |
| `cu_seqlens_q/k` | `[num_seqs + 1]` int32 | varlen boundaries for prefill, in tokens |

`slot_mapping` is the one that differs sharply between the two phases:

- **Prefill** covers the token range `[num_cached_tokens, end)`. The builder walks
  the blocks that range touches and emits one slot per token, so a chunk that
  starts in the middle of a block still maps to the right offset.
- **Decode** writes a single token per sequence, so it is just
  `block_table[-1] * block_size + last_block_num_tokens - 1`.

`-1` is not an error marker; it is how the CUDA-graph path keeps shapes static.
The graph buffers are sized for the largest captured batch, the first `bs` entries
are overwritten and the tail stays `-1`, which the store kernel turns into an
early return.

## Write path: `store_kvcache`

The Triton kernel launches one program per token, grid `(N,)`. Each program

1. loads `slot_mapping[idx]` and returns immediately when it is `-1`;
2. loads `D = num_kv_heads * head_dim` contiguous floats of K and V for that token;
3. stores them to `slot * D + arange(D)` in the two cache tensors.

There is no bounds check and no index arithmetic beyond the multiply, so the
Python wrapper asserts the layout it relies on (last dim contiguous, head stride
equal to `head_dim`, `slot_mapping.numel() == N`) before launching.

The write always runs **before** attention. Decode reads the cache *including* the
token written in the same call, so a store issued after the kernel would make the
current token attend to a stale slot.

## Read path

`Attention.forward` branches once on `context.is_prefill`.

**Prefill, no cached prefix.** `block_tables` is `None` because every key the
kernel needs is the freshly projected `k`/`v`, passed directly as varlen tensors
with `cu_seqlens_*`. Nothing is read back from the cache; the store is still
issued so later decode steps can find these tokens.

**Prefill with a cached prefix.** `prepare_prefill` sets `cu_seqlens_k[-1] >
cu_seqlens_q[-1]` whenever part of the prompt is already cached, and passes
`block_tables`. The call then swaps `k, v = k_cache, v_cache` and lets
`flash_attn_varlen_func` gather the prefix through the block table, so the chunk
attends to cached pages plus its own new slots in one kernel.

**Decode.** `flash_attn_with_kvcache` takes `q` reshaped to
`[batch, 1, heads, dim]`, the full cache views, `cache_seqlens=context_lens` and
the block table. The kernel reads `context_lens[i]` keys per sequence and appends
the current token at the slot written above.

## Invariants worth remembering

- `block_size` stays a multiple of 256; `Config` rejects other values because the
  flash-attention kernels assume it.
- `k_cache`/`v_cache` are empty `torch.tensor([])` placeholders until
  `allocate_kv_cache` binds them, hence the `numel()` guard in `forward`. Warmup
  runs the model before any cache exists, and the guard is what keeps that path
  valid.
- Padding with `-1` appears in both `slot_mapping` and `block_tables`; anything
  that copies these tensors must preserve it.
- With tensor parallelism each rank owns `num_key_value_heads // world_size` KV
  heads, so `D` shrinks per rank while every rank keeps a full copy of the block
  tables.
- `Sequence.block_size` is a class attribute; code building slots in a spawned
  worker must see the same value as rank 0.

## Where to look

| concept | file |
| --- | --- |
| cache allocation, slot and block-table construction, CUDA-graph buffers | `nanovllm/engine/model_runner.py` |
| block reuse, prefix-cache hashing, reference counts | `nanovllm/engine/block_manager.py` |
| per-step index tensors | `nanovllm/utils/context.py` |
| store kernel and the two attention calls | `nanovllm/layers/attention.py` |
