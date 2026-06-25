# Linear Attention LLMs

## Scope

We use this file for efficient-attention and recurrent-attention LLMs such as Qwen3-Next, Kimi Linear, MiniMax-M1, Phi-4 mini flash reasoning, RetNet, TransNormerLLM, GLA, HGRN2, Based, Performer, Linear Transformer, and RWKV.

## Profiled Components

| Component key | Component | What to time |
|---|---|---|
| `model.token_embedding` | Token embedding lookup | Input ID to hidden-state embedding lookup. |
| `model.position_encoding` | Position/RoPE setup | Position IDs, RoPE table lookup, or position embedding addition when used. |
| `model.final_norm` | Final norm | Final normalization before logits. |
| `model.output_head` | Output head projection | Hidden states to vocabulary logits. |
| `model.cache_or_state_alloc` | Cache/state allocation | Allocation or resizing of recurrent state, linear-attention state, or KV-like state. |
| `lin_attn.q_proj` | Q projection | Projection into query representation. |
| `lin_attn.k_proj` | K projection | Projection into key/state representation. |
| `lin_attn.v_proj` | V projection | Projection into value representation. |
| `lin_attn.feature_map` | Kernel/feature transform | Feature map or normalization transform used to linearize attention. |
| `lin_attn.gate_proj` | Gate projection | Gate computation controlling state updates. |
| `lin_attn.state_update` | Linear attention state update | Recurrent KV/state update for current token or chunk. |
| `lin_attn.chunk_scan` | Chunkwise scan / parallel prefix | Parallel scan or chunked recurrence during prefill. |
| `lin_attn.denominator` | Denominator / normalizer | Normalization factor for kernelized attention, where applicable. |
| `lin_attn.out_projection` | Output projection | Project linear-attention output back to hidden size. |
| `lin_attn.short_conv` | Short convolution / local mixing | Depthwise or short convolution before global mixing. |
| `lin_attn.local_attention` | Local softmax attention | Local/sliding-window attention used alongside linear attention. |
| `retnet.retention_decay` | Retention decay weights | Decay factors and multi-scale retention weights. |
| `retnet.parallel_retention` | Parallel retention | Retention computation during prefill. |
| `rwkv.time_mix` | RWKV time mix | Mix current and previous token channels. |
| `rwkv.wkv_update` | RWKV WKV update | Weighted key-value recurrent state update. |
| `rwkv.channel_mix` | RWKV channel mix | RWKV channel-mixing feed-forward block. |

## Useful Metadata

| Field | Notes |
|---|---|
| `state_size` | Core recurrent-state dimension. |
| `feature_dim` | Kernel feature dimension for linearized attention. |
| `chunk_size` | Required for chunked scan or block recurrence. |
| `mode` | Record recurrent decode, chunked prefill, or parallel prefill. |
| `local_window` | Needed when a model mixes local attention with linear attention. |
| `uses_moe` | Important for Qwen3-Next, Kimi Linear, and MiniMax-style models. |
