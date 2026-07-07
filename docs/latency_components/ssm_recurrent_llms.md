# SSM and Recurrent LLMs

## Scope

We use this profile for state-space and recurrent sequence models such as
Mamba, Mamba-2, Falcon Mamba, Codestral Mamba, Jamba, RecurrentGemma/Griffin,
Zamba, StripedHyena, Hyena, H3, S4, S5, BlackMamba, and related hybrid stacks.

The goal is to measure the latency contribution of the recurrent/state-space
mixing path separately from embeddings, normalization, FFN layers, hybrid
attention layers, and output projection. SSM models should be profiled with
separate prefill and decode phases because their scaling behavior is very
different from dense Transformer attention.

## Profiling Phases

| Phase | What it measures | Main comparison point |
|---|---|---|
| `prefill` | Full sequence processing over context length `L`, usually through a parallel scan, chunked scan, SSD kernel, FFT convolution, or recurrent kernel. | Replaces the Transformer full-attention prefill path. |
| `decode` | One-token recurrent generation after the recurrent/SSM state has been filled by the context. Average over multiple generated tokens, e.g. 10 tokens. | Replaces Transformer KV-cache decode. |
| `state_setup` | Allocation, initialization, or reshape of recurrent state tensors before prefill or decode. | Makes state overhead explicit instead of hiding it in the first token. |
| `hybrid_attention` | Optional attention layer timing for models that mix SSM/recurrent layers with full or local attention. | Needed for Jamba, Zamba, Griffin/RecurrentGemma, and similar hybrids. |

## Shared Model Components

| Component key | Component | What to time |
|---|---|---|
| `model.token_embedding` | Token embedding lookup | Input IDs to hidden-state embeddings. |
| `model.position_encoding` | Position setup | Position IDs, RoPE setup, learned positions, or no-op position handling if the model does not use explicit positions. |
| `model.cache_or_state_alloc` | State allocation | Allocation, resizing, or initialization of recurrent states, convolution states, SSM states, or hybrid attention cache. |
| `model.final_norm` | Final norm | Final RMSNorm/LayerNorm before logits. |
| `model.output_head` | Output head projection | Hidden states to vocabulary logits. |
| `model.logits_postprocess` | Logits post-processing | Sampling, argmax, top-k/top-p, temperature, or other post-logit operations. |

## Block-Level Components

| Component key | Component | What to time |
|---|---|---|
| `block.norm1` | Pre-mixer norm | RMSNorm/LayerNorm before the SSM, recurrent, Hyena, or hybrid mixer. |
| `block.norm2` | Pre-FFN norm | RMSNorm/LayerNorm before the optional FFN or gated MLP. |
| `block.residual_add` | Residual add | Residual addition around the mixer and FFN paths. |
| `block.layer_dispatch` | Hybrid layer dispatch | Conditional overhead when the model switches between SSM, attention, recurrent, and FFN-only layer types. |

## Mamba / Selective SSM Components

| Component key | Component | What to time |
|---|---|---|
| `ssm.in_projection` | Input projection | Hidden state projection into expanded SSM channels and gate branches. |
| `ssm.depthwise_conv` | Short depthwise convolution | Local convolution before the selective SSM update. |
| `ssm.conv_state_read` | Convolution state read | Read rolling convolution state during decode. |
| `ssm.conv_state_write` | Convolution state write | Update rolling convolution state during decode. |
| `ssm.param_proj` | Parameter projection | Projection that produces delta, B, C, gate, or related input-dependent SSM parameters. |
| `ssm.dt_projection` | Delta projection | Low-rank or expanded projection used to produce per-token step sizes. |
| `ssm.discretize` | State discretization | Compute discretized transition and input terms such as delta/A/B transforms. |
| `ssm.selective_scan` | Selective scan | Main Mamba-style recurrent scan during prefill. |
| `ssm.decode_state_update` | Decode state update | Per-token state transition/update during autoregressive generation. |
| `ssm.state_read` | SSM state read | Read recurrent SSM state before update. |
| `ssm.state_write` | SSM state write | Write recurrent SSM state after update. |
| `ssm.gate_activation` | Gate activation/product | SiLU/gate activation and elementwise mixing with the SSM output. |
| `ssm.out_projection` | Output projection | Projection from expanded SSM channels back to hidden size. |

## Mamba-2 / SSD Components

| Component key | Component | What to time |
|---|---|---|
| `ssm.ssd_projection` | SSD input projection | Projection into SSD inner channels, gates, and state parameters. |
| `ssm.ssd_chunk_scan` | SSD chunk scan | Chunk-local structured state-space duality computation. |
| `ssm.ssd_state_passing` | SSD state passing | Cross-chunk state propagation. |
| `ssm.ssd_state_update` | SSD decode update | One-token SSD state update during decode. |
| `ssm.ssd_combine` | SSD combine | Combine chunk outputs, states, and gates into the final mixer output. |

## Hyena / Long-Convolution Components

| Component key | Component | What to time |
|---|---|---|
| `hyena.in_projection` | Hyena input projection | Projection into Hyena order/channel branches. |
| `hyena.short_conv` | Short convolution | Local convolution or short filter path. |
| `hyena.filter_generation` | Filter generation | Generate implicit long-convolution filters. |
| `hyena.fft_forward` | FFT forward | FFT transform of sequence/filter tensors. |
| `hyena.long_conv` | Long convolution | Long convolution or frequency-domain multiply. |
| `hyena.fft_inverse` | FFT inverse | Transform long-convolution result back to sequence domain. |
| `hyena.gate_multiply` | Hyena gate/product | Multiplicative gating across Hyena branches. |
| `hyena.out_projection` | Output projection | Projection back to hidden size. |

## Recurrent / Gated-Recurrent Components

| Component key | Component | What to time |
|---|---|---|
| `recurrent.in_projection` | Recurrent input projection | Projection into recurrent update channels. |
| `recurrent.gate_projection` | Gate projection | Projection for input, forget, reset, or update gates. |
| `recurrent.state_update` | Recurrent state update | Main recurrent transition for LRUs, RG-LRUs, HGRN-style gates, or similar units. |
| `recurrent.state_read` | Recurrent state read | Read hidden/state tensors during decode. |
| `recurrent.state_write` | Recurrent state write | Write hidden/state tensors during decode. |
| `recurrent.out_projection` | Output projection | Projection from recurrent channels back to hidden size. |

## Hybrid Attention Components

Only use these rows when the SSM model contains attention layers.

| Component key | Component | What to time |
|---|---|---|
| `hybrid.attn_qkv_projection` | Hybrid QKV projection | Q/K/V projection inside attention layers embedded in an SSM stack. |
| `hybrid.attn_rope` | Hybrid RoPE | Rotary position application for hybrid attention layers. |
| `hybrid.attn_cache_read` | Hybrid KV-cache read | Read prior K/V cache for attention layers during decode. |
| `hybrid.attn_cache_write` | Hybrid KV-cache write | Append or update K/V cache for attention layers during decode. |
| `hybrid.attn_scores` | Hybrid attention scores | QK^T score computation for full or local attention layers. |
| `hybrid.attn_mask` | Hybrid attention mask | Causal, local, or block mask for hybrid attention. |
| `hybrid.attn_softmax` | Hybrid softmax | Softmax over hybrid attention scores. |
| `hybrid.attn_weighted_sum` | Hybrid weighted sum | Attention probabilities times V. |
| `hybrid.attn_out_projection` | Hybrid attention output projection | Attention output projection. |

## FFN Components

Many SSM models fold most compute into the mixer, but hybrids can still have
separate FFN or gated MLP layers. Use these keys when the architecture exposes
an FFN path.

| Component key | Component | What to time |
|---|---|---|
| `ff.linear1` | FFN up projection | First projection in a GELU-style FFN. |
| `ff.gelu` | GELU activation | GELU nonlinearity. |
| `ff.linear2` | FFN down projection | Projection back to hidden size. |
| `ff.w1_gate` | Gated FFN gate projection | Gate branch for SwiGLU/GEGLU-style FFNs. |
| `ff.w2_up` | Gated FFN up projection | Up branch for gated FFNs. |
| `ff.swiglu_act` | Gated FFN activation/product | Activation and elementwise product. |
| `ff.w3_down` | Gated FFN down projection | Projection back to hidden size. |

## Required Metadata

| Field | Notes |
|---|---|
| `model_name` | Exact model/checkpoint or synthetic shape name. |
| `ssm_family` | Mamba, Mamba-2/SSD, Hyena, S4/S5, Griffin, Jamba, Zamba, or other family. |
| `num_layers` | Needed to normalize per-layer totals. |
| `num_ssm_layers` | Count of SSM/recurrent mixer layers. |
| `num_attention_layers` | Count of hybrid attention layers, if any. |
| `hidden_size` | Main model width. |
| `intermediate_size` | Expanded mixer or FFN channel size. |
| `expand_factor` | Ratio between hidden size and SSM inner dimension. |
| `state_dim` | Main SSM/recurrent state size. |
| `num_groups` | Group count for grouped SSM parameters, if used. |
| `conv_kernel_size` | Depthwise/local convolution width. |
| `dt_rank` | Delta projection rank or setting, if exposed. |
| `chunk_size` | Chunk size for selective scan, SSD, or chunkwise recurrence. |
| `scan_kernel` | Selective scan, SSD, FFT convolution, Triton, CUDA extension, PyTorch fallback, or other kernel path. |
| `state_dtype` | dtype of recurrent state, which may differ from activation dtype. |
| `decode_state_bytes` | Recurrent/SSM state memory per sequence during decode. |
| `hybrid_layer_pattern` | Layer pattern for models with attention plus SSM/recurrent blocks. |
| `cache_mode` | SSM state, recurrent state, hybrid KV cache, paged cache, or no cache. |

## Suggested Output Metrics

| Metric | Use |
|---|---|
| `prefill_total_ms` | End-to-end full-context prefill latency. |
| `decode_ms_per_token` | Per-token latency after filling the context state. |
| `component_pct_total` | Component share inside each phase. |
| `state_bytes_per_token` | Memory comparison against Transformer KV cache. |
| `tokens_per_second` | Throughput view for long prefill or batched decode. |
| `scan_ms_per_token` | Normalized scan or SSD kernel cost. |
| `conv_ms_per_token` | Normalized local convolution cost. |

## Expected Scaling Notes

- Prefill should usually scale closer to linear in `L` than dense Transformer
  attention, but constants depend heavily on the scan, SSD, or FFT kernel.
- Decode should be mostly independent of `L` for pure SSM/recurrent layers once
  state has been filled.
- Hybrid models can reintroduce Transformer-like `L` dependence through full or
  local attention layers.
- State memory should be reported separately from KV-cache memory because pure
  SSM decode state does not grow with context length in the same way.
- Fused kernels should be labeled explicitly. A PyTorch fallback scan and a
  fused CUDA/Triton selective scan can have very different component shares.

## Recommended Figures

| Figure | Description |
|---|---|
| SSM component pie by `L` | One pie per context length for the selected SSM family and shape. |
| Prefill stacked bars | Component shares across `L`, grouped by SSM family. |
| Decode stacked bars | Per-token decode component shares after the context state is filled. |
| State memory line plot | Decode state memory versus context length compared with Transformer KV cache. |
| Kernel-path comparison | Same model/shape with fused scan, SSD, FFT, or fallback kernels when available. |

## Comparison Against Transformer Profiling

| Transformer concept | SSM/recurrent counterpart |
|---|---|
| KV-cache allocation | SSM/recurrent state allocation |
| KV-cache read/write | State read/write |
| QK^T attention scores | Scan, SSD, recurrence, or long convolution |
| Attention softmax | Usually absent for pure SSMs; only present in hybrid attention layers |
| Weighted sum with V | SSM readout, recurrent output, or long-convolution output |
| FFN projection stack | Optional FFN or gated MLP stack |
