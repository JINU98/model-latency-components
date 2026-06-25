# SSM and Recurrent LLMs

## Scope

We use this file for Mamba, Mamba-2, Falcon Mamba, Codestral Mamba, Jamba, RecurrentGemma/Griffin, Zamba, StripedHyena, Hyena, H3, S4, S5, BlackMamba, and other state-space or recurrent sequence models.

## Profiled Components

| Component key | Component | What to time |
|---|---|---|
| `model.token_embedding` | Token embedding lookup | Input ID to hidden-state embedding lookup. |
| `model.position_encoding` | Position/RoPE setup | Position IDs or position embedding setup, if used. |
| `model.final_norm` | Final norm | Final normalization before logits. |
| `model.output_head` | Output head projection | Hidden states to vocabulary logits. |
| `model.cache_or_state_alloc` | Cache/state allocation | Allocation or resizing of SSM/recurrent state tensors. |
| `ssm.in_projection` | SSM input projection | Project hidden states into SSM/gate/intermediate channels. |
| `ssm.depthwise_conv` | Depthwise convolution | Short local convolution before recurrent SSM update. |
| `ssm.param_proj` | SSM parameter projection | Generate delta, B, C, and gate parameters from activations. |
| `ssm.discretize` | Delta/A discretization | Compute discretized state transition terms. |
| `ssm.selective_scan` | Selective scan / recurrence | Main scan over sequence or decode-time state update. |
| `ssm.ssd` | Structured state-space duality kernel | Mamba-2 SSD or equivalent block-dual scan. |
| `ssm.state_read_write` | Recurrent state read/write | Read and write recurrent state during decode. |
| `ssm.out_projection` | SSM output projection | Project SSM intermediate channels back to hidden size. |
| `ssm.gate_activation` | SSM gate activation/product | Apply SiLU/gate and elementwise mixing. |
| `hybrid.attention_layer` | Hybrid attention layer | Full or local attention layer embedded in a hybrid SSM stack. |
| `hybrid.layer_type_overhead` | Hybrid dispatch overhead | Wrapper or conditional overhead around mixed layer types. |
| `hyena.filter_generation` | Hyena filter generation | Generate long convolution filters. |
| `hyena.long_conv` | Long convolution | FFT or implicit long convolution sequence mixing. |

## Useful Metadata

| Field | Notes |
|---|---|
| `state_dim` | Main SSM state size. |
| `conv_kernel_size` | Explains local convolution cost. |
| `chunk_size` | Needed for scan/SSD kernels. |
| `scan_kernel` | Record selective scan, SSD, FFT, or custom kernel path. |
| `decode_state_bytes` | Direct comparison point to Transformer KV-cache memory. |
| `hybrid_layer_pattern` | Required for Jamba, Zamba, RecurrentGemma, and similar hybrids. |
