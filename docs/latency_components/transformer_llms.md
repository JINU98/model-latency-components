# Transformer LLMs

## Scope

We use this file for dense decoder-only Transformer baselines such as GPT, Phi, LLaMA, Gemma, OPT, Qwen, Mistral, Pythia, OLMo, Falcon, and similar models.

## Profiled Components

| Component key | Component | What to time |
|---|---|---|
| `model.token_embedding` | Token embedding lookup | Input ID to hidden-state embedding lookup. |
| `model.position_encoding` | Position/RoPE setup | Position IDs, RoPE table lookup, or position embedding addition. |
| `block.norm1` | Pre-attention norm | RMSNorm/LayerNorm before attention. |
| `attn.q_proj` | Q projection | Hidden states to query heads. |
| `attn.k_proj` | K projection | Hidden states to key heads. |
| `attn.v_proj` | V projection | Hidden states to value heads. |
| `attn.qkv_projection` | Fused QKV projection | Fused fallback when split Q/K/V projections are not exposed. |
| `attn.apply_rope` | Apply RoPE | Rotary position transform on Q and K tensors. |
| `attn.cache_read` | KV cache read | Read prior K/V tensors during decode. |
| `attn.cache_concat` | KV cache concat/write | Append current K/V tensors or update paged cache. |
| `attn.gqa_expand` | GQA/MQA expand | Repeat or broadcast KV heads to match Q heads. |
| `attn.matmul_qk` | QK^T matmul | Attention score matrix computation. |
| `attn.apply_causal_mask` | Causal/local mask | Apply causal, sliding-window, or sparse mask. |
| `attn.softmax` | Softmax | Normalize attention scores. |
| `attn.weighted_sum` | Weighted sum | Attention probabilities times V. |
| `attn.out_projection` | Attention output projection | Project concatenated heads back to hidden size. |
| `block.norm2` | Pre-FFN norm | RMSNorm/LayerNorm before FFN. |
| `ff.linear1` | FFN up projection | First projection in GELU-style FFN. |
| `ff.gelu` | GELU activation | GELU nonlinearity. |
| `ff.linear2` | FFN down projection | Projection back to hidden size. |
| `ff.w1_gate` | SwiGLU gate projection | Gate branch for SwiGLU FFN. |
| `ff.w2_up` | SwiGLU up projection | Up branch for SwiGLU FFN. |
| `ff.swiglu_act` | SwiGLU activation/product | Activation and elementwise product. |
| `ff.w3_down` | SwiGLU down projection | Projection back to hidden size. |
| `block.residual_add` | Residual add | Residual addition around attention and FFN. |
| `model.proj_in` | Extra input projection | Architecture-specific input projection, such as OPT-style paths. |
| `model.proj_out` | Extra output projection | Architecture-specific output projection. |
| `model.final_norm` | Final norm | Final normalization before logits. |
| `model.output_head` | Output head projection | Hidden states to vocabulary logits. |
| `model.logits_postprocess` | Logits post-processing | Sampling, top-k/top-p, temperature, penalties, or argmax. |

## Useful Metadata

| Field | Notes |
|---|---|
| `num_layers` | Needed to normalize per-layer totals. |
| `hidden_size` | Drives projection and FFN shapes. |
| `num_attention_heads` | Drives Q head count. |
| `num_key_value_heads` | Separates MHA, GQA, and MQA. |
| `head_dim` | Affects attention score and value matmul cost. |
| `ffn_intermediate_size` | Explains FFN projection cost. |
| `attention_window` | Required for sliding-window models. |
| `cache_mode` | Standard KV cache, paged cache, or no cache. |
