# MoE and Sparse LLMs

## Scope

We use this file as an add-on for models with sparse routing or expert FFNs, including Mixtral, DeepSeek-V3/R1, Jamba, Qwen3-Next, Kimi Linear, MiniMax-M1, BlackMamba, and related MoE hybrids.

## Profiled Components

| Component key | Component | What to time |
|---|---|---|
| `moe.router_logits` | Router logits | Router projection from token hidden states to expert scores. |
| `moe.topk_select` | Top-k expert selection | Top-k selection, routing probabilities, and expert assignment. |
| `moe.dispatch` | Token dispatch / permutation | Gather, sort, scatter, or all-to-all movement of tokens to experts. |
| `moe.expert_ffn` | Expert FFN compute | Per-expert MLP/SwiGLU computation for selected tokens. |
| `moe.combine` | Expert combine / scatter back | Combine expert outputs and restore original token order. |
| `moe.load_balance_stats` | Load-balance accounting | Auxiliary routing stats if computed during inference. |
| `moe.all_to_all` | Cross-device all-to-all | Communication latency for expert parallel serving. |
| `moe.expert_imbalance` | Expert imbalance stats | Token distribution across experts. |

## Useful Metadata

| Field | Notes |
|---|---|
| `num_experts` | Total experts available. |
| `top_k` | Number of active experts per token. |
| `active_parameters` | Better latency predictor than total parameters for sparse models. |
| `tokens_per_expert` | Required for diagnosing routing imbalance. |
| `expert_parallel_size` | Needed when experts are sharded across devices. |
| `dispatch_impl` | Sort/gather, scatter, all-to-all, or fused routing path. |
| `base_architecture` | Transformer, linear-attention, SSM, or hybrid backbone. |
