# Latency Component Docs

This folder contains Markdown references for the model types in the latency study. Each file focuses on the components we plan to time, with enough surrounding context to make the profiler plan easy to discuss and implement later.

## Files

| File | Use |
|---|---|
| [Transformer LLMs](./transformer_llms.md) | Dense decoder-only Transformer baselines and common open LLM families. |
| [Linear Attention LLMs](./linear_attention_llms.md) | Linear, retention, DeltaNet, RWKV, and other efficient-attention LLMs. |
| [SSM and Recurrent LLMs](./ssm_recurrent_llms.md) | Full latency profile for Mamba, Mamba-2, Hyena, Griffin/RecurrentGemma, and hybrid SSM stacks. |
| [Vision Transformers and ViTs](./vision_transformers_vits.md) | ViT-style image encoders and related large vision models. |
| [MoE and Sparse LLMs](./moe_sparse_llms.md) | Sparse routing and expert components used by several LLM families. |

## Common Run Metadata

Record these fields for every run:

| Field | Why it matters |
|---|---|
| `model_name` | Identifies the checkpoint or architecture variant. |
| `architecture_family` | Groups results by Transformer, linear attention, SSM, ViT, or MoE. |
| `batch_size` | Affects GEMM shape, memory pressure, and throughput. |
| `input_length` | Primary scaling variable for prefill. |
| `generated_tokens` | Primary scaling variable for decode. |
| `dtype` | Changes kernel choice and memory bandwidth. |
| `device` | Required for comparing CPU/GPU or hardware generations. |
| `warmup_runs` / `measured_runs` | Keeps timing methodology reproducible. |
| `cache_mode` | Distinguishes no cache, standard KV cache, paged cache, recurrent state, or SSM state. |
