# Model Latency

This repository is a lightweight reference for planning operation-level latency
analysis across model families. It captures the components we intend to measure,
the metadata needed to make results comparable, and now includes an initial
synthetic profiler for SSM/recurrent LLMs.

## Shared Google Files

Google Sheet URL: [https://docs.google.com/spreadsheets/d/1INm0pb-a2i5R58Su28tTbu1fwPN9XHuAKm9IdiYYuQE/edit?usp=sharing](https://docs.google.com/spreadsheets/d/1INm0pb-a2i5R58Su28tTbu1fwPN9XHuAKm9IdiYYuQE/edit?usp=sharing)

Google Doc URL: [https://docs.google.com/document/d/1wiqS4GRhBjD8qhhdfnfHbDT4-S9T3_wz3eQyRkB_M4k/edit?usp=sharing](https://docs.google.com/document/d/1wiqS4GRhBjD8qhhdfnfHbDT4-S9T3_wz3eQyRkB_M4k/edit?usp=sharing)

The sheet is the easiest place to scan the full taxonomy across model families. The doc contains the full project overview, navigation, common metadata, and all profiled component tables in a shareable narrative format. The Markdown files in this repo are the GitHub-readable version of the same component planning material.

## Quick Summary

We are defining the latency-analysis scope before implementing profiler hooks. The current focus is on component-level timing targets for:

- Transformer-based LLMs
- linear attention and recurrent-attention LLMs
- SSM and recurrent LLMs
- Vision Transformers and ViT-style vision models
- MoE and sparse expert layers

Each model-family document includes:

- the model scope,
- the individual components we plan to time,
- and useful run metadata for comparing latency results.

Component keys are written in a profiler-friendly style, such as `attn.matmul_qk`, `lin_attn.state_update`, `ssm.selective_scan`, and `vit.patch_embed`, so they can later map directly to timing scopes in code.

## Repository Navigation

| Document | Purpose |
|---|---|
| [Latency Components Index](docs/latency_components/README.md) | Entry point for all component lists. |
| [Transformer LLMs](docs/latency_components/transformer_llms.md) | Components for dense decoder-only Transformer models. |
| [Linear Attention LLMs](docs/latency_components/linear_attention_llms.md) | Components for linear, retention, DeltaNet, RWKV, and related efficient-attention models. |
| [SSM and Recurrent LLMs](docs/latency_components/ssm_recurrent_llms.md) | SSM latency profile for Mamba, Mamba-2, Hyena, Griffin/RecurrentGemma, and recurrent/state-space stacks. |
| [Vision Transformers and ViTs](docs/latency_components/vision_transformers_vits.md) | Components for ViT-style image encoders and large vision models. |
| [MoE and Sparse LLMs](docs/latency_components/moe_sparse_llms.md) | Sparse routing and expert components that can be layered onto several model families. |
| [SSM/Recurrent Profiling Scripts](ssm-recurrent-llms/README.md) | Synthetic PyTorch profiler for Mamba, Mamba-2, Hyena, and recurrent-style LLMs. |

## How To Read This Repo

Start with the [Latency Components Index](docs/latency_components/README.md) for the shared run metadata. Then open the model-family file that matches the architecture being analyzed. For hybrid models, combine the backbone file with the MoE and Sparse LLMs file when sparse routing or expert FFNs are part of the architecture.
