# SSM/Recurrent LLM Profiling Scripts

This folder contains synthetic PyTorch profilers for SSM and recurrent LLM
families. The scripts follow the component plan in
`docs/latency_components/ssm_recurrent_llms.md` and write phase-specific CSVs
for prefill and cached/stateful decode.

The profilers are not checkpoint loaders. They use randomly initialized modules
with close-to-real dimensions so component latency can be studied before wiring
hooks into a specific model implementation.

## Families

| Family | Synthetic path | Main profiled components |
|---|---|---|
| `mamba` | Mamba-style selective SSM block | input projection, depthwise conv, parameter projection, delta projection, selective scan, decode state update, gate, output projection |
| `mamba2` | Mamba-2/SSD-style block | SSD projection, chunk scan, state passing, SSD decode update, combine, output projection |
| `hyena` | Hyena-style long-convolution block | short conv, filter generation, FFT forward/inverse, long convolution, gate, output projection |
| `recurrent` | gated recurrent block | recurrent projections, gate projection, state update, state read/write, output projection |

## Quick Smoke Test

```bash
cd ssm-recurrent-llms
python -m pip install -r requirements.txt
python run_and_plot.py \
  --families mamba \
  --shape-names tiny_debug \
  --seq-lens 16 \
  --warmups 0 \
  --repeats 1 \
  --decode-tokens 2 \
  --no-plots
```

## Default Sweep

```bash
cd ssm-recurrent-llms
python run_all.py --preset quick
```

For GPU runs:

```bash
python run_all.py --preset standard --device cuda --dtype float16
```

## Custom Runs

```bash
python run_and_plot.py \
  --families mamba,mamba2 \
  --shape-names tiny_debug \
  --seq-lens 128,256,512 \
  --d-model 512 \
  --d-inner 1024 \
  --num-layers 8 \
  --state-dim 16 \
  --decode-tokens 10
```

## Outputs

CSV files are written to:

```text
latency_results/<family>/latency_<shape>_d<d>_l<L>.csv
```

Each CSV contains both:

- `prefill`: full-context processing over `L` tokens.
- `decode`: one-token recurrent decode after filling the context state,
  averaged over `--decode-tokens`.

Important columns:

| Column | Meaning |
|---|---|
| `operation_key` | Profiler-friendly component key, e.g. `ssm.selective_scan`. |
| `phase` | `prefill` or `decode`. |
| `total_ms` | Total measured latency for that component. |
| `avg_total_ms_per_repeat` | Component latency per full prefill run. |
| `avg_total_ms_per_token` | Component latency per token; most useful for decode. |
| `pct_total` | Component share within the measured phase. |

When `matplotlib` and `pandas` are installed, plots are generated beside the
CSVs. To regenerate plots from saved CSVs:

```bash
python plot_from_csv.py
```

## Notes

- The prefill scan/SSD/FFT paths are synthetic approximations designed for
  component-level latency decomposition.
- Pure SSM/recurrent decode uses fixed-size state rather than a Transformer KV
  cache that grows with context length.
- Hybrid SSM-attention models should add attention hooks using the component
  names in `docs/latency_components/ssm_recurrent_llms.md`.
