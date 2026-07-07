from __future__ import annotations

import argparse
from pathlib import Path

from config import (
    FAMILY_DEFAULT_SHAPES,
    MODEL_SHAPES,
    SEQ_LEN_PRESETS,
    dtype_bytes,
    estimate_state_gb,
    parse_csv,
    parse_int_list,
    shape_with_overrides,
)
from io_utils import component_group, component_name, save_rows_csv
from latency import LatencyRecorder
from models import build_model, require_torch
from plotting import plot_comparison, plot_csv


def resolve_device_dtype(torch, device_name: str, dtype_name: str):
    device_name = "cuda" if device_name == "auto" and torch.cuda.is_available() else device_name
    if device_name == "auto":
        device_name = "cpu"
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype_name]
    if device_name == "cpu" and dtype == torch.float16:
        dtype = torch.float32
    return torch.device(device_name), dtype


def metadata(args, family: str, shape, seq_len: int, phase: str, phase_tokens: int, device) -> dict[str, object]:
    return {
        "architecture_family": "ssm_recurrent",
        "model_family": family,
        "shape_name": shape.name,
        "d_model": shape.d_model,
        "d_inner": shape.d_inner,
        "num_layers": shape.num_layers,
        "state_dim": shape.state_dim,
        "conv_kernel_size": shape.conv_kernel_size,
        "chunk_size": shape.chunk_size,
        "batch_size": args.batch_size,
        "seq_len": seq_len,
        "phase": phase,
        "phase_tokens": phase_tokens,
        "decode_tokens": args.decode_tokens,
        "timed_repeats": args.repeats,
        "dtype": args.dtype,
        "device": str(device),
    }


def enrich_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    for row in rows:
        key = str(row["operation_key"])
        row["component"] = component_name(key)
        row["group"] = component_group(key)
    return rows


def run_prefill(args, family: str, shape, seq_len: int, device, dtype, torch):
    recorder = LatencyRecorder(sync_cuda=(device.type == "cuda"), torch_module=torch)
    model = build_model(shape, family, recorder, device, dtype)
    model.eval()
    input_ids = torch.randint(0, shape.vocab_size, (args.batch_size, seq_len), device=device)
    with torch.no_grad():
        for _ in range(args.warmups):
            model(input_ids, states=None, full_logits=True)
        recorder.clear()
        for _ in range(args.repeats):
            model(input_ids, states=None, full_logits=True)
    rows = recorder.rows(metadata(args, family, shape, seq_len, "prefill", seq_len, device), args.repeats, seq_len)
    return enrich_rows(rows)


def run_decode(args, family: str, shape, seq_len: int, device, dtype, torch):
    recorder = LatencyRecorder(sync_cuda=(device.type == "cuda"), torch_module=torch)
    model = build_model(shape, family, recorder, device, dtype)
    model.eval()
    prefill_ids = torch.randint(0, shape.vocab_size, (args.batch_size, seq_len), device=device)
    decode_ids = [
        torch.randint(0, shape.vocab_size, (args.batch_size, 1), device=device)
        for _ in range(args.decode_tokens)
    ]
    with torch.no_grad():
        for _ in range(args.warmups):
            with recorder.disabled():
                _, states = model(prefill_ids, states=None, full_logits=False)
            for token_ids in decode_ids:
                _, states = model(token_ids, states=states, full_logits=False)
        recorder.clear()
        for _ in range(args.repeats):
            with recorder.disabled():
                _, states = model(prefill_ids, states=None, full_logits=False)
            for token_ids in decode_ids:
                _, states = model(token_ids, states=states, full_logits=False)
    rows = recorder.rows(
        metadata(args, family, shape, seq_len, "decode", args.decode_tokens, device),
        args.repeats,
        args.decode_tokens,
    )
    return enrich_rows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile synthetic SSM/recurrent LLM latency by component.")
    parser.add_argument("--families", default="mamba,mamba2,hyena,recurrent")
    parser.add_argument("--shape-names", default=None, help=f"Comma-separated shapes. Available: {','.join(MODEL_SHAPES)}")
    parser.add_argument("--preset", choices=SEQ_LEN_PRESETS, default="quick")
    parser.add_argument("--seq-lens", default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--decode-tokens", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--d-inner", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--state-dim", type=int, default=None)
    parser.add_argument("--conv-kernel-size", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--max-state-gb", type=float, default=8.0)
    parser.add_argument("--output-dir", default="latency_results")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    torch, _, _ = require_torch()
    device, dtype = resolve_device_dtype(torch, args.device, args.dtype)
    families = parse_csv(args.families)
    unknown = [family for family in families if family not in FAMILY_DEFAULT_SHAPES]
    if unknown:
        raise ValueError(f"Unknown SSM family/families: {', '.join(unknown)}")
    seq_lens = parse_int_list(args.seq_lens, SEQ_LEN_PRESETS[args.preset])
    output_dir = Path(args.output_dir)
    written: list[Path] = []

    for family in families:
        shape_names = parse_csv(args.shape_names) if args.shape_names else [FAMILY_DEFAULT_SHAPES[family]]
        for shape_name in shape_names:
            if shape_name not in MODEL_SHAPES:
                raise ValueError(f"Unknown shape: {shape_name}")
            shape = shape_with_overrides(
                MODEL_SHAPES[shape_name],
                args.d_model,
                args.num_layers,
                args.d_inner,
                args.state_dim,
                args.conv_kernel_size,
                args.chunk_size,
            )
            state_gb = estimate_state_gb(args.batch_size, shape, dtype_bytes(args.dtype))
            if args.max_state_gb > 0 and state_gb > args.max_state_gb:
                print(f"SKIP {family}/{shape.name}: estimated recurrent state {state_gb:.2f} GB > {args.max_state_gb:.2f} GB")
                continue
            for seq_len in seq_lens:
                print(f"RUN family={family} shape={shape.name} d={shape.d_model} inner={shape.d_inner} L={seq_len} device={device}")
                rows = []
                rows.extend(run_prefill(args, family, shape, seq_len, device, dtype, torch))
                rows.extend(run_decode(args, family, shape, seq_len, device, dtype, torch))
                csv_path = output_dir / family / f"latency_{shape.name}_d{shape.d_model}_l{seq_len}.csv"
                save_rows_csv(csv_path, rows)
                written.append(csv_path)
                print(f"  saved {csv_path}")
                if not args.no_plots:
                    plot_csv(csv_path, csv_path.parent)
    if written and not args.no_plots:
        plot_comparison(written, output_dir)


if __name__ == "__main__":
    main()
