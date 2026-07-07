from __future__ import annotations

import csv
from pathlib import Path


FIELDNAMES = [
    "architecture_family",
    "model_family",
    "shape_name",
    "d_model",
    "d_inner",
    "num_layers",
    "state_dim",
    "conv_kernel_size",
    "chunk_size",
    "batch_size",
    "seq_len",
    "phase",
    "phase_tokens",
    "decode_tokens",
    "timed_repeats",
    "dtype",
    "device",
    "operation_key",
    "component",
    "group",
    "count",
    "avg_ms",
    "min_ms",
    "max_ms",
    "std_ms",
    "total_ms",
    "avg_total_ms_per_repeat",
    "avg_total_ms_per_token",
    "pct_total",
]


COMPONENT_NAMES = {
    "model.token_embedding": "Token Embedding",
    "model.cache_or_state_alloc": "State Allocation",
    "model.final_norm": "Final Norm",
    "model.output_head": "Output Head Projection",
    "block.norm1": "Pre-Mixer Norm",
    "block.norm2": "Pre-FFN Norm",
    "block.residual_add": "Residual Add",
    "ssm.in_projection": "SSM Input Projection",
    "ssm.depthwise_conv": "Depthwise Conv",
    "ssm.conv_state_read": "Conv State Read",
    "ssm.conv_state_write": "Conv State Write",
    "ssm.param_proj": "SSM Parameter Projection",
    "ssm.dt_projection": "Delta Projection",
    "ssm.discretize": "State Discretization",
    "ssm.selective_scan": "Selective Scan",
    "ssm.decode_state_update": "Decode State Update",
    "ssm.state_read": "SSM State Read",
    "ssm.state_write": "SSM State Write",
    "ssm.gate_activation": "Gate Activation/Product",
    "ssm.out_projection": "SSM Output Projection",
    "ssm.ssd_projection": "SSD Projection",
    "ssm.ssd_chunk_scan": "SSD Chunk Scan",
    "ssm.ssd_state_passing": "SSD State Passing",
    "ssm.ssd_state_update": "SSD Decode Update",
    "ssm.ssd_combine": "SSD Combine",
    "hyena.in_projection": "Hyena Input Projection",
    "hyena.short_conv": "Hyena Short Conv",
    "hyena.filter_generation": "Hyena Filter Generation",
    "hyena.fft_forward": "FFT Forward",
    "hyena.long_conv": "Long Conv",
    "hyena.fft_inverse": "FFT Inverse",
    "hyena.gate_multiply": "Hyena Gate/Product",
    "hyena.out_projection": "Hyena Output Projection",
    "recurrent.in_projection": "Recurrent Input Projection",
    "recurrent.gate_projection": "Recurrent Gate Projection",
    "recurrent.state_update": "Recurrent State Update",
    "recurrent.state_read": "Recurrent State Read",
    "recurrent.state_write": "Recurrent State Write",
    "recurrent.out_projection": "Recurrent Output Projection",
    "ff.linear1": "FFN Linear 1",
    "ff.gelu": "GELU Activation",
    "ff.linear2": "FFN Linear 2",
}


def component_name(key: str) -> str:
    return COMPONENT_NAMES.get(key, key.replace(".", " ").replace("_", " ").title())


def component_group(key: str) -> str:
    if key.startswith("ssm."):
        return "ssm"
    if key.startswith("hyena."):
        return "hyena"
    if key.startswith("recurrent."):
        return "recurrent"
    if key.startswith("ff."):
        return "ffn"
    if key.startswith("block."):
        return "block"
    if key.startswith("model."):
        return "model"
    return "other"


def save_rows_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            row = dict(row)
            key = str(row.get("operation_key", ""))
            row.setdefault("component", component_name(key))
            row.setdefault("group", component_group(key))
            writer.writerow(row)
