from __future__ import annotations

from pathlib import Path

from io_utils import component_name


def plot_csv(csv_path: Path, out_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError:
        print("matplotlib/pandas not installed; skipping plots")
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for phase, phase_df in df.groupby("phase"):
        metric = "avg_total_ms_per_repeat" if phase == "prefill" else "avg_total_ms_per_token"
        plot_df = phase_df.sort_values(metric, ascending=False)
        labels = [component_name(key) for key in plot_df["operation_key"]]
        fig, ax = plt.subplots(figsize=(13, 6))
        ax.bar(range(len(plot_df)), plot_df[metric])
        ax.set_xticks(range(len(plot_df)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("Latency (ms)")
        ax.set_title(f"{csv_path.stem} - {phase}")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(out_dir / f"bar_{csv_path.stem}_{phase}.png", dpi=200)
        plt.close(fig)


def plot_comparison(csv_paths: list[Path], out_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError:
        return
    frames = []
    for path in csv_paths:
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        frames.append(frame)
    if not frames:
        return
    df = pd.concat(frames, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for phase, phase_df in df.groupby("phase"):
        metric = "avg_total_ms_per_repeat" if phase == "prefill" else "avg_total_ms_per_token"
        totals = (
            phase_df.groupby(["model_family", "shape_name", "seq_len"], as_index=False)[metric]
            .sum()
            .sort_values(["model_family", "shape_name", "seq_len"])
        )
        fig, ax = plt.subplots(figsize=(12, 6))
        for (family, shape), group in totals.groupby(["model_family", "shape_name"]):
            ax.plot(group["seq_len"], group[metric], marker="o", label=f"{family}/{shape}")
        ax.set_xlabel("Context length L")
        ax.set_ylabel("Prefill ms" if phase == "prefill" else "Decode ms/token")
        ax.set_title(f"SSM latency scaling - {phase}")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"comparison_{phase}.png", dpi=200)
        plt.close(fig)
