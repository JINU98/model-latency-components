from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the default SSM/recurrent profiling sweep.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--preset", default="quick", choices=["quick", "standard", "long"])
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    cmd = [
        sys.executable,
        "run_and_plot.py",
        "--families",
        "mamba,mamba2,hyena,recurrent",
        "--preset",
        args.preset,
        "--device",
        args.device,
        "--dtype",
        args.dtype,
    ]
    if args.no_plots:
        cmd.append("--no-plots")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
