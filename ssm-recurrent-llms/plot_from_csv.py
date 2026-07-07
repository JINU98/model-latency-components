from __future__ import annotations

import argparse
from pathlib import Path

from plotting import plot_comparison, plot_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate SSM/recurrent LLM plots from saved CSV files.")
    parser.add_argument("--input-dir", default="latency_results")
    parser.add_argument("--pattern", default="**/*.csv")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    csv_paths = sorted(input_dir.glob(args.pattern))
    for path in csv_paths:
        plot_csv(path, path.parent)
    if csv_paths:
        plot_comparison(csv_paths, input_dir)
    print(f"Processed {len(csv_paths)} CSV file(s).")


if __name__ == "__main__":
    main()
