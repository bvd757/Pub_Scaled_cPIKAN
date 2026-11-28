"""Render a training curve from a CSV written by run_diffusion_adam.py."""

import argparse
import csv
import os
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(csv_path: Path, output: Path) -> bool:
    if not csv_path.exists():
        return False
    with csv_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return False

    epoch = [int(row["epoch"]) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for key, label in (("loss", "total"), ("residual", "PDE"),
                       ("initial", "initial"), ("boundary", "boundary")):
        axes[0].plot(epoch, [float(row[key]) for row in rows], label=label)
    axes[0].set(xlabel="Epoch", ylabel="MSE", title="Training loss")
    axes[0].set_yscale("log")
    axes[0].legend()

    validation = [(int(row["epoch"]), float(row["relative_l2"]))
                  for row in rows if row["relative_l2"]]
    if validation:
        axes[1].plot(*zip(*validation), marker=".", markersize=3)
    axes[1].set(xlabel="Epoch", ylabel="Relative L2", title="Held-out grid")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.grid(alpha=0.3)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".tmp.png")
    fig.savefig(temporary, dpi=120)
    plt.close(fig)
    os.replace(temporary, output)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("png", type=Path)
    parser.add_argument("--interval", type=float, default=10.0)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if args.watch:
        previous_size = -1
        while True:
            size = args.csv.stat().st_size if args.csv.exists() else 0
            if size != previous_size:
                render(args.csv, args.png)
                previous_size = size
            time.sleep(args.interval)
    else:
        render(args.csv, args.png)


if __name__ == "__main__":
    main()
