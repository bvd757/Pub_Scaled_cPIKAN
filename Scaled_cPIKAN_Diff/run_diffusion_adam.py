"""Reproduce the paper's scaled-cPIKAN diffusion Adam baseline.

Run from this directory. Training data, network, residual, and loss weights are
those of the authors' Main.py. The added pieces are seeding, validation,
machine-readable logs, checkpoints, and a separate live plotting process.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import Data_Diff as data
from VS_ChebKAN import ChebKAN_Network


FIELDS = ["epoch", "elapsed_seconds", "loss", "residual", "initial",
          "boundary", "relative_l2"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, choices=(2, 4, 6), default=6)
    parser.add_argument("--epochs", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--plot-interval", type=float, default=10.0)
    parser.add_argument("--no-live-plot", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.log_every < 1 or args.eval_every < 1 or args.plot_interval <= 0:
        parser.error("epochs, log-every, eval-every, and plot-interval must be positive")
    if args.out is None:
        args.out = Path("runs") / f"diffusion_m{args.m}_seed{args.seed}"
    return args


def tensors(m: int, device: torch.device):
    # Authors' Main.py: 2000 interior, 400 initial, 200 points per boundary.
    x_int = data.X_dom(2000, [-m, m], [0.0, 1.0])
    x_0, u_0 = data.Initial_Cond(400, m, [0.0, 1.0])
    x_b, u_b = data.Boundary_Cond(200, [-m, m], [0.0, 1.0])
    return tuple(torch.from_numpy(array).to(device=device, dtype=torch.float32)
                 for array in (x_int, x_0, u_0, x_b, u_b))


def validation_grid(m: int, device: torch.device):
    # Independent, fixed grid in scaled coordinates; physical x = m * x_scaled.
    x = torch.linspace(-1.0, 1.0, 128, device=device)
    t = torch.linspace(0.0, 1.0, 128, device=device)
    xx, tt = torch.meshgrid(x, t, indexing="ij")
    points = torch.stack((xx.reshape(-1), tt.reshape(-1)), dim=1)
    exact = torch.sin(math.pi * m * points[:, :1]) * torch.exp(
        -math.pi**2 * 0.1 * points[:, 1:2])
    return points, exact


def relative_l2(model, points, exact):
    with torch.no_grad():
        # Chunked evaluation keeps the validation memory bounded.
        prediction = torch.cat([model.net_U(chunk)
                                for chunk in points.split(2048)])
        return (torch.linalg.vector_norm(prediction - exact) /
                torch.linalg.vector_norm(exact)).item()


def loss_terms(model, train):
    x_int, x_0, u_0, x_b, u_b = train
    _, residual = model.net_DiffEqu(x_int)
    residual_mse = residual.square().mean()
    initial_mse = (model.net_U(x_0) - u_0).square().mean()
    boundary_mse = (model.net_U(x_b) - u_b).square().mean()
    return 0.01 * residual_mse + initial_mse + boundary_mse, (
        residual_mse, initial_mse, boundary_mse)


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; use --device cpu for a smoke test")
    device = torch.device(args.device)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    args.out.mkdir(parents=True, exist_ok=True)
    metrics = args.out / "metrics.csv"
    if metrics.exists():
        raise SystemExit(f"{metrics} already exists; choose another --out")
    (args.out / "learning_curve.html").write_text(
        "<!doctype html><html><head><meta charset='utf-8'><title>Diffusion learning curve</title>"
        "<style>body{font-family:sans-serif;margin:2rem}img{max-width:100%}</style></head>"
        "<body><h1>Diffusion learning curve</h1><img id='curve' alt='Waiting for training data'>"
        "<script>function refresh(){document.getElementById('curve').src="
        "'learning_curve.png?t='+Date.now()}refresh();setInterval(refresh,10000)</script>"
        "</body></html>\n")
    model = ChebKAN_Network([2, 8, 8, 1], 5, float(args.m), 0.1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    train = tensors(args.m, device)
    validation = validation_grid(args.m, device)
    config = {"m": args.m, "epochs": args.epochs, "seed": args.seed,
              "lr": args.lr, "device": str(device), "dtype": "float32",
              "architecture": [2, 8, 8, 1], "degree": 5,
              "diffusivity": 0.1, "loss_weights": [0.01, 1.0, 1.0],
              "n_interior": 2000, "n_initial": 400, "n_boundary_each": 200,
              "parameters": sum(p.numel() for p in model.parameters()),
              "torch": torch.__version__, "cuda": torch.version.cuda,
              "log_every": args.log_every, "eval_every": args.eval_every}
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    plotter = None
    if not args.no_live_plot:
        plotter = subprocess.Popen([sys.executable, str(Path(__file__).with_name("plot_live.py")),
                                    str(metrics), str(args.out / "learning_curve.png"),
                                    "--watch", "--interval", str(args.plot_interval)])
    started = time.monotonic()
    try:
        with metrics.open("w", newline="", buffering=1) as handle:
            writer = csv.DictWriter(handle, FIELDS)
            writer.writeheader()
            model.train()
            for epoch in range(1, args.epochs + 1):
                optimizer.zero_grad(set_to_none=True)
                loss, terms = loss_terms(model, train)
                loss.backward()
                optimizer.step()
                if epoch % args.log_every == 0 or epoch == 1 or epoch == args.epochs:
                    row = {"epoch": epoch, "elapsed_seconds": round(time.monotonic() - started, 2),
                           "loss": loss.item(), "residual": terms[0].item(),
                           "initial": terms[1].item(), "boundary": terms[2].item(),
                           "relative_l2": ""}
                    if not math.isfinite(row["loss"]):
                        raise RuntimeError(f"Non-finite loss at epoch {epoch}")
                    if epoch % args.eval_every == 0 or epoch == args.epochs:
                        row["relative_l2"] = relative_l2(model, *validation)
                    writer.writerow(row)
                    if epoch % args.eval_every == 0 or epoch == args.epochs:
                        print(f"epoch={epoch} loss={row['loss']:.5g} "
                              f"relative_l2={row['relative_l2']:.5g} "
                              f"elapsed={row['elapsed_seconds']:.0f}s", flush=True)
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "config": config, "epoch": args.epochs}, args.out / "checkpoint.pt")
    finally:
        if plotter is not None:
            plotter.terminate()
            plotter.wait(timeout=10)
        subprocess.run([sys.executable, str(Path(__file__).with_name("plot_live.py")),
                        str(metrics), str(args.out / "learning_curve.png")], check=True)


if __name__ == "__main__":
    main()
