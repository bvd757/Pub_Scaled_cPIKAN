# Diffusion Adam baseline

`Scaled_cPIKAN_Diff/run_diffusion_adam.py` reproduces the authors' diffusion
baseline using their unchanged model and data generators. Defaults: `M=6`,
10,000 Adam epochs, learning rate `1e-3`, architecture `[2, 8, 8, 1]`,
Chebyshev degree 5, diffusion coefficient 0.1, 2,000 interior points,
400 initial points, 200 points on each boundary, and loss weights
`(0.01, 1, 1)`.

The run writes `config.json`, `metrics.csv`, `learning_curve.png`,
`learning_curve.html`, and `checkpoint.pt` under `runs/diffusion_m6_seed0/`.
Training writes loss components every 25 epochs and computes relative L2 on
an independent fixed grid every 250 epochs. A separate process refreshes the
plot every 10 seconds, without blocking the optimizer. The HTML page reloads
the image automatically.

## Run on the WSL2 training machine

Clone the project fork:

```bash
mkdir -p ~/my_documents && cd ~/my_documents
git clone https://github.com/bvd757/Pub_Scaled_cPIKAN.git
```

The runner needs PyTorch, NumPy, and Matplotlib. They are already declared
in the pinned `l0l1-hessian-fresh` environment on the training machine. Its
`Main.py` uses SciPy, but this runner does not import `Main.py` or SciPy.
No `uv sync`, GPT extra, or new package installation is needed if that
environment is already present. You can check it without changing anything:

```bash
~/l0l1-hessian-fresh/.venv/bin/python -c 'import torch, numpy, matplotlib; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
```

Run the `M=6` case:

```bash
cd ~/my_documents/Pub_Scaled_cPIKAN
~/l0l1-hessian-fresh/.venv/bin/python Scaled_cPIKAN_Diff/run_diffusion_adam.py --m 6 --device cuda
```

In another WSL shell, open the live chart in a Windows browser:

```bash
cd ~/my_documents/Pub_Scaled_cPIKAN
explorer.exe "$(wslpath -w "$PWD/runs/diffusion_m6_seed0/learning_curve.html")"
```

For `M=2` and `M=4`, run the same command sequentially with `--m 2` or
`--m 4`. For a short smoke test, use
`--epochs 3 --device cpu --out runs/smoke`. Output directories are write-once
to prevent accidental overwrite.

The paper reports relative L2 of `2.1e-2` for scaled cPIKAN at `M=6`.
Its random seed and evaluation grid are unpublished, so an exact numeric
match is not expected. This runner fixes both for fair optimizer comparisons.
