# Adaptive lazy Newton tuning: diffusion M=6

Use the existing Python with PyTorch 2.8.0+cu128. No packages need to be added.
Run in WSL2 from the repository root. Update after the Adam run has finished:

```bash
cd ~/my_documents/Pub_Scaled_cPIKAN
git pull --ff-only
OMP_NUM_THREADS=1 ~/l0l1-hessian-fresh/.venv/bin/python -u Scaled_cPIKAN_Diff/tune_lazy_newton.py \
  --device cuda --adam-run runs/diffusion_m6_seed0
```

The default output is `runs/newton_tuning_m6`. Keep the WSL process running.
For a persistent terminal, run the command inside `tmux new -s cpikan` if tmux
is installed; detach with Ctrl+B, D, and return with `tmux attach -t cpikan`.

Open the live dashboard from another WSL terminal after the first report appears:

```bash
cd ~/my_documents/Pub_Scaled_cPIKAN
explorer.exe "$(wslpath -w "$PWD/runs/newton_tuning_m6/dashboard.html")"
```

It refreshes every ten seconds in the browser. Matplotlib runs in a separate
CPU process; training does not wait for individual plots. It shows the phase,
active trial, progress, loss/L2/gradient curves and a table including failures.
Current-trial ETA is based on its measured step times. Plotting overhead and
GPU time estimates must be assessed on the target machine.

## Resume and artifacts

Every accepted step writes an atomic checkpoint, including the stale-Hessian
anchor, gradient, iteration, timing and metrics. Stop with Ctrl+C, then repeat
the same command with `--resume`. A second process cannot use the same output.
Do not change source or dtype between resuming stages.

```bash
OMP_NUM_THREADS=1 ~/l0l1-hessian-fresh/.venv/bin/python -u Scaled_cPIKAN_Diff/tune_lazy_newton.py \
  --device cuda --adam-run runs/diffusion_m6_seed0 --resume
```

**Send `runs/newton_tuning_m6/tuning_report.json` when finished.** This one file
contains the full protocol, environment/source hashes, derivative checks,
all trajectories, rejected trials and reasons, selections, final multi-seed
ranking, numeric L0/L1/alpha, and the supplied Adam metrics. Send it also if
the suite stops with an error or fails to find a stable pilot; no archive or
model checkpoint is required for analysis. Keep checkpoints locally for resume.
The PNG `tuning_curves.png` is optional.

## Protocol

* The upstream architecture has 528 trainable coefficients (the paper table
  lists 462). This setup retains the actual upstream/Adam model for a controlled
  optimizer comparison and records its parameter count in the preflight.
* Full-batch diffusion loss and initialization/data RNG ordering match the Adam
  runner. No Adam warm start. Each seed has immutable `setup_seed*.pt` and hashes.
* Physical domain M=6; Hessian period m=5; cubic coefficient is
  `30 * (L0 + L1 * ||g||**alpha)`. No line search or single-step monotonic filter.
* Krylov dimension 20, expanded to 40 and 60; independent residual test <=0.01
  times current gradient norm and positive predicted decrease. Failures are
  recorded, never silently accepted. The stationarity test is not a certificate
  of a global cubic-model minimum outside the Krylov subspace.
* HVP uses a retained autograd graph at the phase anchor, reconstructed after
  resume. There is no dense Hessian. TF32 and AMP are off. Default dtype is
  float32, matching the finished Adam experiment. A finite-difference and
  float64-reference preflight gates the sweep; it does not silently change dtype.
* Pilot: constant L from 1e-6 through 1e6 in factors of 100, each 25 steps. Expand
  at a winning edge (up to four extra values); report an error if still unbracketed.
* Search uses `L(g)=C*(r+(1-r)*(g/g_ref)**alpha)`, with g_ref from seed 0 initially.
  C/C_star = 0.1,1,10; r = 0.001,0.01,0.1,0.5; alpha = 0.5,1,2,3,4,6.
  Convert once to numeric L0,L1; reuse these numbers across seeds.
* 72 adaptive + 3 constant controls: 25 steps -> 12 candidates at 100 -> 3 at 500.
  First promotion preserves the best successful candidate per alpha and the
  best constant control. All ranking uses training loss at the stated horizon.
  A best constant control is separately continued to 500 if pruned.
* When the best completed adaptive candidate lies on a grid boundary, perform
  a local 26-point refinement (C factor sqrt(10), r odds factor 3, alpha +/-0.5),
  with 25 -> 100 -> 500 steps and 6 -> 2 survivors. This is a local search, not
  a guarantee that the global hyperparameter optimum is bracketed.
* Best three final configurations and the constant control are checked on seeds
  1 and 2. Final ranking uses median training loss over three seeds and requires
  success on all seeds. A winning constant control is a valid negative result.
* Relative L2 is evaluated every 5 outer steps on the same fixed 128x128 grid
  used by the Adam runner. It is reported, not used for parameter selection.
* Outer steps, HVP calls and optimization time are logged separately. Newton
  optimization time excludes validation, checkpointing and plotting. The Adam
  CSV has wall time and pre-update losses, so timing comparisons are approximate.
  Total tuning time includes unsuccessful candidates; it is not training speed.

A small CPU integration test, using only 16 training points per data tensor:

```bash
OMP_NUM_THREADS=1 ~/l0l1-hessian-fresh/.venv/bin/python Scaled_cPIKAN_Diff/tune_lazy_newton.py \
  --device cpu --smoke --out runs/newton_smoke
```

For only the full-data pilot, add `--pilot-only` to the main command. Resume
without that flag to continue the sweep. `--stop-after N` permits a controlled
pause after N newly accepted steps. The smoke protocol is never comparable
to the full-data Adam baseline.
