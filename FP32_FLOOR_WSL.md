# trial_011: empirical FP32 absolute tolerance (30-minute pilot)

Continue the three saved failed kappa=0.1 states (seeds 0,1,2). Each seed
branches from identical saved weights, gradient and Hessian anchor. Parameters
remain L0=0.42004168200420927, L1=243.08178149075988,
alpha=1.0497147981924668, m=5, kappa=0.1, Krylov 20/40/80/160/320/528.

This pilot tests the empirical criterion

    ||r(s)|| <= max(epsilon_abs, 0.1 * min(1, ||s||) * ||g||)

and still requires finite values and positive predicted model decrease.
No rejected step is silently accepted. Actual loss need not decrease on every
step (unchanged lazy cubic rule).

## Calibration

At each saved state compute a 60-direction candidate s=Qy. Retain the computed
HVP columns A=[H(q1),...,H(qj)] and the Lanczos reconstruction b_hat of Hs.
Measure two defects, which vanish in exact arithmetic with exact Lanczos:

    delta_linear = ||H(s) - A y||
    delta_lanczos = ||A y - b_hat||

Also measure eight equivalent split evaluations

    ||H(s) - H(s/2+z_i) - H(s/2-z_i)||,  ||z_i||=||s||,

with fixed independent random probe seeds. Set

    E_seed = max(90th percentile of split defects,
                 delta_linear + delta_lanczos).

These are empirical numerical-consistency defects, including HVP, basis and
reconstruction arithmetic. E_seed is NOT a certified bound on the error relative
to the exact Hessian. Eight probes do not provide a confidence bound. The split
check alone can underestimate the discrepancies in the full solver; both
components and raw samples are reported. Do not equate E_seed with the entire
optimization residual: finite Krylov truncation is not intentionally included
in this estimate. Reproducible systematic errors can still evade these checks.

Freeze epsilon_abs for each continuation branch: 0 (strict control), 2*E_seed,
and 5*E_seed. Factors 2 and 5 are pilot sensitivity choices, not theoretical
constants. Do not increase the floor after a failure. The floor may cease to be
appropriate later in training; that is part of what this pilot tests.

Each branch receives 150 additional optimization seconds. Total scheduled
optimization time <=22.5 minutes; calibration, validation and plotting add wall
time. Expect roughly 15–30 minutes, depending on early failures. A 28-minute
wall cutoff is checked at outer steps and HVP calls, leaving time for saving.
An individual GPU kernel/eigensolve cannot be forcibly interrupted by this
cooperative limit. Results include actual accepted endpoint times; no curves
are extended through failures or discarded over-budget steps.

Objective, parameters, gradients, HVPs and basis remain FP32. The small CPU
eigendecomposition/secular solve uses FP64 exactly as the previous solver did;
no new FP64 objective/HVP fallback is introduced. TF32 and AMP remain off.

## Run in WSL

Requires the original .pt files; JSON alone is insufficient. No extra packages.

```bash
cd /home/boris/Pub_Scaled_cPIKAN
git pull --ff-only
OMP_NUM_THREADS=1 ~/l0l1-hessian-fresh/.venv/bin/python -u \
  Scaled_cPIKAN_Diff/trial011_fp32_floor.py \
  --source runs/trial011_campaign --out runs/trial011_fp32_floor
```

Required inputs: screen_kappa_0.1_seed0.pt, screen_kappa_0.1_seed1.pt,
screen_kappa_0.1_seed2.pt in the source directory. Originals are read only.
Add --resume to the same command after interruption; a resumed invocation gets
a fresh wall-time allowance. Source/code/options must match. Keep the output
checkpoints for further diagnosis.

```bash
explorer.exe "$(wslpath -w /home/boris/Pub_Scaled_cPIKAN/runs/trial011_fp32_floor/dashboard.html)"
```

Dashboard refreshes every 10 seconds in a separate CPU process. Shows elapsed
wall time, loss/L2, residual divided by original tolerance, and cumulative steps
accepted only because of the absolute tolerance. The strict control is expected
to reproduce failure; this can yield completed_with_failures without a script
error. A failure of all branches is also a useful diagnostic outcome.

```bash
WIN_DOWNLOADS="$(wslpath -u "$(powershell.exe -NoProfile -Command '[Environment]::GetFolderPath("UserProfile")' | tr -d '\r')")/Downloads"
cp /home/boris/Pub_Scaled_cPIKAN/runs/trial011_fp32_floor/fp32_floor_report.json \
  "$WIN_DOWNLOADS/trial011_fp32_floor_report.json"
explorer.exe "$(wslpath -w "$WIN_DOWNLOADS")"
```

Send trial011_fp32_floor_report.json. It contains calibration samples and
components, exact frozen tolerances, every accepted step's solver diagnostics,
curves, errors, source checksums and runtime. This is a continuation diagnostic,
not a fresh-seed generalization study or a comparison against Adam.

Developer CPU check uses the full dataset and a real seed-0 checkpoint:
--cpu-check --seconds 6 --wall-seconds 90 --source <checkpoint folder>.
It does not reproduce CUDA rounding or benchmark RTX 5070 Ti throughput.
