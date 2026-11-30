# trial_011: long continuation and automatic FP32 floor

Expected 8–10 hours; planned optimization work is 7.5 hours. Cooperative wall
limit is 9 h 45 min per invocation, checked before each HVP and outer step.
Final checkpoint/plotting and an in-flight kernel may add time. Failed runs end
early; the campaign can finish much sooner if the method fails. Partial runs
are explicitly marked; they are not included as full-budget successes.

## Stage 1: long continuation

Read `factor2_seed{0,1,2}.pt` from the previous FP32-floor pilot. Preserve the
saved state, Hessian anchor, gradient and per-seed absolute tolerance. Continue
with the original rebuilding solver for **3000 seconds per seed**, no step cap.
This tests whether the measured fixed floor remains useful well beyond the
previous short continuation and original failure region. It is not a new
initialization experiment.

## Stage 2: automatic floor, training from scratch

New Newton development seeds **3,4,5**. Two methods per seed, **3000 seconds each**:

* `rebuild`: reconstruct the Krylov basis on each attempted dimension;
* `incremental`: retain and extend the same basis within an outer step.

Same initial weights/data per seed, same stopping rules and same trial_011
parameters: L0=0.42004168200420927, L1=243.08178149075988,
alpha=1.0497147981924668, m=5, kappa=0.1. Method order rotates by seed.
Small projected eigensolve/secular equation is unchanged. No Adam runs.

At the beginning of each Hessian phase, absolute tolerance is zero. Try the
relative rule at Krylov dimensions 20,40,60. On failure, measure numerical
consistency on that 60-direction candidate using the pilot estimator:

    E = max(q90 of eight split-HVP defects,
            ||H(s)-sum_i y_i H(q_i)|| + ||sum_i y_i H(q_i)-reconstructed_Hs||)
    epsilon_abs = 2 E
    ||r(s)|| <= max(epsilon_abs, 0.1 min(1,||s||) ||g||)

Freeze the measured floor until the next Hessian refresh. Retry with checks at
20,40,80,160,320,528 (capped by parameter dimension and Lanczos breakdown).
If a phase already has a measured floor, reuse it without recalibration or
further inflation. If acceptance still fails at the available maximum, report
failure and save the last valid state. A phase with no failed strict solve does
not require calibration. Incremental mode retains the basis across the strict
attempt, calibration and retry in that outer step. No basis is recycled across
outer steps. All solve/calibration HVP costs count toward optimization time.

The 60-direction calibration trigger is an explicit engineering choice for this
pilot, not a theoretically optimal dimension. E measures numerical consistency,
not a certified bound on error against an exact Hessian. The policy's long-run
behavior is the experiment. No automatic claim of ARC theoretical guarantees
for the stale-Hessian method is made. Finite values and positive model decrease
remain required; actual loss increases remain observable and allowed.

Parameters, full objective, gradients, HVPs and basis stay FP32, TF32/AMP off.
The small projected solve retains its existing FP64 CPU arithmetic. There is
no new FP64 objective/HVP fallback.

## Run in WSL

```bash
cd /home/boris/Pub_Scaled_cPIKAN
git pull --ff-only
OMP_NUM_THREADS=1 ~/l0l1-hessian-fresh/.venv/bin/python -u \
  Scaled_cPIKAN_Diff/trial011_stability_campaign.py \
  --source runs/trial011_fp32_floor --out runs/trial011_stability
```

Source .pt files from the pilot are required, not just its JSON report. Sources
are read only. Add `--resume` after interruption, using the same options/code.
Resume continues checkpoints with cached phase floors and saved optimizer state;
it grants a new wall-time allowance. No need to install additional dependencies.

```bash
explorer.exe "$(wslpath -w /home/boris/Pub_Scaled_cPIKAN/runs/trial011_stability/dashboard.html)"
```

Dashboard refreshes every 10 seconds in a separate CPU process. Large banner:
orange RUNNING, green COMPLETED, orange-red COMPLETED WITH FAILURES, red STOPPED.
Large elapsed timer; current-stage loss/L2 curves, absolute-acceptance counts,
HVP counts per step and all-run status table. Report contains both stages,
all accepted-step diagnostics and calibration events. Failed curves stop at the
last accepted point. Budget-crossing updates are discarded.

```bash
WIN_DOWNLOADS="$(wslpath -u "$(powershell.exe -NoProfile -Command '[Environment]::GetFolderPath("UserProfile")' | tr -d '\r')")/Downloads"
cp /home/boris/Pub_Scaled_cPIKAN/runs/trial011_stability/stability_report.json \
  "$WIN_DOWNLOADS/trial011_stability_report.json"
explorer.exe "$(wslpath -w "$WIN_DOWNLOADS")"
```

Send `trial011_stability_report.json`; retain .pt files for diagnosing failures.

## Validation / local diagnostics

`check_trial011_solver.py --checkpoint <screen_kappa_0.1_seed0.pt>` checks the
incremental implementation against the original on a symmetric matrix, then
exercises calibration, phase caching and reset on the saved failing checkpoint.
The local CPU check produced matching six-step endpoints with 652 HVPs for
rebuilding versus 332 for incremental. This does not predict GPU wall-time speedup.

Short runner integration check, full data but one continuation seed and one
fresh seed per mode:

```bash
python Scaled_cPIKAN_Diff/trial011_stability_campaign.py --cpu-check \
  --source runs/trial011_fp32_floor --out runs/stability_smoke \
  --continuation-seconds 4 --fresh-seconds 4 --wall-seconds 90
```
