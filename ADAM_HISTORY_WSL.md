# Adam-only tuning against recorded Newton runs

This mode launches **no Newton training**. It uses bundled trajectories from
`optuna_g04_report.json`: trial_002, trial_001, and original g04 (=trial_000),
all from the 800-step continuation stage on seeds 0,1,2. Source checksum,
configurations, initialization hashes, failures and histories are retained in
`Scaled_cPIKAN_Diff/adam_historical_newton.json`.

Adam LR tuning: six Optuna trials over [1e-4,1e-2], 450 optimization seconds
on seed 3; confirm best two plus control LR=0.001 on seeds 4,5. Select median
endpoint training loss. Then freeze LR and train Adam only on seeds 0,1,2,
1800 seconds each, matching the recorded Newton initialization and data.
This is a retrospective comparison on Newton's tuning seeds, not an independent
test of generalization to new initializations. LR selected at 450 seconds is
not guaranteed optimal at 1800 seconds.

Old Newton curves are dashed, never extrapolated. g04 and trial_001 have failures;
those endpoints do not count as successful full-budget results. Paired report
rows use the last measurement at or before the common observed horizon, retaining
both exact timestamps (logging intervals differ). No interpolation is used.
Some Newton runs finished 800 steps before 1800 seconds, and trial_002 seed 1
ran 1804 seconds. Only the overlapping recorded interval is compared.

## Run (WSL)

If the previous command is still running, stop it with Ctrl+C first. Use a new
output directory; previous comparison checkpoints use different seeds/protocol.

```bash
cd /home/boris/Pub_Scaled_cPIKAN
git pull --ff-only
OMP_NUM_THREADS=1 ~/l0l1-hessian-fresh/.venv/bin/python -u \
  Scaled_cPIKAN_Diff/adam_lr_comparison.py --historical-newton \
  --out runs/adam_lr_history
```

Optuna 4.6.0 and the existing torch 2.8.0+cu128 environment are required.
Optimization budget: 2 h 45 min–3 h. Allow approximately 3–5 h wall time,
not a hard deadline. Add `--resume` to the same command after interruption.

Dashboard refreshes every 10 seconds, with loss/L2 versus optimization time
and a separate elapsed wall-time counter. During tuning it shows current LR
runs; during comparison it overlays historical Newton curves.

```bash
explorer.exe "$(wslpath -w /home/boris/Pub_Scaled_cPIKAN/runs/adam_lr_history/dashboard.html)"
```

Copy the complete self-contained report to Windows Downloads:

```bash
WIN_DOWNLOADS="$(wslpath -u "$(powershell.exe -NoProfile -Command '[Environment]::GetFolderPath("UserProfile")' | tr -d '\r')")/Downloads"
cp /home/boris/Pub_Scaled_cPIKAN/runs/adam_lr_history/campaign_report.json \
  "$WIN_DOWNLOADS/adam_lr_history_report.json"
explorer.exe "$(wslpath -w "$WIN_DOWNLOADS")"
```

Send `adam_lr_history_report.json`. No need to send the Newton report again.

## Short campaign (under two hours)

```bash
OMP_NUM_THREADS=1 ~/l0l1-hessian-fresh/.venv/bin/python -u \
  Scaled_cPIKAN_Diff/adam_lr_comparison.py --historical-newton \
  --lr-trials 4 --lr-seconds 180 --compare-seconds 900 \
  --wall-seconds 6900 --out runs/adam_lr_history_short
```

Four LR candidates, confirmation on the same three tuning seeds, then Adam on
three comparison seeds for 900 seconds each. Total optimization budget is
69–75 minutes. Expected wall time is around 90–115 minutes. At 115 minutes the
campaign stops scheduling work and checkpoints at the next step boundary,
leaving five minutes for shutdown within the requested two-hour window.
This is a graceful limit, not a process-killing watchdog: a hung CUDA call cannot
be interrupted by it. An unfinished campaign is marked `time_limit`; incomplete
runs are not counted as completed. `--resume` gives another wall-time allowance
per invocation and resumes a cut-off run. No Newton runs are scheduled.

Use the dashboard and report-copy commands above with directory
`runs/adam_lr_history_short` and destination `adam_lr_history_short_report.json`.
The shorter LR selection is preliminary and does not establish long-run quality.
