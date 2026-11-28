# Overnight alpha and coefficient search

Single entry point: Scaled_cPIKAN_Diff/nightly_tuning.py. Uses completed runs/newton_tuning_m6/tuning_report.json best_adaptive coefficients, M=6, m=5, Krylov 20→40→60, rtol=.01, float32, no AMP/TF32. No alpha=1 control is recomputed.

Stage 1: alpha 2,2.5,3,3.5,4; each on seeds 0,1,2 with 900 optimization seconds. Fix numerical L0/L1 across alpha. Select by median endpoint training loss among candidates successful on all seeds.

Stage 2: freeze selected alpha; L0 and L1 each multiplied by {1/3,1,3}, giving nine pairs. Center reuses stage 1; eight new pairs receive 450 optimization seconds on each seed. Select two best pairs and continue their checkpoint states to 900 seconds (not restart). The stage-1 winner is retained as a free full-budget control. Final selection uses only equal 900-second budgets, on all three seeds. L2 is diagnostic.

Worst planned optimization time: 15*900 + 8*3*450 + 2*3*450 = 7h30m. Budget includes initialization and repeated/resumed Hessian graph construction. Metrics/disk/plots excluded from optimization budget but included in the global wall limit. Screening the center uses its last logged point at or before 450 seconds (typically within ~10 seconds); this is approximate screening, final ranking uses full endpoints.

The supervisor enforces an 8.5-hour wall limit per invocation, including startup, plotting, saves. It requests graceful shutdown 30 seconds before limit and force-kills the process group after another 20 seconds if necessary. Worker checks the deadline between steps. An unfinished run is not eligible for ranking. A limit hit leaves status paused_or_time_limit; a hard kill can leave status running in the last atomic report, identifiable by the expired deadline. Saved checkpoints survive. If the search finishes early, it exits; it does not fill unused hours with new experiments.

Automatically reuses compatible runs from runs/alpha_tuning/alpha_report.json and runs/hessian_period_tuning/period_report.json, checking math hashes, torch, device, smoke flag, exact configuration, seed, initial/data hashes. Partial runs require checkpoint files, otherwise are recomputed because an exact continuation is impossible. Existing internal checkpoints continue automatically on repeating the command. Completed results are not recomputed. Prior 500-step reports are not equivalent to 900-second budgets. Seed 3–5 comparison runs are not used for tuning. Numerical failures are retained and do not abort other candidates. Unexpected errors stop the run. --reuse accepts explicit report paths. Do not run simultaneously with other GPU experiments.

```bash
cd /home/boris/Pub_Scaled_cPIKAN && git pull --ff-only && OMP_NUM_THREADS=1 ~/l0l1-hessian-fresh/.venv/bin/python -u Scaled_cPIKAN_Diff/nightly_tuning.py
```

Dashboard (CPU redraw every ten seconds, elapsed/remaining time, phase, metrics and reuse table):

```bash
explorer.exe "$(wslpath -w /home/boris/Pub_Scaled_cPIKAN/runs/nightly_tuning/dashboard.html)"
```

Copy final report:

```bash
WIN_DOWNLOADS="$(wslpath -u "$(powershell.exe -NoProfile -Command '[Environment]::GetFolderPath("UserProfile")' | tr -d '\r')")/Downloads"
cp /home/boris/Pub_Scaled_cPIKAN/runs/nightly_tuning/nightly_report.json "$WIN_DOWNLOADS/"
explorer.exe "$(wslpath -w "$WIN_DOWNLOADS")"
```

Send nightly_report.json. Expected duration ~7.5–8.5 hours without reuse, shorter with reuse/failures. Stop an old alpha sweep with Ctrl+C before updating and launching this one. CPU smoke: --smoke --out runs/night_smoke (2/1-second budgets, seed0). Use --hours for a smaller global cap. Repeated invocations start a new wall allowance but preserve completed work; recorded elapsed dashboard time since first launch includes pauses.
