# Alpha sweep with fixed winning coefficients

The completed tuning report supplies best_adaptive.L0 and L1 (currently refine_07: 9.30081664755406 and 14.070226785027739). Six configurations: source alpha as baseline (currently 1), and alpha 2, 2.5, 3, 3.5, 4. All use m=5, Krylov 20→40→60, relative stationarity tolerance 0.01. L0 and L1 are identical for all candidates: there is no normalization by the new gradient power. Consequently changing alpha changes the initial regularization as well as its gradient dependence. M=6, float32, TF32/AMP disabled, full fixed author dataset.

Default budget: 900 synchronized optimization seconds per configuration on each seed 0,1,2, 18 runs (~4h30m plus metrics/checkpoint overhead). Identical initial weights/data within each seed; order rotates across seeds. Select median endpoint training loss among candidates successful on all seeds. L2 remains a diagnostic. This uses tuning seeds, not independent evaluation seeds. No extra GPU workload should run concurrently.

```bash
cd /home/boris/Pub_Scaled_cPIKAN
git pull --ff-only
OMP_NUM_THREADS=1 ~/l0l1-hessian-fresh/.venv/bin/python -u \
  Scaled_cPIKAN_Diff/tune_alpha.py \
  --report runs/newton_tuning_m6/tuning_report.json \
  --out runs/alpha_tuning
```

Open live plots in another WSL terminal:

```bash
explorer.exe "$(wslpath -w /home/boris/Pub_Scaled_cPIKAN/runs/alpha_tuning/dashboard.html)"
```

Dashboard updates every ten wall seconds, with elapsed time since first start (including pauses). Metrics approximately every ten optimization seconds. Timing excludes metrics/disk/plots and discards the step crossing the budget. Checkpoints preserve optimizer state; Ctrl+C then repeat command with --resume. Up to ten optimization seconds may be repeated after interruption; a run without a checkpoint restarts. Graph reconstruction on resume is charged to the budget. Source/protocol must match for resume. Failed numerical candidates are recorded and excluded from selection; other candidates continue.

Copy results to Windows Downloads:

```bash
WIN_DOWNLOADS="$(wslpath -u "$(powershell.exe -NoProfile -Command '[Environment]::GetFolderPath("UserProfile")' | tr -d '\r')")/Downloads"
cp /home/boris/Pub_Scaled_cPIKAN/runs/alpha_tuning/alpha_report.json "$WIN_DOWNLOADS/"
explorer.exe "$(wslpath -w "$WIN_DOWNLOADS")"
```

Send alpha_report.json. It contains configurations, source hashes, setup hashes, curves, gradient norms/local regularization, HVP/budget statistics, failures and ranking. Original selection evidence is frozen in tuning_source.json. CPU smoke: add --device cpu --smoke --seconds 1 --seeds 0 1 --out runs/alpha_smoke. CUDA requires existing torch 2.8.0+cu128; no dependencies added.
