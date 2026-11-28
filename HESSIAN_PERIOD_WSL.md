# Hessian period tuning

Run after completed L0/L1/alpha tuning, using its best_adaptive candidate. Five configurations: original m=5 and Krylov 20→40→60 control, then m in {1,2,5,10} with Krylov 10→20→40→60. Relative stationarity tolerance remains 0.01. Coefficients for period m are L0_new=L0_old*5/m and L1_new=L1_old*5/m; alpha is frozen. Thus 6m L(g) stays identical and changing m isolates Hessian freshness. This does not jointly optimize regularization for each m.

Defaults: 900 synchronized optimization seconds/configuration/seed, seeds 0,1,2; approximately 3h45m plus diagnostics. Use only one GPU job. Ranking uses median endpoint training loss, requires successful runs on every seed. Relative L2 is diagnostic. Keep future unseen seeds for a separate evaluation. This is tuning, not evidence from independent test seeds.

```bash
cd /home/boris/Pub_Scaled_cPIKAN
git pull --ff-only
OMP_NUM_THREADS=1 ~/l0l1-hessian-fresh/.venv/bin/python -u Scaled_cPIKAN_Diff/tune_hessian_period.py --report runs/newton_tuning_m6/tuning_report.json --out runs/hessian_period_tuning
```

Dashboard: runs/hessian_period_tuning/dashboard.html (refresh every ten wall seconds). Metrics every ten optimization seconds; plotting is a separate CPU process. Report: period_report.json; source selection: tuning_source.json; per-configuration checkpoints include optimizer state. Hashes identify math code and initial weights/data.

Ctrl+C pauses; repeat the command with --resume. Recovery uses the last saved checkpoint, so up to roughly ten optimization seconds of an interrupted run may be repeated. Completed and failed trials are retained. Interrupted runs with no checkpoint restart. Hessian graph reconstruction on resume is charged to the time budget. Keep the source and protocol unchanged when resuming. Final endpoint excludes the step crossing the budget. Metrics, plotting and saving are excluded from optimization timing. HVP counts and accepted Krylov-budget counts are recorded. Selection is finite-grid completion, not automatic convergence of hyperparameters.

CPU smoke: add --device cpu --smoke --seconds 1 --seeds 0 --out runs/period_smoke. No new dependencies; existing torch 2.8.0+cu128 environment is required for CUDA.
