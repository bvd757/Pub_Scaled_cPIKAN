# Paired comparison after tuning

Run `Scaled_cPIKAN_Diff/compare_time.py --report runs/newton_tuning_m6/tuning_report.json` using the existing torch 2.8.0+cu128 environment, after tuning completes. No dependencies added.

Defaults: M=6, float32, no AMP/TF32, seeds 3/4/5, 900 optimization seconds per method per seed. The best successful adaptive candidate is selected by the tuning report's three-seed median training loss; coefficients are frozen, never renormalized for evaluation seeds. Adam uses lr=0.001 and default PyTorch Adam settings, from the same initial parameters and fixed data as Newton. Both use the same flat objective adapter. Method order alternates across seeds. No other GPU jobs should run concurrently.

Timing includes synchronized optimization and optimizer initialization, excludes metrics/checkpoints and setup. The step crossing the budget is discarded; actual endpoint and consumed times are reported. Cloning the previous parameter vector is included for both methods. This is an optimization-time comparison, not a whole-process wall-time comparison. L2 and loss are evaluated every ten optimization seconds and at the endpoint. Separate CPU process redraws every ten wall seconds. No early stopping on validation; Newton can terminate at its existing gradient tolerance. Failures stop the comparison and are reported, not silently excluded.

Open runs/time_comparison/dashboard.html in Windows browser. Outputs: comparison_report.json (curves, paired endpoints, median loss/L2, timings, hashes), tuning_source.json (frozen selection evidence), and per-run .pt endpoint weights with exact sampled setup. Send comparison_report.json for analysis. Budget is about 90 minutes plus overhead. Existing output directories with reports are protected from overwrite; use --out with a new directory for another run. Interrupted comparisons currently do not resume. A fresh evaluation run is needed after interruption.

CPU smoke: add --device cpu --smoke --seconds 2 --seeds 3 4 --out runs/comparison_smoke (still requires a completed report). Smoke uses tiny data and is not scientific evidence.
