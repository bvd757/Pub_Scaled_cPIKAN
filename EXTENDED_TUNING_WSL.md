# Extended coefficient tuning (approximately 7–8 hours)

Use completed original tuning_report.json. Freeze alpha at its winning value (currently 1), m=5, and original Krylov 20→40→60. Grid: L0 and L1 independently multiplied by {0.1, 1/sqrt(10), 1, sqrt(10), 10} relative to the best_adaptive candidate. All runs start from the same seed-specific initial model and data; no warm start.

1. 25 candidates × 300 optimization seconds on seed 0.
2. If the best is on the boundary, one neighboring 3×3 grid around it (factor sqrt(10)), excluding already tested points, adds at most 8 × 300 seconds. The extension is bounded, not proof of a bracketed/global optimum.
3. Five best nonbaseline candidates and original baseline run from scratch for 900 seconds each on seeds 0,1,2. Select median final training loss among candidates successful on all seeds. L2 is diagnostic. Source seeds are tuning seeds, not independent validation.
4. Around that winner, diagnostic m={1,2,5,10}, Krylov 10→20→40→60, 300 seconds each on seed 0. L0/L1 scaled by old_m/new_m, preserving the cubic coefficient. These short single-seed probes do not replace the confirmed coefficient winner.

Optimization budget: 6h55m without extension, up to 7h35m with extension, plus initialization, evaluation, plotting and disk overhead. Wall time is an estimate, not a hard eight-hour cutoff. Failures can shorten the run. No automatic unbounded expansion. `boundary_unresolved` in the final report flags a coefficient winner at the global explored coordinate boundary; holes/pruning can still hide better configurations inside the explored range.

Run Scaled_cPIKAN_Diff/tune_extended.py --report runs/newton_tuning_m6/tuning_report.json --out runs/extended_tuning with the existing Python/CUDA environment. Dashboard: runs/extended_tuning/dashboard.html. Shows current-stage curves, elapsed wall time including pauses, and status. Each stage has its own full report/dashboard/checkpoints. Root period_report.json embeds all stage reports and frozen plans, confirmed coefficient winner and boundary flag; send that single report for analysis.

Ctrl+C then same command --resume continues from child checkpoints; up to ten optimization seconds may repeat. Completed stages are reused. Do not modify code or source settings mid-run. Resume verifies child protocol/source hashes. Updating tune_hessian_period.py changes its source hash: finish any older period tuning before updating, or keep its original checkout for resume.

CPU end-to-end smoke: add --smoke --out runs/extended_smoke. This uses tiny data, short budgets and fewer candidates/seeds and does not measure scientific quality. No additional dependencies.
