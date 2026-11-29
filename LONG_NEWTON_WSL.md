# Long Newton comparison

Four frozen configurations from the partial wide-grid report, same m=5, alpha=1, Krylov 20→40→60, residual tolerance 0.01:
- leader1: L0=9.30081664755406, L1=0.1407022678502774
- leader2: L0=9.30081664755406, L1=1.407022678502774
- leader3: L0=9.30081664755406, L1=14.07022678502774 (previous winning Newton)
- g04_control: L0=0.930081664755406, L1=140.7022678502774

1500 outer steps each, seeds 0,1,2, all from scratch with identical paired weights/data. This is a fixed-step comparison; time is logged but not matched. All seeds have been used for tuning, so results are not independent validation against Adam. Seed 0 repeats the configuration for which trajectories previously diverged. A single repeat does not diagnose the cause of nondeterminism. No change to precision/determinism settings.

Run Scaled_cPIKAN_Diff/run_long_newton.py --report runs/newton_tuning_m6/tuning_report.json --config-file Scaled_cPIKAN_Diff/long_newton_configs.json --max-steps 1500 --seeds 0 1 2 --out runs/long_newton.

Expected optimization time roughly 5–12h for 18,000 total steps based on ~1–2.4 seconds/step, potentially longer if solver costs increase. Plan about 8–16h wall time including previously observed overhead; not a guaranteed cutoff. Early gradient tolerance or failures shorten trials. 24h safety time limit per trial is not an intended training budget; a time-limited trial is ineligible for ranking. Endpoints at 1500 steps rank by median loss if every seed succeeds. L2 also reported. No Adam baseline in this Newton-only diagnostic; g04 is control and leader3 is the older baseline.

Dashboard runs/long_newton/dashboard.html has elapsed wall time, loss/L2 versus steps and loss versus optimization time, plus configuration table. Report: runs/long_newton/period_report.json. Checkpoints support --resume; up to ten optimization seconds may repeat. Leave code/settings unchanged for resuming. Separate runner preserves old period/wide runner source hashes.

CPU smoke: --device cpu --smoke --max-steps 6 --seeds 0 1 --out runs/long_smoke. No new dependencies.
