# Optuna TPE: 300 → 800 steps on paired seeds

New standalone workflow; old run folders are not required and old source files are not modified. Pin Optuna 4.6.0 (this extra package does not require changing torch). Expected CUDA environment is torch 2.8.0+cu128, float32, AMP/TF32 off.

Search jointly around g04: L0 log range [0.0930081664755406, 9.30081664755406], L1 log range [14.07022678502774, 1407.022678502774], alpha linear range [1,1.3]. No coefficient renormalization as alpha changes. m=5, Krylov 20→40→60, residual tolerance .01 fixed. Initial queued points: g04 at alpha=1 and g04 at alpha=1.1. Default 12 total attempts, including these two. Multivariate TPE after first six completed evaluations; per-trial sampler seed 42+trial number for restartable sampling. This does not guarantee deterministic CUDA trajectories.

Each candidate receives 300 outer steps from scratch on seeds 0,1,2, with fixed paired data/weights. Objective is median final loss across three successful runs. Any failed seed makes the candidate ineligible, with a finite 1e30 penalty fed to TPE so failure regions are observed. No pruning during these 300 steps. Gradient tolerance may end a run early; this is recorded.

Three best eligible nonbaseline candidates plus baseline g04 continue from their exact stored states to 800 total steps per seed. No restart at step zero, no new data, no resetting Hessian phase. If baseline already failed, its failure remains visible; it cannot silently restart. Confirmation results are separate from Optuna's 300-step objective: use optuna_report.json ranking/winner for the final result, not study.best_trial. Fewer than three eligible alternatives means fewer finalists. All-failed confirmation results in no_robust_winner.

Maximum nominal work at default 12 trials: 12*3*300 + 4*3*500 = 16,800 outer steps. Rough wall-time estimate 8–16h; not a 10h-capped campaign. Slow subproblem retries, failure rates, pauses and overhead change this. --trials N is total count (>=2), frozen for resume. Choosing smaller N can leave few adaptive TPE trials after startup. Single GPU, sequential study.

Install: uv pip install --python ~/l0l1-hessian-fresh/.venv/bin/python 'optuna==4.6.0'
Run: OMP_NUM_THREADS=1 ~/l0l1-hessian-fresh/.venv/bin/python -u Scaled_cPIKAN_Diff/tune_optuna.py --trials 12 --out runs/optuna_g04

Dashboard runs/optuna_g04/dashboard.html refreshes every 10s, displays elapsed time including pauses, current candidate curves (loss/L2 vs steps and loss vs seconds), plus all candidates' outcomes. Per-trial dashboards remain available in trial_NNN folders. Full artifact: optuna_report.json, including parameters, all trajectories, initial hashes, screening scores, finalist identities, final ranking. Durable Optuna state: study.sqlite3. Per-seed .pt checkpoints retain full lazy Newton state. Keep entire directory for --resume; sending the JSON alone suffices for review, not resuming. Resume with identical command plus --resume. Process crash may repeat up to ten optimization seconds after last checkpoint. Expected failures are recorded; unexpected errors stop visibly.

Seeds 0–2 have been used for tuning and are not independent validation. Compare final winner to Adam separately on held-out seeds at matched time. No claim that grid boundaries or reproducibility issues disappear with TPE.

CPU end-to-end smoke: --smoke --out runs/optuna_smoke. Two queued points, seeds 0,1, budgets 3→6 steps; verifies continuation rather than optimization quality. Tests additionally compare extended checkpoint state to uninterrupted CPU trajectory.
