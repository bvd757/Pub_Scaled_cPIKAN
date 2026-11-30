# Small upward alpha probe around g04

Frozen L0=0.930081664755406, L1=140.7022678502774, m=5, Krylov 20→40→60, subproblem tolerance 0.01. Test alpha={1,1.05,1.10,1.20}, including repeated baseline, on seed 0 with identical initial weights/data. Every trial starts from scratch and receives 600 optimization seconds. Use existing tune_hessian_period.py generic runner with g04_alpha_configs.json, despite its historical title.

No gradient normalization or rescaling of L1: for gradient norm >1 increasing alpha increases L(g), and below 1 it decreases L(g). This does not uniformly increase regularization and does not fix the late solver failure by construction. Purpose is preliminary trajectory/time-quality comparison. 600 seconds is shorter than previously observed seed-0 g04 failure around 1050 seconds; successful completion is not evidence of long-run stability. Rank endpoint loss, inspect relative L2 and curves. One seed cannot establish robustness; promote only after inspection, then validate longer/on more seeds.

Nominal optimization 40 minutes. Allow roughly 50–75 minutes wall time, longer with pauses/system overhead; failed runs can shorten it. Online dashboard includes elapsed time and all configurations. Report path runs/g04_alpha_small/period_report.json. Standard --resume supported; same source and args required. No old run directories required: use packaged newton_tuning_reference.json. Mathematical settings for each run come from g04_alpha_configs.json, not the historical metadata reference.

Command: existing Python environment, Scaled_cPIKAN_Diff/tune_hessian_period.py --report Scaled_cPIKAN_Diff/newton_tuning_reference.json --config-file Scaled_cPIKAN_Diff/g04_alpha_configs.json --seconds 600 --seeds 0 --out runs/g04_alpha_small

No core optimizer/runner changed, so prior experiment resume hashes remain valid. CPU smoke uses --device cpu --smoke --seconds 1 in a separate output directory.
