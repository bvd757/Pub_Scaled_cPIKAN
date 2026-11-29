# Wide single-seed exploration around g04

Input: completed extended_tuning period_report.json. Center comes from coefficient_winner.config, currently L0=0.930081664755406, L1=140.7022678502774, alpha=1, m=5, Krylov 20→40→60. Each coefficient independently multiplied by 10^k, k=-3,-2,-1,0,1,2,3. All 49 points start from the same seed-0 weights/data and get 300 optimization seconds. Center first, then expanding rings. No promotion or multiseed confirmation. No automatic repeated expansion. Final report includes winning_config, boundary_parameters, exploration_only.

This is a coarse map over six orders of magnitude per parameter, not a precise optimum or validation result. Extreme points may fail or stagnate. Ranking uses final training loss; L2 and solver-budget/HVP diagnostics remain available. Fast starts may rank differently from long training. A finite grid cannot guarantee the winner is interior.

Budget: 4h05m optimization if all runs use their budget. Plan about 5–7h wall time based on earlier overhead; not a hard cutoff. Failed trials shorten it. Start only after other GPU work finishes. Existing original/extended reports are not overwritten.

Run tune_wide.py --report runs/extended_tuning/period_report.json --out runs/wide_g04 with the existing Python environment. Dashboard runs/wide_g04/dashboard.html refreshes every 10 seconds with elapsed wall time and table of all configurations. Curves are limited to best eight recorded losses plus active runs once more than twelve exist; beware different partial budgets. Root report runs/wide_g04/period_report.json is the artifact to send.

Ctrl+C, then repeat with --resume. Same checkpoint limitations as period tuning: up to ~10 seconds may repeat; complete trials retained, source hashes checked. Updating the shared runner prevents resuming old experiments with changed source; finish them before updating or use their original checkout.

Smoke: --smoke --seconds 1 --out runs/wide_smoke uses three points and tiny data on CPU. No new dependencies.
