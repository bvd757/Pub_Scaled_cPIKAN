# trial_011: bounded FP32 floor recovery

Run from the repository root in WSL using the existing PyTorch 2.8.0+cu128 environment.

Protocol (M=6, unchanged trial_011 parameters, FP32 objective/HVP, TF32/AMP off):

1. Load `runs/trial011_stability/fresh_incremental_seed{3,4,5}.pt`. Replay the old rule and new rule from identical saved states for up to 180 optimization seconds each. The old rule is expected to reproduce the failures; its failures do not block the gate.
2. The new rule first tries the existing cached floor. On failure it measures FP32 consistency on the current 60-direction candidate and sets epsilon = max(old epsilon, 2 * new estimate). Retry once. At most one such recovery is allowed per Hessian phase. A failed retry stops that run. No residual-based floor inflation or change to L0/L1/alpha/m.
3. Only if all three new-rule replays finish their budgets (or converge) and accept at least one step, train from scratch on seeds 3, 4, 5 for 1800 optimization seconds each. These remain development seeds, not held-out confirmation.

The estimate is the maximum of the 90th percentile of eight random split-HVP defects and the sum of linearity/reconstruction defects. It is an empirical consistency estimate, not a certified error bound. Reuse incremental Krylov directions within each subproblem. Record original failed residual, old/new floor and all calibration measurements. Retain the original solver unchanged for controls and older experiments.

Expected full duration: about 1h45–2h; wall limit 7200 seconds per invocation. Gate rejection may finish in minutes. Timed budgets include calibration and solver retries, exclude plotting and validation. A step crossing the per-run budget is not accepted. The wall deadline is checked before each HVP, so a single operation/cleanup may slightly exceed it. Resume grants a new wall allowance while preserving consumed per-run budgets.

```bash
cd ~/Pub_Scaled_cPIKAN
git pull --ff-only
~/l0l1-hessian-fresh/.venv/bin/python -u Scaled_cPIKAN_Diff/trial011_recovery_campaign.py
```

In another WSL terminal:

```bash
cd ~/Pub_Scaled_cPIKAN
~/l0l1-hessian-fresh/.venv/bin/python -m http.server 8000 --bind 0.0.0.0 --directory runs/trial011_recovery
```

Open http://localhost:8000/dashboard.html in Windows. The separate plot process updates every 10 seconds; the page has large RUNNING / COMPLETED / STOPPED status and an elapsed-time counter. Completed with failures is orange/red; expected control failures alone do not turn a successful campaign red. Loss, relative L2, absolute-floor acceptances and HVP counts are shown. Final report includes both phases even though live curves show the current phase.

After interruption rerun the training command with `--resume`. Do not overwrite or delete the source checkpoints. To restart independently use a new `--out` directory, and serve that directory.

Copy the report to Windows Downloads:

```bash
WIN_DOWNLOADS="$(wslpath -u "$(powershell.exe -NoProfile -Command '[Environment]::GetFolderPath("UserProfile")' | tr -d '\r')")/Downloads"
cp ~/Pub_Scaled_cPIKAN/runs/trial011_recovery/recovery_report.json "$WIN_DOWNLOADS/trial011_recovery_report.json"
explorer.exe "$(wslpath -w "$WIN_DOWNLOADS")"
```

Send `trial011_recovery_report.json`. Keep `.pt` files in WSL for possible follow-up diagnostics; no archive needed.

Local validation: bounded-retry control-flow tests, CPU smoke of replay/gate/fresh/checkpoint/dashboard and a recovery step using the previously uploaded seed0 checkpoint with an artificially tiny cached floor. Actual failed seeds 3–5 are only on the training computer; their recovery is the experiment, not a validated result.
