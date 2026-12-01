# Frozen trial_011 recovery versus Adam

Five new seeds: 101–105. Both methods start from the same weights and fixed full-batch data for each seed (hashes checked). M=6, existing architecture/loss unchanged. Alternate method order between seeds. Ten runs, 1800 optimization seconds each; no parameter tuning or selection within this experiment.

- Adam: lr=0.001, betas=(0.9,0.999), eps=1e-8, no weight decay or scheduler.
- Newton: unchanged trial_011 recovery solver from commit 81631fe; L0=0.42004168200420927, L1=243.08178149075988, alpha=1.0497147981924668, m=5, kappa=0.1. Incremental Krylov, empirical FP32 floor, at most one recovery per Hessian phase.
- Original WSL Python/PyTorch 2.8.0+cu128 environment. FP32 objective/HVP, no AMP or TF32. Reduced cubic solve retains its existing precision.
- Expect 5–6 hours total. Wall limit 21600 seconds per invocation, checked between operations/HVPs; cleanup may extend it slightly. No old checkpoints needed.

Optimization timing uses CUDA synchronization and includes initialization, solver retries/calibrations, finite checks, and Adam state copies needed to roll back a step crossing the budget. Plotting, validation and disk checkpointing are excluded. Both methods discard a step crossing the time budget. Adam checkpoints include optimizer moments. Resume retains consumed per-run budgets and grants a new wall allowance. Hard process termination can lose work since the last checkpoint (about 10 optimization seconds); normal interruption saves progress.

Primary endpoint: relative L2 after the equal time budget, with five paired ratios/wins, per-method median and worst error. Secondary endpoints: first observed relative L2 <=0.01 and <=0.005 (sampled roughly every 10 optimization seconds, no interpolation). Unreached thresholds are null, not zero. Failed runs remain in the report; full-cohort aggregate L2 is withheld if any required run fails or is incomplete. A failure does not stop the remaining runs. Five seeds are a small confirmation sample, not a universal performance claim.

Run:

```bash
cd ~/Pub_Scaled_cPIKAN
git pull --ff-only
~/l0l1-hessian-fresh/.venv/bin/python -u Scaled_cPIKAN_Diff/trial011_paired_campaign.py
```

In another WSL terminal:

```bash
cd ~/Pub_Scaled_cPIKAN
~/l0l1-hessian-fresh/.venv/bin/python -m http.server 8001 --bind 0.0.0.0 --directory runs/trial011_paired
```

Open http://localhost:8001/dashboard.html in Windows. Blue=Adam, orange=Newton. Separate plotting process and browser refresh every 10 seconds. Large RUNNING/COMPLETED/STOPPED status banner, elapsed timer and finished-run counter. Curves show all seeds, lower panels show endpoint relative L2 and time to thresholds. An endpoint from a failed run is marked x. A not-yet-reached threshold has no point; report records null.

After interruption rerun training with `--resume`. Source hashes and protocol must match. Do not update code midway through the experiment. Completed runs are skipped; failed runs are not silently retried.

Copy report to Windows Downloads:

```bash
WIN_DOWNLOADS="$(wslpath -u "$(powershell.exe -NoProfile -Command '[Environment]::GetFolderPath("UserProfile")' | tr -d '\r')")/Downloads"
cp ~/Pub_Scaled_cPIKAN/runs/trial011_paired/paired_report.json "$WIN_DOWNLOADS/trial011_paired_report.json"
explorer.exe "$(wslpath -w "$WIN_DOWNLOADS")"
```

Send `trial011_paired_report.json`; retain checkpoint files in WSL. For local CPU smoke only: `--cpu-check --seconds 3 --wall-seconds 30 --out /tmp/paired-smoke` (one seed, full data, no scientific conclusions).
