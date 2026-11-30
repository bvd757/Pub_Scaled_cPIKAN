# trial_011: step-dependent subproblem accuracy

Criterion: ||g+B s+(M/2)||s||s|| <= kappa * min(1,||s||) * ||g||.
Candidates kappa = 0.001, 0.01, 0.1. All other trial_011 parameters remain
L0=0.42004168200420927, L1=243.08178149075988, alpha=1.0497147981924668,
m=5. Krylov expands 20,40,80,160,320,528, capped by parameter dimension.
Each retry rebuilds the basis; incremental Lanczos and FP64 reference diagnostics
are not part of this campaign. No theoretical convergence guarantee is claimed
for combining this criterion with our stale Hessian and fixed regularization rule.

Screen: each candidate receives 2400 optimization seconds on seeds 0,1,2.
Rank by median endpoint training loss among candidates completing all seeds.
If none completes, stop and report no_stable_candidate. Otherwise confirm the
winner on fresh seeds 3,4,5, each with 3600 optimization seconds. No Adam runs.
Record relative L2, residual, effective tolerance, step norm and HVP counts.

Planned optimization time: 9 hours. Overall wall cutoff: 35400 seconds (9h50),
checked at outer-step boundaries, followed by checkpoint/report finalization.
An expensive inner solve can overrun the cutoff; this is a graceful deadline,
not a hard watchdog. A cutoff is reported as time_limit; it is not success.
Failures may shorten the campaign. Resume grants a new wall-time allowance.
Plotting runs separately, refreshes every 10 seconds, and shows elapsed wall time.

```bash
cd /home/boris/Pub_Scaled_cPIKAN
git pull --ff-only
OMP_NUM_THREADS=1 ~/l0l1-hessian-fresh/.venv/bin/python -u \
  Scaled_cPIKAN_Diff/trial011_campaign.py --out runs/trial011_campaign
```

```bash
explorer.exe "$(wslpath -w /home/boris/Pub_Scaled_cPIKAN/runs/trial011_campaign/dashboard.html)"
```

```bash
WIN_DOWNLOADS="$(wslpath -u "$(powershell.exe -NoProfile -Command '[Environment]::GetFolderPath("UserProfile")' | tr -d '\r')")/Downloads"
cp /home/boris/Pub_Scaled_cPIKAN/runs/trial011_campaign/campaign_report.json \
  "$WIN_DOWNLOADS/trial011_campaign_report.json"
```

Send trial011_campaign_report.json. Keep .pt checkpoints for further diagnostics.
CPU smoke: add --smoke and choose a new output directory. Resume: add --resume.
