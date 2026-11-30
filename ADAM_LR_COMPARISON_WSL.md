# Adam LR tuning and paired Newton comparison (M=6)

Constant Adam LR is tuned with Optuna 4.6.0 (TPE, no pruning): six log-scale
candidates in [1e-4, 1e-2], including controls 0.001 and 0.0003. Each gets
450 optimization seconds on seed 0. The best two by endpoint training loss,
plus 0.001 if absent, are confirmed on seeds 1 and 2. Select by median endpoint
training loss across all three seeds; failed configurations are ineligible.
Six trials is a small search, not evidence that the global optimum is found.
Short-budget LR selection can differ from the best LR at 1800 seconds.

Freeze the LR, then compare Adam, trial_002 and trial_011 on held-out seeds
8, 9, 10 with 1800 optimization seconds per method and seed. There is no step
limit. Method order rotates; starting weights and fixed collocation points
match within each seed (hashes in the report). Relative L2 is diagnostic, not
the LR selection objective. The PDE, full batch, precision and loss weights
are unchanged from previous experiments. No AMP or TF32.

| Method | L0 | L1 | alpha |
|---|---:|---:|---:|
| trial_002 | 4.347157550808684 | 22.797819257545314 | 1.2233921445038554 |
| trial_011 | 0.42004168200420927 | 243.08178149075988 | 1.0497147981924668 |

Both Newton configurations retain m=5, Krylov 20→40→60, residual tolerance
0.01. No solver changes or retries with relaxed tolerance. A failed solver
terminates that run, marks its endpoint on the chart, and allows other runs
to continue. Failed methods get no full-budget aggregate; their last valid
iterate is not carried forward to the time horizon.

Time counts synchronized optimizer initialization and updates, excluding
validation, plotting and checkpoints. An update crossing the budget is
discarded; the report records the actual last accepted endpoint time. Thus
endpoints can be short by roughly one Newton update. Natural gradient-tolerance
termination is also allowed. Wall time is displayed separately.

## Run in WSL

```bash
cd /home/boris/Pub_Scaled_cPIKAN
git pull --ff-only
# Already installed for the previous Optuna experiment; does not replace torch.
uv pip install --python ~/l0l1-hessian-fresh/.venv/bin/python 'optuna==4.6.0'
OMP_NUM_THREADS=1 ~/l0l1-hessian-fresh/.venv/bin/python -u \
  Scaled_cPIKAN_Diff/adam_lr_comparison.py --out runs/adam_lr_comparison
```

Expected optimization time is 5 h 45 min–6 h; allow approximately 7–10 h wall
time for evaluation and checkpoint overhead. This is an estimate, not a hard
campaign deadline; numerical failures can shorten it.

In another WSL terminal, after the first dashboard file appears:

```bash
explorer.exe "$(wslpath -w /home/boris/Pub_Scaled_cPIKAN/runs/adam_lr_comparison/dashboard.html)"
```

Loss and relative L2 versus optimization time refresh every 10 seconds in a
separate CPU process. The page shows the current phase, per-run status and
elapsed wall time. Checkpoints and JSON are updated about every 10 optimization
seconds. To resume an interrupted run, repeat its command with `--resume`.
Keep the whole output directory, including SQLite and .pt files, for resume.
Do not change code, options or environment while resuming.

## Send results

```bash
WIN_DOWNLOADS="$(wslpath -u "$(powershell.exe -NoProfile -Command '[Environment]::GetFolderPath("UserProfile")' | tr -d '\r')")/Downloads"
cp /home/boris/Pub_Scaled_cPIKAN/runs/adam_lr_comparison/campaign_report.json \
  "$WIN_DOWNLOADS/adam_lr_comparison_report.json"
explorer.exe "$(wslpath -w "$WIN_DOWNLOADS")"
```

Send `adam_lr_comparison_report.json`: it contains all tuning and comparison
curves, frozen LR, exact Newton parameters, seeds, initialization hashes and
failure diagnostics. No archive or checkpoints needed for analysis.

CPU integration smoke test (not a scientific experiment):

```bash
python Scaled_cPIKAN_Diff/adam_lr_comparison.py --smoke --out runs/adam_lr_smoke
```
