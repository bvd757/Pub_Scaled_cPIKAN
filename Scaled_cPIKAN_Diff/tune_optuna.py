"""Sequential TPE search: 300 paired steps, then extend finalists to 800."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
import optuna
from compare_time import save
from lazy_newton import LazyCubicConfig

ROOT=Path(__file__).parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('runs/optuna_g04'))
    p.add_argument('--trials',type=int,default=12)
    p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.trials<2:p.error('Need at least baseline and alpha=1.1 trials')
    if optuna.__version__!='4.6.0':p.error('Install pinned optuna==4.6.0')
    a.out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(a.out/'.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:p.error('Study already running')
    path=a.out/'optuna_report.json'
    base=dict(L0=.930081664755406,L1=140.7022678502774,alpha=1.)
    ranges=dict(L0=[base['L0']/10,base['L0']*10],L1=[base['L1']/10,base['L1']*10],alpha=[1.,1.3])
    seeds=[0,1] if a.smoke else [0,1,2];budgets=[3,6] if a.smoke else [300,800]
    n=2 if a.smoke else a.trials
    spec=dict(trials=n,seeds=seeds,budgets=budgets,ranges=ranges,optuna=optuna.__version__,smoke=a.smoke,source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['tune_optuna.py','optuna_trial_runner.py','lazy_newton.py','diffusion_objective.py']})
    if a.resume:
        d=json.loads(path.read_text())
        if d['protocol']!=spec:p.error('Source/protocol mismatch on resume')
    else:
        if path.exists() or (a.out/'study.sqlite3').exists():p.error('Existing output; use --resume')
        d=dict(protocol=spec,started_unix=time.time(),status='running',candidates={},reports={},screening={},finalists=None,ranking=None)
    d.update(status='running');d.pop('ended_unix',None)
    study=optuna.create_study(study_name='g04_300_800',storage='sqlite:///'+str((a.out/'study.sqlite3').resolve()),direction='minimize',load_if_exists=True,sampler=optuna.samplers.TPESampler(seed=42,n_startup_trials=6,multivariate=True),pruner=optuna.pruners.NopPruner())
    if not study.trials:
        study.enqueue_trial(base);study.enqueue_trial(dict(base,alpha=1.1))
    child=None
    def persist():
        save(path,d)
        elapsed=(d.get('ended_unix') or time.time())-d['started_unix'];h,rem=divmod(int(elapsed),3600);m,s=divmod(rem,60)
        rows=[]
        for key,report in d['reports'].items():
            params=d['candidates'][key];values=report['runs']
            for r in values:
                if not r['history']:continue
                last=r['history'][-1]
                rows.append(f'<tr><td>{key}</td><td>{params["L0"]:.5g}</td><td>{params["L1"]:.5g}</td><td>{params["alpha"]:.4f}</td><td>{r["seed"]}</td><td>{r["status"]}</td><td>{last["step"]}</td><td>{last["loss"]:.5g}</td><td>{last["relative_l2"]:.5g}</td></tr>')
        active=d.get('active');embed=f'<iframe width="100%" height="780" src="{active}/dashboard.html"></iframe>' if active else ''
        html=f'<html><head><meta http-equiv="refresh" content="10"></head><body><h2>Optuna 300 → 800: {d["status"]}</h2><p>Elapsed {h:02}:{m:02}:{s:02}; phase {d.get("phase", "starting")}; candidate {active}</p>{embed}<table border="1"><tr><th>Trial</th><th>L0</th><th>L1</th><th>alpha</th><th>Seed</th><th>Status</th><th>Steps</th><th>Loss</th><th>L2</th></tr>{"".join(rows)}</table></body></html>'
        tmp=a.out/'dashboard.tmp';tmp.write_text(html);tmp.replace(a.out/'dashboard.html')
    def run(number,params,budget):
        nonlocal child
        key=f'trial_{number:03d}';d['active']=key;d['candidates'][key]=params
        folder=a.out/key;folder.mkdir(exist_ok=True);report_path=folder/'period_report.json'
        cfg=asdict(LazyCubicConfig(**params,hessian_period=5,cubic_iters=20,cubic_iters_max=60))
        config=folder/'config.json';save(config,{key:cfg})
        def collect():
            if report_path.exists():d['reports'][key]=json.loads(report_path.read_text())
            persist()
        if report_path.exists():
            prev=json.loads(report_path.read_text())
            if prev['status']=='completed' and prev['protocol']['max_steps']>=budget:collect();return prev
        cmd=[sys.executable,str(ROOT/'optuna_trial_runner.py'),'--report',str(ROOT/'newton_tuning_reference.json'),'--config-file',str(config),'--out',str(folder),'--max-steps',str(budget),'--seeds',*[str(seed) for seed in seeds]]
        if report_path.exists():cmd+=['--resume','--extend']
        if a.smoke:cmd+=['--device','cpu','--smoke']
        child=subprocess.Popen(cmd)
        while child.poll() is None:time.sleep(1 if a.smoke else 5);collect()
        collect()
        if child.returncode or d['reports'][key]['status']!='completed':raise RuntimeError(f'{key} interrupted or crashed; use --resume')
        child=None;return d['reports'][key]
    def score(report,budget):
        rows=report['runs'];ok=len(rows)==len(seeds) and all(r['status']=='completed' and (r['history'][-1]['step']>=budget or r.get('stop_reason')=='gradient_tolerance') for r in rows)
        return dict(eligible=ok,median_loss=statistics.median(r['history'][-1]['loss'] for r in rows) if ok else None,median_l2=statistics.median(r['history'][-1]['relative_l2'] for r in rows) if ok else None)
    try:
        d['phase']='screening';persist()
        for number in range(n):
            existing=study.get_trials(deepcopy=False)
            frozen=next((t for t in existing if t.number==number),None)
            if frozen and frozen.state.is_finished():continue
            if frozen and frozen.state==optuna.trial.TrialState.RUNNING:
                trial=optuna.trial.Trial(study,frozen._trial_id)
            else:
                # Per-trial deterministic sampler seed also survives process restart.
                study.sampler=optuna.samplers.TPESampler(seed=42+number,n_startup_trials=6,multivariate=True)
                trial=study.ask()
            params={name:trial.suggest_float(name,*bounds,log=name!='alpha') for name,bounds in ranges.items()}
            report=run(trial.number,params,budgets[0]);result=score(report,budgets[0])
            key=f'trial_{trial.number:03d}';d['screening'][key]=result;persist()
            trial.set_user_attr('eligible',result['eligible'])
            # Finite penalty teaches the sampler about failed settings; never eligible for promotion.
            study.tell(trial,result['median_loss'] if result['eligible'] else 1e30)
        if d['finalists'] is None:
            ranked=sorted((k for k,v in d['screening'].items() if v['eligible'] and k!='trial_000'),key=lambda k:d['screening'][k]['median_loss'])
            d['finalists']=ranked[:3]+['trial_000'];persist()
        d['phase']='confirmation'
        ranking=[]
        for key in d['finalists']:
            report=run(int(key.split('_')[1]),d['candidates'][key],budgets[1])
            ranking.append(dict(candidate=key,params=d['candidates'][key],**score(report,budgets[1])))
        ranking.sort(key=lambda r:r['median_loss'] if r['eligible'] else float('inf'))
        d['ranking']=ranking;d['winner']=next((r for r in ranking if r['eligible']),None)
        d['status']='completed' if d['winner'] else 'no_robust_winner'
    except KeyboardInterrupt:d['status']='paused'
    except Exception as exc:d.update(status='error',error=str(exc));raise
    finally:
        if child and child.poll() is None:child.send_signal(signal.SIGINT);child.wait()
        d['ended_unix']=time.time();persist()

if __name__=='__main__':main()
