"""Tune Adam learning rate, then compare against fixed trial_002 and trial_011."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time
import torch
import optuna
from compare_time import save
from diffusion_objective import make_setup, DiffusionObjective
from lazy_newton import LazyCubicConfig, initial_state, lazy_cubic_step, SubproblemFailed

ROOT=Path(__file__).parent

class CampaignDeadline(Exception):
    pass

def finite_json(value):
    if isinstance(value,float):return value if math.isfinite(value) else None
    if isinstance(value,dict):return {k:finite_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [finite_json(v) for v in value]
    return value

def plot(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d=json.loads((out/'campaign_report.json').read_text())
    phase=d.get('phase','starting');runs=[r for r in d['runs'].values() if r['phase']==phase]
    fig,axs=plt.subplots(1,2,figsize=(13,4))
    if phase=='comparison':runs=runs+d.get('historical_newton',{}).get('runs',[])
    for r in runs:
        for ax,key in zip(axs,['loss','relative_l2']):
            ax.semilogy([x['seconds'] for x in r['history']],[x[key] for x in r['history']],linestyle='--' if r.get('historical') else '-',label=f"{r['name']} s{r['seed']}");ax.set(xlabel='Optimization seconds',ylabel=key);ax.grid(alpha=.2)
            if r['status']=='failed' and r['history']:
                ax.plot(r['history'][-1]['seconds'],r['history'][-1][key],'rx',markersize=9)
    if runs:axs[0].legend(fontsize=6,ncol=2)
    fig.tight_layout();fig.savefig(out/'curve.tmp.png',dpi=120);plt.close(fig);(out/'curve.tmp.png').replace(out/'curve.png')
    elapsed=(d.get('ended_unix') or time.time())-d['started_unix'];h,rem=divmod(int(elapsed),3600);m,s=divmod(rem,60)
    rows=''.join(f"<tr><td>{r['phase']}/{r['name']}</td><td>{r['seed']}</td><td>{r['status']}</td><td>{r['history'][-1]['step'] if r['history'] else 0}</td><td>{r['history'][-1]['loss'] if r['history'] else ''}</td><td>{r['history'][-1]['relative_l2'] if r['history'] else ''}</td></tr>" for r in d['runs'].values())
    budget=d.get('comparison_budget', d['protocol']['compare_seconds'])
    historical_note='Dashed: historical Newton (not rerun); curves stop at last observation.' if d.get('historical_newton') else ''
    html=f'<html><head><meta http-equiv="refresh" content="10"></head><body><h2>Adam LR comparison: {phase}</h2><p>{d["status"]} | elapsed {h:02}:{m:02}:{s:02} | equal time per final run: {budget} s</p><p>{historical_note}</p><img width="100%" src="curve.png?t={time.time()}"><table border="1"><tr><th>Run</th><th>Seed</th><th>Status</th><th>Steps</th><th>Loss</th><th>L2</th></tr>{rows}</table></body></html>'
    tmp=out/'dashboard.tmp';tmp.write_text(html);tmp.replace(out/'dashboard.html')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('runs/adam_lr_comparison'))
    p.add_argument('--historical-newton',action='store_true',help='Run only Adam; compare with bundled historical Newton seeds 0,1,2')
    p.add_argument('--wall-seconds',type=float,default=None,help='Wall-time limit per invocation, with graceful checkpoint shutdown')
    p.add_argument('--lr-trials',type=int,default=6)
    p.add_argument('--lr-seconds',type=float,default=450)
    p.add_argument('--compare-seconds',type=float,default=1800)
    p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--watch',action='store_true')
    a=p.parse_args()
    if a.watch:
        while True:plot(a.out);time.sleep(10)
    if a.lr_trials<2 or a.lr_seconds<=0 or a.compare_seconds<=0:p.error('Need >=2 LR trials and positive budgets')
    if a.wall_seconds is not None and a.wall_seconds<=0:p.error('Wall-time limit must be positive')
    invocation_started=time.time()
    if optuna.__version__!='4.6.0':p.error('Requires optuna==4.6.0')
    device='cpu' if a.smoke else 'cuda'
    if not a.smoke and (not torch.cuda.is_available() or str(torch.__version__)!='2.8.0+cu128' or torch.version.cuda!='12.8'):p.error('Requires torch 2.8.0+cu128 CUDA')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    a.out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(a.out/'.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:p.error('Another campaign owns output')
    path=a.out/'campaign_report.json'
    protocol=dict(lr_trials=a.lr_trials,lr_seconds=a.lr_seconds,compare_seconds=a.compare_seconds,optuna=optuna.__version__,smoke=a.smoke,torch=str(torch.__version__),device=device,source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['adam_lr_comparison.py','lazy_newton.py','diffusion_objective.py','compare_time.py']})
    if a.wall_seconds is not None:protocol['wall_seconds']=a.wall_seconds
    reference=None
    if a.historical_newton:
        reference_path=ROOT/'adam_historical_newton.json'
        reference=json.loads(reference_path.read_text())
        protocol['historical_newton_sha256']=hashlib.sha256(reference_path.read_bytes()).hexdigest()
    if a.resume:
        d=json.loads(path.read_text())
        if d['protocol']!=protocol:p.error('Resume source/protocol mismatch')
    else:
        if path.exists():p.error('Output exists: --resume or new --out')
        d=dict(status='running',started_unix=time.time(),protocol=protocol,runs={},plans={},selections={},runtime=dict(cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name() if not a.smoke else None,tf32=False,amp=False))
    d['status']='running';d.pop('ended_unix',None);save(path,d)
    deadline=invocation_started+a.wall_seconds if a.wall_seconds is not None else float('inf')
    lr_seconds=1 if a.smoke else a.lr_seconds
    comparison_seconds=1 if a.smoke else a.compare_seconds
    n_trials=2 if a.smoke else a.lr_trials
    comparison_seeds=[8] if a.smoke else [8,9,10]
    tuning_seeds=[0,1] if a.smoke else [0,1,2]
    if reference:
        comparison_seeds=[0] if a.smoke else [0,1,2]
        tuning_seeds=[3,4] if a.smoke else [3,4,5]
        d['historical_newton']=reference
    d['tuning_seeds']=tuning_seeds
    if reference and not a.smoke:
        for seed in comparison_seeds:
            setup=make_setup(seed,False)
            for old_run in reference['runs']:
                if old_run['seed']==seed and any(setup[k]!=old_run[k] for k in ['weights_sha256','data_sha256']):
                    p.error('Historical initialization/data mismatch. Use the original WSL environment; no training was started.')
    fixed={
        'trial_002':asdict(LazyCubicConfig(L0=4.347157550808684,L1=22.797819257545314,alpha=1.2233921445038554)),
        'trial_011':asdict(LazyCubicConfig(L0=.42004168200420927,L1=243.08178149075988,alpha=1.0497147981924668)),
    }
    d['newton_configs']=fixed
    study=optuna.create_study(study_name='adam_lr',storage='sqlite:///'+str((a.out/'adam_lr.sqlite3').resolve()),direction='minimize',load_if_exists=True,sampler=optuna.samplers.TPESampler(seed=100,n_startup_trials=3),pruner=optuna.pruners.NopPruner())
    if not study.trials:
        study.enqueue_trial({'lr':.001});study.enqueue_trial({'lr':.0003})
    proc=subprocess.Popen([sys.executable,__file__,'--watch','--out',str(a.out)])
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    def trial(phase,name,cfg,seed,budget,cutoff,method='newton'):
        key=f'{phase}_{name}_seed{seed}';file=a.out/f'{key}.pt';d['phase']=phase
        if key in d['runs'] and d['runs'][key]['status'] in ['completed','failed']:return
        if time.time()>=cutoff:raise CampaignDeadline()
        setup=make_setup(seed,a.smoke);obj=DiffusionObjective(setup,device);opt=None;state=None
        if reference and phase=='comparison' and not a.smoke:
            for old_run in reference['runs']:
                if old_run['seed']==seed and any(setup[k]!=old_run[k] for k in ['weights_sha256','data_sha256']):
                    raise RuntimeError('Historical initialization/data mismatch; comparison aborted')
        r=dict(name=name,phase=phase,seed=seed,method=method,config=cfg,budget_seconds=budget,max_steps=None,status='running',history=[],weights_sha256=setup['weights_sha256'],data_sha256=setup['data_sha256'],solver_budgets={},hvp_calls=0)
        elapsed=0.;step=0;accepted=0.
        def checkpoint():
            tmp=file.with_suffix('.tmp');torch.save(dict(run=r,state=state,w=w.detach(),optimizer=opt.state_dict() if opt else None,elapsed=elapsed,step=step,accepted=accepted),tmp);tmp.replace(file);save(path,d)
        def record():
            row=dict(step=step,seconds=accepted,loss=float(obj.value(w)),relative_l2=obj.relative_l2(w))
            if not all(math.isfinite(row[k]) for k in ['loss','relative_l2']):raise FloatingPointError('Nonfinite endpoint metrics')
            r['history'].append(row)
            print(key,r['history'][-1],flush=True)
        try:
            w=obj.flat_params().requires_grad_(method=='adam')
            if file.exists():
                old=torch.load(file,map_location=device,weights_only=False);r=old['run'];state=old['state'];elapsed=old['elapsed'];step=old['step'];accepted=old['accepted'];w=old['w'].detach().requires_grad_(method=='adam')
            d['runs'][key]=r
            if not r['history']:record()
            sync();start=time.perf_counter()
            if method=='adam':
                opt=torch.optim.Adam([w],lr=cfg['lr'])
                if file.exists():opt.load_state_dict(old['optimizer'])
            elif state is None:state=initial_state(obj,LazyCubicConfig(**cfg))
            else:obj.hvp(torch.zeros_like(w),state['anchor'])
            sync();elapsed+=time.perf_counter()-start;last_log=elapsed
            converged=False
            while elapsed<budget and time.time()<cutoff:
                sync();start=time.perf_counter();previous=w.detach().clone()
                if method=='adam':
                    opt.zero_grad(set_to_none=True);obj.loss(w).backward();opt.step();next_state=None;diag=None
                else:
                    result=lazy_cubic_step(obj,LazyCubicConfig(**cfg),'gradient',state)
                    if result is None:converged=True;break
                    next_state,diag=result;w=next_state['w']
                sync();elapsed+=time.perf_counter()-start
                if elapsed>budget:w=previous;break
                if not bool(torch.isfinite(w).all()):raise FloatingPointError('Nonfinite weights')
                if next_state is not None:
                    state=next_state;k=str(diag['krylov_budget']);r['solver_budgets'][k]=r['solver_budgets'].get(k,0)+1;r['hvp_calls']+=diag['hvp_calls']
                step+=1;accepted=elapsed
                if elapsed-last_log>=10:record();checkpoint();last_log=elapsed
            if r['history'][-1]['step']!=step:record()
            r.update(status='cutoff' if time.time()>=cutoff and elapsed<budget and not converged else 'completed',steps=step,optimization_seconds=elapsed,endpoint_seconds=accepted)
            checkpoint()
            if r['status']=='cutoff':raise CampaignDeadline()
        except (SubproblemFailed,FloatingPointError,ValueError,torch.linalg.LinAlgError) as exc:
            if state is not None and method=='newton':w=state['w'];step=state['step']
            if r['history'] and r['history'][-1]['step']!=step:
                try:record()
                except FloatingPointError:pass
            r.update(status='failed',error=str(exc),failure_diagnostics=getattr(exc,'diagnostics',None))
            # Finite failure text remains available even if diagnostic values are nonfinite.
            r['failure_diagnostics']=finite_json(r['failure_diagnostics']) if r['failure_diagnostics'] is not None else None
            checkpoint()
        except KeyboardInterrupt:
            checkpoint();raise
        finally:obj.clear_hessian()
    def rank(configs,phases,seeds):
        rows=[]
        for name,cfg in configs.items():
            rs=[r for r in d['runs'].values() if r['phase'] in phases and r['name']==name]
            losses=[]
            for seed in seeds:
                match=next((r for r in rs if r['seed']==seed and r['status']=='completed'),None)
                if match:losses.append(match['history'][-1]['loss'])
            if len(losses)==len(seeds):rows.append((statistics.median(losses),name))
        return [name for _,name in sorted(rows)]
    try:
        for number in range(n_trials):
            previous=next((t for t in study.get_trials(deepcopy=False) if t.number==number),None)
            if previous and previous.state.is_finished():continue
            if previous and previous.state==optuna.trial.TrialState.RUNNING:
                suggestion=optuna.trial.Trial(study,previous._trial_id)
            else:
                study.sampler=optuna.samplers.TPESampler(seed=100+number,n_startup_trials=3)
                suggestion=study.ask()
            lr=suggestion.suggest_float('lr',1e-4,1e-2,log=True)
            name=f'lr_{suggestion.number:02d}'
            trial('lr_screen',name,{'lr':lr},tuning_seeds[0],lr_seconds,deadline,'adam')
            r=d['runs'][f'lr_screen_{name}_seed{tuning_seeds[0]}']
            suggestion.set_user_attr('eligible',r['status']=='completed')
            study.tell(suggestion,r['history'][-1]['loss'] if r['status']=='completed' else 1e30)
        candidates={r['name']:r['config'] for r in d['runs'].values() if r['phase']=='lr_screen'}
        if 'lr_finalists' not in d:
            # Keep original lr=0.001 as a control even if short-run selection rejects it.
            selected=rank(candidates,['lr_screen'],[tuning_seeds[0]])[:2]
            d['lr_finalists']=selected+(['lr_00'] if 'lr_00' not in selected else [])
            save(path,d)
        for seed in tuning_seeds[1:]:
            for name in d['lr_finalists']:trial('lr_confirm',name,candidates[name],seed,lr_seconds,deadline,'adam')
        ranked=rank({n:candidates[n] for n in d['lr_finalists']},['lr_screen','lr_confirm'],tuning_seeds)
        if not ranked:raise RuntimeError('No Adam learning rate completed all tuning seeds; inspect report')
        if 'selected_lr' not in d:d['selected_lr']=candidates[ranked[0]]['lr']
        d['lr_ranking']=[dict(name=n,lr=candidates[n]['lr'],median_loss=statistics.median(r['history'][-1]['loss'] for r in d['runs'].values() if r['name']==n and r['phase'] in ['lr_screen','lr_confirm'])) for n in ranked]
        d['comparison_budget']=comparison_seconds;d['comparison_seeds']=comparison_seeds;save(path,d)
        names=['adam'] if reference else ['adam','trial_002','trial_011']
        for i,seed in enumerate(comparison_seeds):
            for name in names[i:]+names[:i]:
                cfg={'lr':d['selected_lr']} if name=='adam' else fixed[name]
                trial('comparison',name,cfg,seed,comparison_seconds,deadline,'adam' if name=='adam' else 'newton')
        rows=[r for r in d['runs'].values() if r['phase']=='comparison']
        summary={}
        for name in names:
            rs=[r for r in rows if r['name']==name];eligible=len(rs)==len(comparison_seeds) and all(r['status']=='completed' for r in rs)
            summary[name]=dict(eligible=eligible,successful_runs=sum(r['status']=='completed' for r in rs),expected_runs=len(comparison_seeds),median_loss=statistics.median(r['history'][-1]['loss'] for r in rs) if eligible else None,median_l2=statistics.median(r['history'][-1]['relative_l2'] for r in rs) if eligible else None)
        if reference:
            pairs=[]
            for old in reference['runs']:
                current=next((r for r in rows if r['seed']==old['seed']),None)
                if current is None or not current['history']:continue
                matched=all(current[k]==old[k] for k in ['weights_sha256','data_sha256'])
                horizon=min(current['history'][-1]['seconds'],old['history'][-1]['seconds'])
                adam_point=max((p for p in current['history'] if p['seconds']<=horizon),key=lambda p:p['seconds'])
                newton_point=max((p for p in old['history'] if p['seconds']<=horizon),key=lambda p:p['seconds'])
                pairs.append(dict(newton=old['name'],seed=old['seed'],initialization_matches=matched,
                    horizon_seconds=horizon,adam=adam_point,newton_point=newton_point,
                    newton_status=old['status'],adam_status=current['status'],
                    note='Last measured points at or before common horizon; no interpolation or extrapolation. Failed Newton is not a full-budget success.'))
            d['historical_pairs']=pairs
        d['summary']=summary
        d['status']='completed' if all(r['status']=='completed' for r in rows) else 'completed_with_failures'
    except CampaignDeadline:d['status']='time_limit'
    except KeyboardInterrupt:d['status']='paused'
    except Exception as exc:d.update(status='error',error=str(exc));raise
    finally:
        d['ended_unix']=time.time();save(path,d);proc.terminate();proc.wait();plot(a.out)

if __name__=='__main__':main()
