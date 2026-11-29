"""Bounded L1 tuning, explicit Krylov schedules, and paired Adam comparison."""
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
from compare_time import save
from diffusion_objective import make_setup, DiffusionObjective
from lazy_newton_schedules import LazyCubicConfig, initial_state, lazy_cubic_step, SubproblemFailed

ROOT=Path(__file__).parent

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
    for r in runs:
        for ax,key in zip(axs,['loss','relative_l2']):
            ax.semilogy([x['seconds'] for x in r['history']],[x[key] for x in r['history']],label=f"{r['name']} s{r['seed']}");ax.set(xlabel='Optimization seconds',ylabel=key);ax.grid(alpha=.2)
    if runs:axs[0].legend(fontsize=6,ncol=2)
    fig.tight_layout();fig.savefig(out/'curve.tmp.png',dpi=120);plt.close(fig);(out/'curve.tmp.png').replace(out/'curve.png')
    elapsed=(d.get('ended_unix') or time.time())-d['started_unix'];h,rem=divmod(int(elapsed),3600);m,s=divmod(rem,60)
    rows=''.join(f"<tr><td>{r['phase']}/{r['name']}</td><td>{r['seed']}</td><td>{r['status']}</td><td>{r['history'][-1]['step'] if r['history'] else 0}</td><td>{r['history'][-1]['loss'] if r['history'] else ''}</td><td>{r['history'][-1]['relative_l2'] if r['history'] else ''}</td></tr>" for r in d['runs'].values())
    html=f'<html><head><meta http-equiv="refresh" content="10"></head><body><h2>G04 campaign: {phase}</h2><p>{d["status"]} | elapsed {h:02}:{m:02}:{s:02} | limit {d["protocol"]["hours"]} hours</p><img width="100%" src="curve.png?t={time.time()}"><table border="1"><tr><th>Run</th><th>Seed</th><th>Status</th><th>Steps</th><th>Loss</th><th>L2</th></tr>{rows}</table></body></html>'
    tmp=out/'dashboard.tmp';tmp.write_text(html);tmp.replace(out/'dashboard.html')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('runs/g04_campaign'))
    p.add_argument('--hours',type=float,default=10)
    p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--watch',action='store_true')
    a=p.parse_args()
    if a.watch:
        while True:plot(a.out);time.sleep(10)
    if not 0<a.hours<=10:p.error('hours must be in (0,10]')
    device='cpu' if a.smoke else 'cuda'
    if not a.smoke and (not torch.cuda.is_available() or str(torch.__version__)!='2.8.0+cu128' or torch.version.cuda!='12.8'):p.error('Requires torch 2.8.0+cu128 CUDA')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    a.out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(a.out/'.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:p.error('Another campaign owns output')
    path=a.out/'campaign_report.json'
    protocol=dict(hours=a.hours,smoke=a.smoke,torch=str(torch.__version__),device=device,source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['g04_campaign.py','lazy_newton_schedules.py','diffusion_objective.py','compare_time.py']})
    if a.resume:
        d=json.loads(path.read_text())
        if d['protocol']!=protocol:p.error('Resume source/protocol mismatch')
    else:
        if path.exists():p.error('Output exists: --resume or new --out')
        d=dict(status='running',started_unix=time.time(),protocol=protocol,runs={},plans={},selections={},runtime=dict(cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name() if not a.smoke else None,tf32=False,amp=False))
    d['status']='running';d.pop('ended_unix',None);save(path,d)
    deadline=d['started_unix']+a.hours*3600
    tuning_deadline=deadline-(7200 if not a.smoke else 0)
    seconds1,seconds2,seconds3=(1,1,1) if a.smoke else (450,1500,900)
    maxsteps=6 if a.smoke else 1000
    base=asdict(LazyCubicConfig(L0=.930081664755406,L1=140.7022678502774,alpha=1,hessian_period=5,budgets=(20,40,60)))
    proc=subprocess.Popen([sys.executable,__file__,'--watch','--out',str(a.out)])
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    def trial(phase,name,cfg,seed,budget,cutoff,method='newton'):
        key=f'{phase}_{name}_seed{seed}';file=a.out/f'{key}.pt';d['phase']=phase
        if key in d['runs'] and d['runs'][key]['status'] in ['completed','failed','cutoff']:return
        if time.time()>=cutoff:return
        setup=make_setup(seed,a.smoke);obj=DiffusionObjective(setup,device);opt=None;state=None
        r=dict(name=name,phase=phase,seed=seed,method=method,config=cfg,budget_seconds=budget,max_steps=maxsteps if phase!='comparison' else None,status='running',history=[],weights_sha256=setup['weights_sha256'],data_sha256=setup['data_sha256'],solver_budgets={},hvp_calls=0)
        elapsed=0.;step=0;accepted=0.
        def checkpoint():
            tmp=file.with_suffix('.tmp');torch.save(dict(run=r,state=state,w=w.detach(),optimizer=opt.state_dict() if opt else None,elapsed=elapsed,step=step,accepted=accepted),tmp);tmp.replace(file);save(path,d)
        def record():
            r['history'].append(dict(step=step,seconds=accepted,loss=float(obj.value(w)),relative_l2=obj.relative_l2(w)))
            print(key,r['history'][-1],flush=True)
        try:
            w=obj.flat_params().requires_grad_(method=='adam')
            if file.exists():
                old=torch.load(file,map_location=device,weights_only=False);r=old['run'];state=old['state'];elapsed=old['elapsed'];step=old['step'];accepted=old['accepted'];w=old['w'].detach().requires_grad_(method=='adam')
            d['runs'][key]=r
            if not r['history']:record()
            sync();start=time.perf_counter()
            if method=='adam':
                opt=torch.optim.Adam([w],lr=.001)
                if file.exists():opt.load_state_dict(old['optimizer'])
            elif state is None:state=initial_state(obj,LazyCubicConfig(**cfg))
            else:obj.hvp(torch.zeros_like(w),state['anchor'])
            sync();elapsed+=time.perf_counter()-start;last_log=elapsed
            converged=False
            while elapsed<budget and (phase=='comparison' or step<maxsteps) and time.time()<cutoff:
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
            r.update(status='cutoff' if time.time()>=cutoff and elapsed<budget and not converged and (phase=='comparison' or step<maxsteps) else 'completed',steps=step,optimization_seconds=elapsed,endpoint_seconds=accepted)
            checkpoint()
        except (SubproblemFailed,FloatingPointError,ValueError,torch.linalg.LinAlgError) as exc:
            if state is not None and method=='newton':w=state['w'];step=state['step']
            if r['history'] and r['history'][-1]['step']!=step:record()
            r.update(status='failed',error=str(exc),failure_diagnostics=getattr(exc,'diagnostics',None))
            # Finite failure text remains available even if diagnostic values are nonfinite.
            r['failure_diagnostics']=finite_json(r['failure_diagnostics']) if r['failure_diagnostics'] is not None else None
            checkpoint()
        except KeyboardInterrupt:
            checkpoint();raise
        finally:obj.clear_hessian()
    def group(phase,configs,seeds,budget):
        d['plans'][phase]=dict(configs=configs,seeds=seeds,budget=budget);save(path,d)
        for i,seed in enumerate(seeds):
            names=list(configs);names=names[i:]+names[:i]
            for name in names:trial(phase,name,configs[name],seed,budget,tuning_deadline)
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
        factors=[.25,.5,1,2,4] if not a.smoke else [1,2]
        l1={f'L1x{f:g}':dict(base,L1=base['L1']*f) for f in factors}
        group('l1_screen',l1,[0],seconds1)
        selected=rank(l1,['l1_screen'],[0])[:2]
        finalists={n:l1[n] for n in selected}
        group('l1_confirm',finalists,[1,2] if not a.smoke else [1],seconds1)
        robust=rank(finalists,['l1_screen','l1_confirm'],[0,1,2] if not a.smoke else [0,1])
        best=l1[robust[0]] if robust else base
        d['selections']['l1']=dict(config=best,robust=bool(robust),ranking=robust)
        schedules=[[20,40,60],[20,40,60,80,120],[40,60,80,120]]
        configs={f'{center}_s{i}':dict(cfg,budgets=b,cubic_iters=b[0],cubic_iters_max=b[-1]) for center,cfg in [('baseline',base),('tuned',best)] for i,b in enumerate(schedules)}
        group('krylov_screen',configs,[0],seconds2)
        ordered=rank(configs,['krylov_screen'],[0])
        selected=[next((n for n in ordered if n.startswith(center+'_')),None) for center in ['baseline','tuned']]
        finalists={n:configs[n] for n in selected if n is not None}
        group('krylov_confirm',finalists,[1,2] if not a.smoke else [1],seconds2)
        robust=rank(finalists,['krylov_screen','krylov_confirm'],[0,1,2] if not a.smoke else [0,1])
        winner=configs[robust[0]] if robust else best
        d['selections']['krylov']=dict(config=winner,robust=bool(robust),ranking=robust)
        # Freeze selection before looking at comparison seeds; reserve time for all four runs.
        if 'comparison_budget' not in d:
            d['comparison_budget']=min(seconds3,max(0.,(deadline-time.time()-60)/6)) if not a.smoke else seconds3
        budget=d['comparison_budget'];d['comparison_config']=winner;save(path,d)
        if budget>= (300 if not a.smoke else .1):
            for i,seed in enumerate([6,7] if not a.smoke else [3]):
                for method in (['adam','newton'] if i==0 else ['newton','adam']):trial('comparison',method,winner,seed,budget,deadline,method)
        rows=[r for r in d['runs'].values() if r['phase']=='comparison']
        d['summary']={method:{key:statistics.median(r['history'][-1][key] for r in rows if r['method']==method) for key in ['loss','relative_l2']} for method in ['adam','newton']} if len(rows)==(2 if a.smoke else 4) and all(r['status']=='completed' for r in rows) else None
        d['truncated_stages']=[phase for phase,plan in d['plans'].items() if any(f'{phase}_{name}_seed{seed}' not in d['runs'] or d['runs'][f'{phase}_{name}_seed{seed}']['status']=='cutoff' for name in plan['configs'] for seed in plan['seeds'])]
        d['status']=('completed_with_truncated_tuning' if d['truncated_stages'] else 'completed') if d['summary'] is not None else 'incomplete_comparison'
    except KeyboardInterrupt:d['status']='paused'
    except Exception as exc:d.update(status='error',error=str(exc));raise
    finally:
        d['ended_unix']=time.time();save(path,d);proc.terminate();proc.wait();plot(a.out)

if __name__=='__main__':main()
