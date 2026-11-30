"""Long paired Newton runs at a fixed outer-step budget."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import torch
from compare_time import save
from diffusion_objective import make_setup, DiffusionObjective
from lazy_newton import LazyCubicConfig, initial_state, lazy_cubic_step, SubproblemFailed


def render(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d=json.loads((out/'period_report.json').read_text())
    elapsed=max(0.,d.get('stopped_unix',time.time())-d.get('started_unix',time.time()))
    hours, remainder=divmod(int(elapsed),3600)
    minutes, seconds=divmod(remainder,60)
    table='<table border="1"><tr><th>Configuration</th><th>L0</th><th>L1</th><th>Status</th><th>Seconds</th><th>Loss</th><th>L2</th></tr>'
    for r in d['runs']:
        if not r['history']:continue
        cfg=d['configs'][r['name']];last=r['history'][-1]
        table+=f'<tr><td>{r["name"]}</td><td>{cfg["L0"]:.5g}</td><td>{cfg["L1"]:.5g}</td><td>{r["status"]}</td><td>{last["seconds"]:.1f}</td><td>{last["loss"]:.5g}</td><td>{last["relative_l2"]:.5g}</td></tr>'
    table+='</table>'
    (out/'dashboard.html').write_text(f'<html><head><meta http-equiv="refresh" content="10"></head><body><h2>Optuna candidate trajectory</h2><p>Time since first start (including pauses): {hours:02}:{minutes:02}:{seconds:02} | Status: {d["status"]}</p><img width="100%" src="curve.png?t={time.time()}"><p>Plots show best 8 recorded losses plus active runs when more than 12 runs exist; budgets may differ. All runs below.</p>{table}</body></html>')
    fig,axes=plt.subplots(1,3,figsize=(16,4))
    names=list(d['configs'])
    visible=d['runs']
    if len(visible)>12:
        visible=sorted([r for r in visible if r['history']],key=lambda r:r['history'][-1]['loss'])[:8]
        visible += [r for r in d['runs'] if r['status']=='running' and r not in visible]
    for r in visible:
        for ax,key,xkey in zip(axes,['loss','relative_l2','loss'],['step','step','seconds']):
            ax.semilogy([x[xkey] for x in r['history']], [x[key] for x in r['history']],color=f'C{names.index(r["name"])}',alpha=.7,label=f'{r["name"]}, seed {r["seed"]}')
            ax.set(xlabel='Outer steps' if xkey=='step' else 'Optimization seconds',ylabel=key);ax.grid(alpha=.2)
    axes[0].legend(fontsize=6,ncol=2)
    fig.suptitle(f'Optuna candidate trajectory: {d["status"]}');fig.tight_layout()
    fig.savefig(out/'curve.tmp.png',dpi=140);plt.close(fig)
    (out/'curve.tmp.png').replace(out/'curve.png')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path)
    p.add_argument('--config-file',type=Path,help='Explicit named LazyCubicConfig dictionaries')
    p.add_argument('--out',type=Path,default=Path('runs/hessian_period_tuning'))
    p.add_argument('--seconds',type=float,default=86400,help='Safety time limit per trial; step budget is primary')
    p.add_argument('--max-steps',type=int,default=1500)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--extend',action='store_true',help='Allow larger step budget when resuming a completed rung')
    p.add_argument('--watch',action='store_true')
    a=p.parse_args()
    if a.watch:
        while True: render(a.out);time.sleep(10)
    if not a.report or a.max_steps<=0 or a.seconds<=0 or len(set(a.seeds))!=len(a.seeds):p.error('Need report, positive budget, unique seeds')
    source=json.loads(a.report.read_text())
    if source.get('status')!='completed' or not source.get('best_adaptive'):p.error('Need completed adaptive tuning')
    if not a.smoke and (source['protocol']['smoke'] or source['protocol']['dtype']!='float32' or source['protocol']['problem_M']!=6):p.error('Expected full M6 float32 tuning')
    if a.device=='cuda' and (str(torch.__version__)!='2.8.0+cu128' or torch.version.cuda!='12.8'):p.error('Expected torch 2.8.0+cu128')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    c=source['best_adaptive'];old_m=source['protocol']['hessian_period'];s=source['protocol']['solver']
    configs={}
    for name,m,initial in [('baseline',old_m,s['initial'])]+[(f'm{m}_k10',m,10) for m in [1,2,5,10]]:
        configs[name]=asdict(LazyCubicConfig(hessian_period=m,L0=c['L0']*old_m/m,L1=c['L1']*old_m/m,alpha=c['alpha'],cubic_iters=initial,cubic_iters_max=60,subproblem_rtol=s['rtol']))
    if a.config_file:
        configs=json.loads(a.config_file.read_text())
        if not configs:p.error('Empty configurations')
        for cfg in configs.values():LazyCubicConfig(**cfg)
    spec=dict(max_steps=a.max_steps,configs=configs,seeds=a.seeds,budget_seconds=a.seconds,smoke=a.smoke,device=a.device,torch=str(torch.__version__),source_sha256={n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() for n in ['optuna_trial_runner.py','diffusion_objective.py','lazy_newton.py','compare_time.py']})
    a.out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(a.out/'.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:p.error('Output is already in use')
    path=a.out/'period_report.json'
    if a.resume:
        d=json.loads(path.read_text())
        old=dict(d['protocol'])
        if a.extend:
            if old['max_steps']>a.max_steps:p.error('Cannot decrease step budget')
            old['max_steps']=a.max_steps
        if old!=spec:p.error('Resume protocol/source mismatch')
        d['protocol']=spec
    else:
        if path.exists():p.error('Report exists; use --resume or a new --out')
        d=dict(protocol=spec,configs=configs,candidate=c,status='running',runs=[],timing='Synchronized optimization only; metrics/checkpoints excluded; crossing step discarded')
        save(a.out/'tuning_source.json',source)
    d.setdefault('started_unix',time.time())
    d.pop('stopped_unix',None)
    d['status']='running';save(path,d)
    (a.out/'dashboard.html').write_text('<html><head><meta http-equiv="refresh" content="10"></head><body><h2>Optuna candidate trajectory</h2><img id="plot" width="100%"><script>document.getElementById("plot").src="curve.png?t="+Date.now()</script></body></html>')
    proc=subprocess.Popen([sys.executable,__file__,'--watch','--out',str(a.out)])
    def sync():
        if a.device=='cuda':torch.cuda.synchronize()
    try:
        for index,seed in enumerate(a.seeds):
            setup=make_setup(seed,a.smoke)
            names=list(configs);names=names[index%len(names):]+names[:index%len(names)]
            for name in names:
                checkpoint=a.out/f'{name}_seed{seed}.pt'
                if checkpoint.exists():
                    saved=torch.load(checkpoint,map_location=a.device,weights_only=False)
                    r,state,elapsed=saved['run'],saved['state'],saved['elapsed']
                else:
                    r=dict(name=name,seed=seed,status='running',history=[],weights_sha256=setup['weights_sha256'],data_sha256=setup['data_sha256'],solver_budgets={},hvp_calls=0)
                    state=None;elapsed=0.
                d['runs']=[x for x in d['runs'] if (x['name'],x['seed'])!=(name,seed)]+[r]
                cfg=LazyCubicConfig(**configs[name])
                if r['status']=='failed' or (r['status']=='completed' and (state['step']>=a.max_steps or float(state['grad'].norm())<=cfg.grad_tol)):continue
                r['status']='running'
                obj=DiffusionObjective(setup,a.device);cfg=LazyCubicConfig(**configs[name])
                def persist():
                    tmp=checkpoint.with_suffix('.tmp');torch.save(dict(run=r,state=state,elapsed=elapsed),tmp);tmp.replace(checkpoint);save(path,d)
                def record(seconds):
                    w=state['w']
                    r['history'].append(dict(step=state['step'],seconds=seconds,loss=state['loss'],relative_l2=obj.relative_l2(w)))
                    print(name,seed,r['history'][-1],flush=True)
                try:
                    sync();start=time.perf_counter()
                    if state is None:state=initial_state(obj,cfg)
                    else:obj.hvp(torch.zeros_like(state['w']),state['anchor']) # charge graph reconstruction on resume
                    sync();elapsed+=time.perf_counter()-start
                    if not r['history']:record(0.)
                    last_log=elapsed;accepted=r['history'][-1]['seconds']
                    while elapsed<a.seconds and state['step']<a.max_steps:
                        sync();start=time.perf_counter()
                        result=lazy_cubic_step(obj,cfg,'gradient',state)
                        sync();elapsed+=time.perf_counter()-start
                        if result is None or elapsed>a.seconds:break
                        state,diag=result;accepted=elapsed
                        key=str(diag['krylov_budget']);r['solver_budgets'][key]=r['solver_budgets'].get(key,0)+1
                        r['hvp_calls']+=diag['hvp_calls']
                        if elapsed-last_log>=10:record(accepted);persist();last_log=elapsed
                    if r['history'][-1]['step']!=state['step']:record(accepted)
                    r.update(status='completed' if state['step']>=a.max_steps or float(state['grad'].norm())<=cfg.grad_tol else 'time_limit',endpoint_seconds=accepted,consumed_seconds=elapsed,stop_reason='step_budget' if state['step']>=a.max_steps else ('gradient_tolerance' if float(state['grad'].norm())<=cfg.grad_tol else 'time_limit'))
                except (SubproblemFailed,FloatingPointError,ValueError,torch.linalg.LinAlgError) as exc:
                    r.update(status='failed',error=str(exc))
                persist();obj.clear_hessian()
        ranking=[]
        for name in configs:
            runs=[r for r in d['runs'] if r['name']==name]
            eligible=len(runs)==len(a.seeds) and all(r['status']=='completed' for r in runs)
            ranking.append(dict(name=name,eligible=eligible,median_loss=statistics.median(r['history'][-1]['loss'] for r in runs) if eligible else None,median_l2=statistics.median(r['history'][-1]['relative_l2'] for r in runs) if eligible else None))
        ranking.sort(key=lambda x:x['median_loss'] if x['eligible'] else float('inf'))
        d.update(status='completed',ranking=ranking,winner=next((r['name'] for r in ranking if r['eligible']),None))
    except KeyboardInterrupt:d['status']='paused'
    except Exception as exc:d.update(status='error',error=str(exc));raise
    finally:
        d['stopped_unix']=time.time()
        save(path,d);proc.terminate();proc.wait();render(a.out)

if __name__=='__main__':main()
