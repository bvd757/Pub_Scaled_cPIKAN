"""Paired, fixed optimization-time comparison; run after tuning completes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import statistics
import hashlib
import torch
from diffusion_objective import make_setup, DiffusionObjective
from lazy_newton import LazyCubicConfig, initial_state, lazy_cubic_step


def save(path, value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def render(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d=json.loads((out/'comparison_report.json').read_text())
    fig, axes=plt.subplots(1,2,figsize=(12,4))
    for run in d['runs']:
        h=run['history']; color='tab:blue' if run['method']=='adam' else 'tab:orange'
        for ax,key in zip(axes,['loss','relative_l2']):
            ax.semilogy([r['seconds'] for r in h],[r[key] for r in h],color=color,alpha=.75,label=f"{run['method']} seed {run['seed']}")
            ax.set(xlabel='Optimization seconds (evaluation excluded)',ylabel=key)
            ax.grid(alpha=.2)
    axes[0].legend(fontsize=8); fig.tight_layout()
    fig.savefig(out/'curve.tmp.png',dpi=130); plt.close(fig)
    os.replace(out/'curve.tmp.png',out/'curve.png')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path)
    p.add_argument('--out',type=Path,default=Path('runs/time_comparison'))
    p.add_argument('--seconds',type=float,default=900)
    p.add_argument('--seeds',type=int,nargs='+',default=[3,4,5])
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--watch',action='store_true')
    a=p.parse_args()
    if a.watch:
        while True:
            render(a.out); time.sleep(10)
    if not a.report or a.seconds<=0 or len(set(a.seeds))!=len(a.seeds): p.error('Provide report, positive seconds, unique seeds')
    source=json.loads(a.report.read_text())
    if source.get('status')!='completed': p.error('Tuning must be completed before selecting its winner')
    candidate=source.get('best_adaptive')
    if not candidate: p.error('No successful adaptive winner')
    if not a.smoke and (source['protocol']['problem_M']!=6 or source['protocol']['dtype']!='float32' or source['protocol']['smoke']): p.error('Expected full M=6 float32 tuning')
    if a.device=='cuda' and (str(torch.__version__)!='2.8.0+cu128' or torch.version.cuda!='12.8'): p.error('Requires torch 2.8.0+cu128')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    a.out.mkdir(parents=True,exist_ok=True)
    path=a.out/'comparison_report.json'
    # Exclusive creation prevents overwriting an earlier or concurrently running comparison.
    with path.open('x') as f: f.write('{}')
    spec=source['protocol']; solver=spec['solver']
    cfg=LazyCubicConfig(L0=candidate['L0'],L1=candidate['L1'],alpha=candidate['alpha'],hessian_period=spec['hessian_period'],cubic_iters=solver['initial'],cubic_iters_max=solver['maximum'],subproblem_rtol=solver['rtol'])
    d=dict(status='running',candidate=candidate,budget_seconds=a.seconds,seeds=a.seeds,smoke=a.smoke,torch=str(torch.__version__),cuda=torch.version.cuda,device=a.device,tf32=False,amp=False,selection='best_adaptive by tuning median loss',timing='Synchronized optimization including initialization; excludes metrics, disk and plotting. Crossing step discarded.',runs=[])
    d['source_sha256']={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in ['compare_time.py','diffusion_objective.py','lazy_newton.py']}
    d['gpu']=torch.cuda.get_device_name() if a.device=='cuda' else None
    save(a.out/'tuning_source.json',source)
    save(path,d)
    (a.out/'dashboard.html').write_text('<html><head><meta http-equiv="refresh" content="10"></head><body><h2>Adam (blue) / adaptive Newton (orange)</h2><p>Paired seeds; fixed optimization-time budget. See comparison_report.json for status.</p><img width="100%" id="curve"><script>document.getElementById("curve").src="curve.png?t="+Date.now()</script></body></html>')
    proc=subprocess.Popen([sys.executable,__file__,'--watch','--out',str(a.out)])
    def sync():
        if a.device=='cuda': torch.cuda.synchronize()
    try:
        for index,seed in enumerate(a.seeds):
            setup=make_setup(seed,a.smoke)
            for method in (['adam','newton'] if index%2==0 else ['newton','adam']):
                obj=DiffusionObjective(setup,a.device)
                run=dict(seed=seed,method=method,status='running',weights_sha256=setup['weights_sha256'],data_sha256=setup['data_sha256'],history=[])
                d['runs'].append(run)
                w=obj.flat_params().requires_grad_(method=='adam'); step=0
                def record(seconds):
                    row=dict(step=step,seconds=seconds,loss=float(obj.value(w)),relative_l2=obj.relative_l2(w))
                    run['history'].append(row);save(path,d)
                    print(seed,method,row,flush=True)
                record(0.)
                sync(); start=time.perf_counter()
                if method=='adam': opt=torch.optim.Adam([w],lr=1e-3)
                else: state=initial_state(obj,cfg)
                sync(); elapsed=time.perf_counter()-start; accepted=0.; last_log=0.
                while elapsed<a.seconds:
                    sync(); start=time.perf_counter(); previous=w.detach().clone()
                    if method=='adam':
                        opt.zero_grad(set_to_none=True); obj.loss(w).backward(); opt.step()
                    else:
                        result=lazy_cubic_step(obj,cfg,'gradient',state)
                        if result is None: break
                        state,_=result; w=state['w']
                    sync(); elapsed+=time.perf_counter()-start
                    if elapsed>a.seconds:
                        w=previous;break
                    if not bool(torch.isfinite(w).all()): raise FloatingPointError('Nonfinite parameters')
                    step+=1; accepted=elapsed
                    if accepted-last_log>=10:
                        record(accepted);last_log=accepted
                if run['history'][-1]['step']!=step: record(accepted)
                run.update(status='completed',measured_seconds=elapsed,endpoint_seconds=accepted,steps=step)
                torch.save({'w':w.detach().cpu(),'seed':seed,'method':method,'candidate':candidate,'setup':setup},a.out/f'{method}_seed{seed}.pt')
                obj.clear_hessian();save(path,d)
        d['summary']={method:{key:statistics.median(r['history'][-1][key] for r in d['runs'] if r['method']==method) for key in ['loss','relative_l2']} for method in ['adam','newton']}
        d['status']='completed'
    except KeyboardInterrupt:
        d['status']='interrupted';raise
    except Exception as exc:
        d['status']='error';d['error']=repr(exc);raise
    finally:
        save(path,d);proc.terminate();proc.wait();render(a.out)


if __name__=='__main__':main()
