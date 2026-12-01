"""Fixed trial_011 recovery versus Adam, paired held-out seeds and optimization-time budgets."""
import argparse
import copy
from dataclasses import asdict
import hashlib
import html
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import torch
from compare_time import save
from diffusion_objective import make_setup, DiffusionObjective
from lazy_newton_fp32_floor import LazyCubicConfig,initial_state,SubproblemFailed
from trial011_recovery_solver import adaptive_step
ROOT=Path(__file__).parent
class Deadline(Exception):pass

def clean(x):
    import math
    if isinstance(x,float):return x if math.isfinite(x) else None
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    return x

def plot(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d=json.loads((out/'paired_report.json').read_text());phase=d.get('phase','starting')
    fig,axs=plt.subplots(2,2,figsize=(13,7))
    for r in d['runs'].values():
        if not r['history']:continue
        h=r['history'];ds=r['diagnostics'];label=f"{r['mode']} / seed {r['seed']}"
        for ax,key in zip(axs[0],['loss','relative_l2']):
            ax.semilogy([p['seconds'] for p in h],[p[key] for p in h],label=label,color='#1976d2' if r['mode']=='adam' else '#ef6c00',alpha=.7)
            if r['status']=='failed' and h:ax.plot(h[-1]['seconds'],h[-1][key],'rx')
            ax.set(xlabel='Optimization seconds in this run',ylabel=key)
        color='#1976d2' if r['mode']=='adam' else '#ef6c00'
        offset=-.12 if r['mode']=='adam' else .12
        axs[1,0].scatter([r['seed']+offset],[h[-1]['relative_l2']],color=color,marker='x' if r['status']=='failed' else 'o')
        for threshold,marker in [(.01,'o'),(.005,'^')]:
            reached=next((p['seconds'] for p in h if p['relative_l2']<=threshold),None)
            if reached is not None:axs[1,1].scatter([r['seed']+offset],[reached/60],color=color,marker=marker)
    axs[1,0].set(xlabel='Seed',ylabel='Latest relative L2 (x = failed)',yscale='log')
    axs[1,1].set(xlabel='Seed',ylabel='Minutes to L2 threshold: circle 1%, triangle 0.5%')
    for ax in axs.flat:ax.grid(alpha=.2)
    if axs[0,0].lines:axs[0,0].legend(fontsize=7,ncol=2)
    fig.tight_layout();fig.savefig(out/'curve.tmp.png',dpi=120);plt.close(fig);(out/'curve.tmp.png').replace(out/'curve.png')
    elapsed=int(d.get('elapsed_wall_seconds',0))
    if d['status']=='running':elapsed+=max(0,int(time.time()-d['updated_unix']))
    status=d['status']
    banner,color=('RUNNING','#c76a00') if status=='running' else (('COMPLETED','#167d32') if status=='completed' else (('COMPLETED · WITH FAILURES','#a93c16') if status=='completed_with_failures' else ('STOPPED · '+status.upper(),'#b51c2b')))
    finished=sum(r['status'] in ['completed','converged','failed'] for r in d['runs'].values())
    progress=f"{finished} / {len(d.get('plans',[]))} runs finished"
    rows=''.join(f"<tr><td>{html.escape(k)}</td><td>{r['status']}</td><td>{r['history'][-1]['step'] if r['history'] else '-'}</td><td>{r['absolute_acceptances']}</td><td>{html.escape(r.get('error',''))}</td></tr>" for k,r in d['runs'].items())
    text=f'''<html><head><meta charset="utf-8"><meta http-equiv="refresh" content="10"><style>body{{font-family:Arial;margin:0;background:#f4f4f4}}.banner{{background:{color};color:white;padding:28px;text-align:center;font-size:clamp(44px,6vw,100px);font-weight:900}}.timer{{font-size:38px;text-align:center;padding:12px}}main{{padding:16px}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbb;padding:8px}}</style></head><body><div class="banner">{banner}</div><div class="timer">{elapsed//3600:02}:{elapsed//60%60:02}:{elapsed%60:02} · {phase} · {progress}</div><main><p>Adam lr=0.001 vs frozen trial_011 recovery. Paired seeds 101–105, 30 min each. Blue = Adam, orange = Newton. Calibration is empirical, not a certified error bound.</p><img width="100%" src="curve.png?t={time.time()}"><table><tr><th>Run</th><th>Status</th><th>Step</th><th>Absolute acceptances</th><th>Error</th></tr>{rows}</table></main></body></html>'''
    (out/'dashboard.tmp').write_text(text);(out/'dashboard.tmp').replace(out/'dashboard.html')

def summarize(d,seeds):
    d['summary']={};d['pairs']=[]
    for mode in ['adam','newton']:
        rs=[r for r in d['runs'].values() if r['mode']==mode]
        ok=len(rs)==len(seeds) and all(r['status'] in ['completed','converged'] for r in rs)
        for r in rs:
            r['time_to_l2']={str(t):next((h['seconds'] for h in r['history'] if h['relative_l2']<=t),None) for t in [.01,.005]}
        d['summary'][mode]={'eligible':ok,'failures':sum(r['status']=='failed' for r in rs),'completed':sum(r['status'] in ['completed','converged'] for r in rs),'median_l2':statistics.median(r['history'][-1]['relative_l2'] for r in rs) if ok else None,'worst_l2':max(r['history'][-1]['relative_l2'] for r in rs) if ok else None,'thresholds':{str(t):{'reached':sum(r['time_to_l2'][str(t)] is not None for r in rs),'total_planned':len(seeds)} for t in [.01,.005]}}
    for seed in seeds:
        a=d['runs'].get(f'comparison_adam_seed{seed}');n=d['runs'].get(f'comparison_newton_seed{seed}')
        if a is None or n is None:continue
        assert a['weights_sha256']==n['weights_sha256'] and a['data_sha256']==n['data_sha256'], 'Unpaired initialization/data'
        ok=all(r['status'] in ['completed','converged'] for r in [a,n])
        d['pairs'].append({'seed':seed,'eligible':ok,'newton_over_adam_l2':n['history'][-1]['relative_l2']/a['history'][-1]['relative_l2'] if ok and a['history'][-1]['relative_l2']>0 else None,'newton_wins':n['history'][-1]['relative_l2']<a['history'][-1]['relative_l2'] if ok else None})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('runs/trial011_paired'))
    p.add_argument('--seconds',type=float,default=1800)
    p.add_argument('--wall-seconds',type=float,default=21600)
    p.add_argument('--resume',action='store_true');p.add_argument('--watch',action='store_true');p.add_argument('--cpu-check',action='store_true')
    a=p.parse_args()
    if a.watch:
        while True:plot(a.out);time.sleep(10)
    if min(a.seconds,a.wall_seconds)<=0:p.error('Positive time budgets required')
    device='cpu' if a.cpu_check else 'cuda'
    if not a.cpu_check and (not torch.cuda.is_available() or str(torch.__version__)!='2.8.0+cu128'):p.error('Requires original torch 2.8.0+cu128 environment')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    seeds=[101] if a.cpu_check else [101,102,103,104,105]
    protocol={'seconds':a.seconds,'wall_seconds':a.wall_seconds,'device':device,'torch':str(torch.__version__),'seeds':seeds,'adam_lr':.001,'source_hashes':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['trial011_paired_campaign.py','trial011_recovery_solver.py','trial011_adaptive_solver.py','incremental_krylov.py','lazy_newton_fp32_floor.py','diffusion_objective.py','run_diffusion_adam.py','VS_ChebKAN.py']}}
    a.out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(a.out/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=a.out/'paired_report.json'
    if a.resume:
        d=json.loads(path.read_text())
        if d['protocol']!=protocol:p.error('Resume protocol/source mismatch')
    else:
        if path.exists():p.error('Output exists; use --resume or new --out')
        d={'protocol':protocol,'started_unix':time.time(),'elapsed_wall_seconds':0,'runs':{},'runtime':{'gpu':torch.cuda.get_device_name() if device=='cuda' else None,'cuda':torch.version.cuda,'tf32':False,'amp':False}}
    start=time.monotonic();prior=d['elapsed_wall_seconds'];deadline=start+a.wall_seconds
    d.update(status='running',phase='preflight')
    def persist():
        summarize(d,seeds)
        d.update(elapsed_wall_seconds=prior+time.monotonic()-start,updated_unix=time.time());save(path,clean(d))
    def guard():
        if time.monotonic()>=deadline:raise Deadline()
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    persist();proc=subprocess.Popen([sys.executable,__file__,'--watch','--out',str(a.out)])
    cfg=LazyCubicConfig(L0=.42004168200420927,L1=243.08178149075988,alpha=1.0497147981924668,subproblem_rtol=.1,cubic_iters=20,cubic_iters_max=528)
    try:
        plans=[]
        for i,seed in enumerate(seeds):
            modes=['adam','newton'] if i%2==0 else ['newton','adam']
            plans += [('comparison',mode,seed,a.seconds) for mode in modes]
        d['plans']=[dict(phase=ph,mode=mo,seed=s,budget=bu) for ph,mo,s,bu in plans];persist()
        for phase,mode,seed,budget in plans:
            key=f'{phase}_{mode}_seed{seed}';ck=a.out/f'{key}.pt';d['phase']=phase
            if key in d['runs'] and d['runs'][key]['status'] in ['completed','converged','failed']:continue
            guard();setup=make_setup(seed,False);obj=DiffusionObjective(setup,device,torch.float32);original=obj.hvp
            calls=[0]
            def hvp(v,anchor):guard();calls[0]+=1;return original(v,anchor)
            obj.hvp=hvp
            run={'phase':phase,'mode':mode,'seed':seed,'status':'running','history':[],'diagnostics':[],'absolute_acceptances':0,'calibrations':0,'hvp_calls_all':0,'weights_sha256':setup['weights_sha256'],'data_sha256':setup['data_sha256'],'budget_seconds':budget}
            state=None;elapsed=0.;accepted=0.;run_cfg=cfg;old=None;opt=None;w=None;backup=None
            if ck.exists():
                old=torch.load(ck,map_location=device,weights_only=True);state=old['state'];run=old['run'];elapsed=old['elapsed'];accepted=old['accepted'];run['status']='running'
            run['config']=asdict(run_cfg) if mode=='newton' else {'lr':.001,'betas':[.9,.999],'eps':1e-8,'weight_decay':0};d['runs'][key]=run;last_log=elapsed;base_calls=run['hvp_calls_all']
            def record():
                row={'step':state['step'],'seconds':accepted,'loss':float(obj.value(state['w'])),'relative_l2':obj.relative_l2(state['w']),'absolute_acceptances':run['absolute_acceptances']}
                if not all(torch.isfinite(torch.tensor(row[k])) for k in ['loss','relative_l2']):raise FloatingPointError('Nonfinite metrics')
                run['history'].append(row);print(key,row,flush=True)
            def checkpoint():
                run['hvp_calls_all']=base_calls+calls[0]
                tmp=ck.with_suffix('.tmp');torch.save({'state':state,'run':run,'elapsed':elapsed,'accepted':accepted,'optimizer':opt.state_dict() if opt else None},tmp);tmp.replace(ck);persist()
            try:
                sync();t=time.perf_counter()
                if state is None:
                    if mode=='newton':
                        state=initial_state(obj,run_cfg);state['calibration_seed']=seed
                    else:state={'step':0,'w':obj.flat_params()}
                if mode=='adam':
                    w=state['w'].detach().clone().requires_grad_(True)
                    opt=torch.optim.Adam([w],lr=.001)
                    if old is not None:opt.load_state_dict(old['optimizer'])
                elif old is not None:obj.hvp(torch.zeros_like(state['w']),state['anchor'])
                sync();elapsed+=time.perf_counter()-t
                if not run['history']:record()
                while elapsed<budget:
                    guard();sync();t=time.perf_counter()
                    try:
                        if mode=='newton':result=adaptive_step(obj,run_cfg,state,'incremental')
                        else:
                            # Preserve exact optimizer state if this step crosses the time budget.
                            backup=copy.deepcopy(opt.state_dict())
                            opt.zero_grad(set_to_none=True);loss=obj.loss(w);loss.backward();opt.step()
                            if not bool(torch.isfinite(w).all()) or not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite Adam step')
                            result=({'step':state['step']+1,'w':w.detach().clone()}, {'hvp_calls':0,'accepted_via_absolute':False})
                    finally:sync();elapsed+=time.perf_counter()-t
                    if result is None:run['status']='converged';break
                    candidate,diag=result
                    if elapsed>budget:
                        if opt is not None:
                            with torch.no_grad():w.copy_(state['w'])
                            opt.load_state_dict(backup);backup=None
                        break
                    state=candidate;backup=None;accepted=elapsed;diag['seconds']=accepted;
                    if mode=='newton':run['diagnostics'].append(diag)
                    run['absolute_acceptances']+=int(diag['accepted_via_absolute']);run['calibrations']+=int(diag.get('calibration') is not None)
                    if elapsed-last_log>=10:record();checkpoint();last_log=elapsed
                if run['status']=='running':run['status']='completed'
            except (SubproblemFailed,FloatingPointError,ValueError,torch.linalg.LinAlgError) as exc:
                run.update(status='failed',error=str(exc),failure_diagnostics=clean(getattr(exc,'diagnostics',None)))
            except (Deadline,KeyboardInterrupt):run['status']='paused';raise
            finally:
                if opt is not None and backup is not None:
                    with torch.no_grad():w.copy_(state['w'])
                    opt.load_state_dict(backup)
                run['hvp_calls_all']=base_calls+calls[0];run['consumed_seconds']=elapsed
                if state is not None and (not run['history'] or run['history'][-1]['step']!=state['step']):record()
                checkpoint();obj.clear_hessian()
        summarize(d,seeds)
        d['status']='completed' if all(r['status'] in ['completed','converged'] for r in d['runs'].values()) else 'completed_with_failures'
    except Deadline:d['status']='time_limit'
    except KeyboardInterrupt:d['status']='paused'
    except Exception as exc:d.update(status='error',error=str(exc));raise
    finally:summarize(d,seeds);persist();proc.terminate();proc.wait();plot(a.out)

if __name__=='__main__':main()
