"""Short FP32 numerical-consistency calibration and checkpoint continuation."""
import argparse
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
from lazy_newton_fp32_floor import LazyCubicConfig, lazy_cubic_step, solve_cubic_model_krylov, SubproblemFailed

ROOT = Path(__file__).parent
class Deadline(Exception): pass

def clean(x):
    import math
    if isinstance(x, float): return x if math.isfinite(x) else None
    if isinstance(x, dict): return {k: clean(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [clean(v) for v in x]
    return x

def plot(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d=json.loads((out/'fp32_floor_report.json').read_text())
    fig,axs=plt.subplots(2,2,figsize=(12,7))
    for r in d['runs'].values():
        h=r['history']; label=f"{r['name']} / seed {r['seed']}"
        for ax,key in zip(axs[0],['loss','relative_l2']):
            ax.semilogy([p['seconds'] for p in h],[p[key] for p in h],label=label)
            if r['status']=='failed' and h:ax.plot(h[-1]['seconds'],h[-1][key],'rx')
            ax.set(xlabel='Additional optimization seconds',ylabel=key)
        ds=r['diagnostics']
        axs[1,0].plot([p['seconds'] for p in ds],[p['subproblem_residual']/max(p['relative_bound_absolute'],1e-30) for p in ds],label=label)
        axs[1,1].plot([p['seconds'] for p in h],[p['absolute_acceptances'] for p in h],label=label)
    axs[1,0].set(xlabel='Additional optimization seconds',ylabel='Residual / original tolerance',yscale='log');axs[1,0].axhline(1,color='black',linestyle='--')
    axs[1,1].set(xlabel='Additional optimization seconds',ylabel='Steps accepted via absolute tolerance')
    for ax in axs.flat:ax.grid(alpha=.2)
    if d['runs']:axs[0,0].legend(fontsize=7,ncol=2)
    fig.tight_layout();fig.savefig(out/'curve.tmp.png',dpi=120);plt.close(fig);(out/'curve.tmp.png').replace(out/'curve.png')
    elapsed=int(d.get('elapsed_wall_seconds',0))
    if d['status']=='running':elapsed+=max(0,int(time.time()-d['updated_unix']))
    rows=''.join(f"<tr><td>{html.escape(k)}</td><td>{r['status']}</td><td>{r['epsilon_abs']:.3g}</td><td>{r['absolute_acceptances']}</td><td>{html.escape(r.get('error',''))}</td></tr>" for k,r in d['runs'].items())
    text=f'''<html><head><meta charset="utf-8"><meta http-equiv="refresh" content="10"></head><body><h2>trial_011: FP32 absolute tolerance</h2><p>{d['status']} | phase {d['phase']} | elapsed {elapsed//3600:02}:{elapsed//60%60:02}:{elapsed%60:02}</p><p>Continuation of saved failed states. Numerical consistency estimate, not a certified error bound.</p><img width="100%" src="curve.png?t={time.time()}"><table border="1"><tr><th>Run</th><th>Status</th><th>Absolute tolerance</th><th>Absolute acceptances</th><th>Error</th></tr>{rows}</table></body></html>'''
    (out/'dashboard.tmp').write_text(text);(out/'dashboard.tmp').replace(out/'dashboard.html')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('runs/trial011_campaign'))
    p.add_argument('--out',type=Path,default=Path('runs/trial011_fp32_floor'))
    p.add_argument('--seconds',type=float,default=150)
    p.add_argument('--wall-seconds',type=float,default=1680)
    p.add_argument('--resume',action='store_true');p.add_argument('--watch',action='store_true')
    p.add_argument('--cpu-check',action='store_true',help='Full-data diagnostic smoke on CPU, seed 0 only; not a GPU benchmark')
    a=p.parse_args()
    if a.watch:
        while True:
            plot(a.out);time.sleep(10)
    if a.seconds<=0 or a.wall_seconds<=0:p.error('Positive budgets required')
    device='cpu' if a.cpu_check else 'cuda'
    if not a.cpu_check and (not torch.cuda.is_available() or str(torch.__version__)!='2.8.0+cu128'):p.error('Requires original torch 2.8.0+cu128 WSL environment')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    seeds=[0] if a.cpu_check else [0,1,2]
    inputs={s:a.source/f'screen_kappa_0.1_seed{s}.pt' for s in seeds}
    for file in inputs.values():
        if not file.exists():p.error(f'Missing source checkpoint: {file}')
    protocol={'seconds':a.seconds,'wall_seconds':a.wall_seconds,'device':device,'torch':str(torch.__version__),'seeds':seeds,'multipliers':[0,2,5],'probe_count':8,'estimator':'max(split-HVP q90, H(s)-sum y_i H(q_i) norm + Lanczos reconstruction defect norm); frozen per source seed', 'input_hashes':{str(s):hashlib.sha256(f.read_bytes()).hexdigest() for s,f in inputs.items()},'source_hashes':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['trial011_fp32_floor.py','lazy_newton_fp32_floor.py','diffusion_objective.py']}}
    a.out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(a.out/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=a.out/'fp32_floor_report.json'
    if a.resume:
        d=json.loads(path.read_text())
        if d['protocol']!=protocol:p.error('Resume protocol/source mismatch')
    else:
        if path.exists():p.error('Output exists; use --resume or new --out')
        d={'protocol':protocol,'started_unix':time.time(),'runs':{},'calibration':{},'elapsed_wall_seconds':0}
    start=time.monotonic();prior_wall=d['elapsed_wall_seconds'];deadline=start+a.wall_seconds
    d.update(status='running',phase='calibration')
    def persist():
        d['elapsed_wall_seconds']=prior_wall+time.monotonic()-start;d['updated_unix']=time.time();save(path,clean(d))
    def guard():
        if time.monotonic()>=deadline:raise Deadline()
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    def objective(setup):
        obj=DiffusionObjective(setup,device,torch.float32);original=obj.hvp
        def hvp(v,anchor):guard();return original(v,anchor)
        obj.hvp=hvp;return obj
    persist();proc=subprocess.Popen([sys.executable,__file__,'--watch','--out',str(a.out)])
    sources={};setups={}
    try:
        for seed,file in inputs.items():
            x=torch.load(file,map_location=device,weights_only=True);s=make_setup(seed,False)
            if x['run']['seed']!=seed or s['data_sha256']!=x['run']['data_sha256']:raise ValueError('Source seed/data mismatch')
            cfg=x['run']['config']
            expected={'L0':.42004168200420927,'L1':243.08178149075988,'alpha':1.0497147981924668,'hessian_period':5,'subproblem_rtol':.1,'cubic_iters':20,'cubic_iters_max':528}
            if any(cfg[k]!=v for k,v in expected.items()):raise ValueError('Not the expected trial_011 kappa=0.1 checkpoint')
            if any(x['state'][k].dtype!=torch.float32 for k in ['w','anchor','grad']):raise ValueError('Expected FP32 source tensors')
            sources[seed]=x;setups[seed]=s
        for seed in seeds:
            if str(seed) in d['calibration']:continue
            guard();obj=objective(setups[seed]);state=sources[seed]['state'];cfg=LazyCubicConfig(**sources[seed]['run']['config'])
            g=state['grad'];anchor=state['anchor'] if state['step']%cfg.hessian_period else state['w']
            sync();t=time.perf_counter();reg=6*cfg.hessian_period*cfg.local_L(float(g.norm()))
            trace={}
            s,_,_=solve_cubic_model_krylov(lambda v:obj.hvp(v,anchor),g,reg,60,trace=trace)
            bs=obj.hvp(s,anchor);r=g+bs+reg/2*s.norm()*s
            rng=torch.Generator(device='cpu').manual_seed(4100+seed);values=[]
            for i in range(8):
                z=torch.randn(s.shape,generator=rng,dtype=torch.float32).to(device);z*=s.norm()/z.norm()
                discrepancy=bs-(obj.hvp(.5*s+z,anchor)+obj.hvp(.5*s-z,anchor))
                values.append(float(discrepancy.norm()))
            q90=float(torch.quantile(torch.tensor(values,dtype=torch.float32),.9))
            linearity=float((bs-trace['sampled_Hs']).norm())
            reconstruction=float((trace['sampled_Hs']-trace['reconstructed_Hs']).norm())
            estimate=max(q90,linearity+reconstruction);sync()
            if not (q90>0 and torch.isfinite(torch.tensor(q90))):raise ValueError('Unusable numerical consistency estimate')
            d['calibration'][str(seed)]={'samples':values,'q90':q90,'estimated_floor':estimate,'linearity_defect':linearity,'lanczos_reconstruction_defect':reconstruction,'actual_dimension':trace['actual_dimension'],'seconds':time.perf_counter()-t,'reference_step_norm':float(s.norm()),'direct_residual':float(r.norm()),'relative_bound_absolute':cfg.subproblem_rtol*min(1.,float(s.norm()))*float(g.norm()),'source_step':state['step'],'source_loss':state['loss'],'gradient_cpu_or_gpu_recompute_difference':float((obj.grad(state['w'])-g).norm())}
            print('calibration',seed,d['calibration'][str(seed)],flush=True);obj.clear_hessian();persist()
        d['phase']='continuation';persist()
        for seed in seeds:
            # Rotate order across seeds to reduce systematic order effects.
            factors=[0,2,5];factors=factors[seed:]+factors[:seed]
            for factor in factors:
                key=f'factor{factor}_seed{seed}';ck=a.out/f'{key}.pt'
                if key in d['runs'] and d['runs'][key]['status'] in ['completed','failed','converged']:continue
                guard();epsilon=factor*d['calibration'][str(seed)]['estimated_floor']
                cfg=LazyCubicConfig(**sources[seed]['run']['config'],absolute_tolerance=epsilon)
                state=sources[seed]['state'];elapsed=0.;accepted=0.
                run={'name':f'factor{factor}','seed':seed,'status':'running','epsilon_abs':epsilon,'config':asdict(cfg),'history':[],'diagnostics':[],'absolute_acceptances':0,'hvp_calls':0,'source_step':state['step']}
                if ck.exists():
                    restored=torch.load(ck,map_location=device,weights_only=True);state=restored['state'];elapsed=restored['elapsed'];accepted=restored['accepted'];run=restored['run'];run['status']='running'
                d['runs'][key]=run;obj=objective(setups[seed]);last_log=elapsed
                def record():
                    row={'step':state['step'],'seconds':accepted,'loss':float(obj.value(state['w'])),'relative_l2':obj.relative_l2(state['w']),'absolute_acceptances':run['absolute_acceptances']}
                    if not all(torch.isfinite(torch.tensor(row[k])) for k in ['loss','relative_l2']):raise FloatingPointError('Nonfinite metrics')
                    run['history'].append(row);print(key,row,flush=True)
                def checkpoint():
                    tmp=ck.with_suffix('.tmp');torch.save({'state':state,'elapsed':elapsed,'accepted':accepted,'run':run},tmp);tmp.replace(ck);persist()
                try:
                    if not run['history']:record()
                    sync();t=time.perf_counter();obj.hvp(torch.zeros_like(state['w']),state['anchor']);sync();elapsed+=time.perf_counter()-t
                    while elapsed<a.seconds:
                        guard();sync();t=time.perf_counter()
                        try:result=lazy_cubic_step(obj,cfg,'gradient',state)
                        finally:sync();elapsed+=time.perf_counter()-t
                        if result is None:run['status']='converged';break
                        candidate,diag=result
                        # Keep only completed updates within the requested optimization budget.
                        if elapsed>a.seconds:break
                        state=candidate;accepted=elapsed;diag['seconds']=elapsed;run['diagnostics'].append(diag);run['hvp_calls']+=diag['hvp_calls'];run['absolute_acceptances']+=int(diag['accepted_via_absolute'])
                        if elapsed-last_log>=10:record();checkpoint();last_log=elapsed
                    if run['status']=='running':run['status']='completed'
                except (SubproblemFailed,FloatingPointError,ValueError,torch.linalg.LinAlgError) as exc:
                    run.update(status='failed',error=str(exc),failure_diagnostics=clean(getattr(exc,'diagnostics',None)))
                except (Deadline,KeyboardInterrupt):
                    run['status']='paused';raise
                finally:
                    run['consumed_seconds']=elapsed
                    if not run['history'] or run['history'][-1]['step']!=state['step']:record()
                    checkpoint();obj.clear_hessian()
        d['status']='completed' if all(r['status'] in ['completed','converged'] for r in d['runs'].values()) else 'completed_with_failures'
        d['summary']={}
        for factor in [0,2,5]:
            rows=[r for r in d['runs'].values() if r['name']==f'factor{factor}'];ok=len(rows)==len(seeds) and all(r['status'] in ['completed','converged'] for r in rows)
            d['summary'][str(factor)]={'successful_runs':sum(r['status'] in ['completed','converged'] for r in rows),'eligible':ok,'median_loss':statistics.median(r['history'][-1]['loss'] for r in rows) if ok else None,'median_l2':statistics.median(r['history'][-1]['relative_l2'] for r in rows) if ok else None,'absolute_acceptances':sum(r['absolute_acceptances'] for r in rows)}
    except Deadline:d['status']='time_limit'
    except KeyboardInterrupt:d['status']='paused'
    except Exception as exc:d.update(status='error',error=str(exc));raise
    finally:
        persist();proc.terminate();proc.wait();plot(a.out)

if __name__=='__main__':main()
