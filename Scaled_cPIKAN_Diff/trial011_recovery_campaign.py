"""Replay failed states with old/new rules; gate fresh runs on successful recovery."""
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
from lazy_newton_fp32_floor import LazyCubicConfig,initial_state,lazy_cubic_step,SubproblemFailed
from trial011_adaptive_solver import adaptive_step as control_step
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
    d=json.loads((out/'recovery_report.json').read_text());phase=d.get('phase','starting')
    fig,axs=plt.subplots(2,2,figsize=(13,7))
    for r in d['runs'].values():
        if r['phase']!=phase:continue
        h=r['history'];ds=r['diagnostics'];label=f"{r['mode']} / seed {r['seed']}"
        for ax,key in zip(axs[0],['loss','relative_l2']):
            ax.semilogy([p['seconds'] for p in h],[p[key] for p in h],label=label)
            if r['status']=='failed' and h:ax.plot(h[-1]['seconds'],h[-1][key],'rx')
            ax.set(xlabel='Optimization seconds in this run',ylabel=key)
        axs[1,0].plot([p['seconds'] for p in h],[p['absolute_acceptances'] for p in h],label=label)
        axs[1,1].plot([p['seconds'] for p in ds],[p['hvp_calls'] for p in ds],label=label)
    axs[1,0].set(xlabel='Optimization seconds',ylabel='Steps accepted via absolute tolerance')
    axs[1,1].set(xlabel='Optimization seconds',ylabel='HVP calls per step (including calibration)')
    for ax in axs.flat:ax.grid(alpha=.2)
    if axs[0,0].lines:axs[0,0].legend(fontsize=7,ncol=2)
    fig.tight_layout();fig.savefig(out/'curve.tmp.png',dpi=120);plt.close(fig);(out/'curve.tmp.png').replace(out/'curve.png')
    elapsed=int(d.get('elapsed_wall_seconds',0))
    if d['status']=='running':elapsed+=max(0,int(time.time()-d['updated_unix']))
    status=d['status']
    banner,color=('RUNNING','#c76a00') if status=='running' else (('COMPLETED','#167d32') if status=='completed' else (('COMPLETED · WITH FAILURES','#a93c16') if status=='completed_with_failures' else ('STOPPED · '+status.upper(),'#b51c2b')))
    rows=''.join(f"<tr><td>{html.escape(k)}</td><td>{r['status']}</td><td>{r['history'][-1]['step'] if r['history'] else '-'}</td><td>{r['absolute_acceptances']}</td><td>{html.escape(r.get('error',''))}</td></tr>" for k,r in d['runs'].items())
    text=f'''<html><head><meta charset="utf-8"><meta http-equiv="refresh" content="10"><style>body{{font-family:Arial;margin:0;background:#f4f4f4}}.banner{{background:{color};color:white;padding:28px;text-align:center;font-size:clamp(44px,6vw,100px);font-weight:900}}.timer{{font-size:38px;text-align:center;padding:12px}}main{{padding:16px}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbb;padding:8px}}</style></head><body><div class="banner">{banner}</div><div class="timer">{elapsed//3600:02}:{elapsed//60%60:02}:{elapsed%60:02} · {phase}</div><main><p>trial_011 recovery: control replay, one remeasurement per phase, gated fresh runs. Calibration is empirical, not a certified error bound.</p><img width="100%" src="curve.png?t={time.time()}"><table><tr><th>Run</th><th>Status</th><th>Step</th><th>Absolute acceptances</th><th>Error</th></tr>{rows}</table></main></body></html>'''
    (out/'dashboard.tmp').write_text(text);(out/'dashboard.tmp').replace(out/'dashboard.html')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('runs/trial011_stability'))
    p.add_argument('--out',type=Path,default=Path('runs/trial011_recovery'))
    p.add_argument('--continuation-seconds',type=float,default=180)
    p.add_argument('--fresh-seconds',type=float,default=1800)
    p.add_argument('--wall-seconds',type=float,default=7200)
    p.add_argument('--resume',action='store_true');p.add_argument('--watch',action='store_true');p.add_argument('--cpu-check',action='store_true')
    a=p.parse_args()
    if a.watch:
        while True:plot(a.out);time.sleep(10)
    if min(a.continuation_seconds,a.fresh_seconds,a.wall_seconds)<=0:p.error('Positive time budgets required')
    device='cpu' if a.cpu_check else 'cuda'
    if not a.cpu_check and (not torch.cuda.is_available() or str(torch.__version__)!='2.8.0+cu128'):p.error('Requires original torch 2.8.0+cu128 environment')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    seeds=[3] if a.cpu_check else [3,4,5];fresh=seeds
    files={s:a.source/f'fresh_incremental_seed{s}.pt' for s in seeds}
    for f in files.values():
        if not f.exists():p.error(f'Missing continuation checkpoint: {f}')
    protocol={'continuation_seconds':a.continuation_seconds,'fresh_seconds':a.fresh_seconds,'wall_seconds':a.wall_seconds,'device':device,'torch':str(torch.__version__),'continuation_seeds':seeds,'fresh_seeds':fresh,'input_hashes':{str(s):hashlib.sha256(f.read_bytes()).hexdigest() for s,f in files.items()},'source_hashes':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['trial011_recovery_campaign.py','trial011_recovery_solver.py','trial011_adaptive_solver.py','incremental_krylov.py','lazy_newton_fp32_floor.py','diffusion_objective.py']}}
    a.out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(a.out/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=a.out/'recovery_report.json'
    if a.resume:
        d=json.loads(path.read_text())
        if d['protocol']!=protocol:p.error('Resume protocol/source mismatch')
    else:
        if path.exists():p.error('Output exists; use --resume or new --out')
        d={'protocol':protocol,'started_unix':time.time(),'elapsed_wall_seconds':0,'runs':{},'runtime':{'gpu':torch.cuda.get_device_name() if device=='cuda' else None,'cuda':torch.version.cuda,'tf32':False,'amp':False}}
    start=time.monotonic();prior=d['elapsed_wall_seconds'];deadline=start+a.wall_seconds
    d.update(status='running',phase='preflight')
    def persist():d.update(elapsed_wall_seconds=prior+time.monotonic()-start,updated_unix=time.time());save(path,clean(d))
    def guard():
        if time.monotonic()>=deadline:raise Deadline()
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    persist();proc=subprocess.Popen([sys.executable,__file__,'--watch','--out',str(a.out)])
    cfg=LazyCubicConfig(L0=.42004168200420927,L1=243.08178149075988,alpha=1.0497147981924668,subproblem_rtol=.1,cubic_iters=20,cubic_iters_max=528)
    try:
        sources={s:torch.load(f,map_location=device,weights_only=True) for s,f in files.items()}
        for seed,x in sources.items():
            if x['run']['seed']!=seed or x['run']['mode']!='incremental' or x['run']['phase']!='fresh':raise ValueError('Wrong source checkpoint')
            if any(x['run']['config'][k]!=v for k,v in asdict(cfg).items() if k!='absolute_tolerance'):raise ValueError('Source parameters differ from trial_011')
            if not a.cpu_check and x['run']['status']!='failed':raise ValueError('Expected failed stability checkpoint')
            if x['state'].get('phase_floor',0)<=0:raise ValueError('Source cached floor must be positive')
            setup=make_setup(seed,False)
            if x['run']['data_sha256']!=setup['data_sha256']:raise ValueError('Source data hash differs')
            if any(x['state'][k].dtype!=torch.float32 for k in ['w','anchor','grad']):raise ValueError('Expected FP32 checkpoint')
        plans=[('replay',mode,s,a.continuation_seconds) for s in seeds for mode in ['control','recovery']]
        plans += [('fresh','recovery',s,a.fresh_seconds) for s in fresh]
        d['plans']=[dict(phase=ph,mode=mo,seed=s,budget=bu) for ph,mo,s,bu in plans];persist()
        for phase,mode,seed,budget in plans:
            if phase=='fresh':
                eligible=all(d['runs'].get(f'replay_recovery_seed{s}',{}).get('status') in ['completed','converged'] for s in seeds)
                eligible=eligible and all(bool(d['runs'].get(f'replay_recovery_seed{s}',{}).get('diagnostics')) for s in seeds)
                d['fresh_gate']={'passed':eligible,'requirement':'All recovery replays complete their budgets and accept at least one step'}
                if not eligible:break
            key=f'{phase}_{mode}_seed{seed}';ck=a.out/f'{key}.pt';d['phase']=phase
            if key in d['runs'] and d['runs'][key]['status'] in ['completed','converged','failed']:continue
            guard();setup=make_setup(seed,False);obj=DiffusionObjective(setup,device,torch.float32);original=obj.hvp
            calls=[0]
            def hvp(v,anchor):guard();calls[0]+=1;return original(v,anchor)
            obj.hvp=hvp
            run={'phase':phase,'mode':mode,'seed':seed,'status':'running','history':[],'diagnostics':[],'absolute_acceptances':0,'calibrations':0,'hvp_calls_all':0,'weights_sha256':setup['weights_sha256'],'data_sha256':setup['data_sha256'],'budget_seconds':budget}
            state=None;elapsed=0.;accepted=0.;run_cfg=cfg
            if phase=='replay':
                state=dict(sources[seed]['state'])
                run['source_step']=state['step'];run['epsilon_abs']=state['phase_floor']
            if ck.exists():
                old=torch.load(ck,map_location=device,weights_only=True);state=old['state'];run=old['run'];elapsed=old['elapsed'];accepted=old['accepted'];run['status']='running'
            run['config']=asdict(run_cfg);d['runs'][key]=run;last_log=elapsed;base_calls=run['hvp_calls_all']
            def record():
                row={'step':state['step'],'seconds':accepted,'loss':float(obj.value(state['w'])),'relative_l2':obj.relative_l2(state['w']),'absolute_acceptances':run['absolute_acceptances']}
                if not all(torch.isfinite(torch.tensor(row[k])) for k in ['loss','relative_l2']):raise FloatingPointError('Nonfinite metrics')
                run['history'].append(row);print(key,row,flush=True)
            def checkpoint():
                run['hvp_calls_all']=base_calls+calls[0]
                tmp=ck.with_suffix('.tmp');torch.save({'state':state,'run':run,'elapsed':elapsed,'accepted':accepted},tmp);tmp.replace(ck);persist()
            try:
                sync();t=time.perf_counter()
                if state is None:
                    state=initial_state(obj,run_cfg);state['calibration_seed']=seed
                else:obj.hvp(torch.zeros_like(state['w']),state['anchor'])
                sync();elapsed+=time.perf_counter()-t
                if not run['history']:record()
                while elapsed<budget:
                    guard();sync();t=time.perf_counter()
                    try:result=(control_step if mode=='control' else adaptive_step)(obj,run_cfg,state,'incremental')
                    finally:sync();elapsed+=time.perf_counter()-t
                    if result is None:run['status']='converged';break
                    candidate,diag=result
                    if elapsed>budget:break
                    state=candidate;accepted=elapsed;diag['seconds']=accepted;run['diagnostics'].append(diag);run['absolute_acceptances']+=int(diag['accepted_via_absolute']);run['calibrations']+=int(diag.get('calibration') is not None)
                    if elapsed-last_log>=10:record();checkpoint();last_log=elapsed
                if run['status']=='running':run['status']='completed'
            except (SubproblemFailed,FloatingPointError,ValueError,torch.linalg.LinAlgError) as exc:
                run.update(status='failed',error=str(exc),failure_diagnostics=clean(getattr(exc,'diagnostics',None)))
            except (Deadline,KeyboardInterrupt):run['status']='paused';raise
            finally:
                run['hvp_calls_all']=base_calls+calls[0];run['consumed_seconds']=elapsed
                if state is not None and (not run['history'] or run['history'][-1]['step']!=state['step']):record()
                checkpoint();obj.clear_hessian()
        d['summary']={}
        for phase,mode in [('replay','control'),('replay','recovery'),('fresh','recovery')]:
            rs=[r for r in d['runs'].values() if r['phase']==phase and r['mode']==mode];expected=len(seeds if phase=='replay' else fresh)
            ok=len(rs)==expected and all(r['status'] in ['completed','converged'] for r in rs)
            d['summary'][phase+'_'+mode]={'eligible':ok,'successful_runs':sum(r['status'] in ['completed','converged'] for r in rs),'median_loss':statistics.median(r['history'][-1]['loss'] for r in rs) if ok else None,'median_l2':statistics.median(r['history'][-1]['relative_l2'] for r in rs) if ok else None}
        d['status']='completed' if d.get('fresh_gate',{}).get('passed',False) and all(r['status'] in ['completed','converged'] for r in d['runs'].values() if r['mode']!='control') else 'completed_with_failures'
    except Deadline:d['status']='time_limit'
    except KeyboardInterrupt:d['status']='paused'
    except Exception as exc:d.update(status='error',error=str(exc));raise
    finally:persist();proc.terminate();proc.wait();plot(a.out)

if __name__=='__main__':main()
