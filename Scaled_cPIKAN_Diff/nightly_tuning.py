"""Bounded overnight alpha then L0/L1 search, with compatible result reuse."""
import argparse, hashlib, json, os, signal, statistics, subprocess, sys, time
from pathlib import Path
import torch
from dataclasses import asdict
from compare_time import save
from diffusion_objective import make_setup, DiffusionObjective
from lazy_newton import LazyCubicConfig, initial_state, lazy_cubic_step, SubproblemFailed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,default=Path('runs/newton_tuning_m6/tuning_report.json'))
    p.add_argument('--out',type=Path,default=Path('runs/nightly_tuning'))
    p.add_argument('--reuse',type=Path,nargs='*',default=[Path('runs/alpha_tuning/alpha_report.json'),Path('runs/hessian_period_tuning/period_report.json')])
    p.add_argument('--hours',type=float,default=8.5)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--deadline',type=float,default=0,help=argparse.SUPPRESS)
    a=p.parse_args()
    if not 0<a.hours<=8.5:p.error('hours must be in (0,8.5]')
    if not a.worker:
        # External watchdog bounds even a stuck CUDA operation. Reserve 30 seconds for shutdown.
        deadline=time.time()+a.hours*3600
        cmd=[sys.executable,__file__,*sys.argv[1:],'--worker','--deadline',str(deadline-30)]
        proc=subprocess.Popen(cmd,start_new_session=True)
        try:proc.wait(timeout=max(1,a.hours*3600-30))
        except (subprocess.TimeoutExpired,KeyboardInterrupt):
            os.killpg(proc.pid,signal.SIGINT)
            try:proc.wait(timeout=20)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        return
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    device='cpu' if a.smoke else 'cuda'
    if not a.smoke and (str(torch.__version__)!='2.8.0+cu128' or not torch.cuda.is_available()):p.error('Requires CUDA torch 2.8.0+cu128')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    src=json.loads(a.report.read_text());c=src['best_adaptive']
    if src['status']!='completed' or src['protocol']['smoke'] or src['protocol']['dtype']!='float32':p.error('Need completed full float32 tuning')
    a.out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(a.out/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    hashes={n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() for n in ['diffusion_objective.py','lazy_newton.py']}
    budget=2 if a.smoke else 900;short=1 if a.smoke else 450;seeds=[0] if a.smoke else [0,1,2]
    protocol=dict(candidate=c,budget=budget,short=short,seeds=seeds,hashes=hashes,torch=str(torch.__version__),smoke=a.smoke,runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path=a.out/'nightly_report.json'
    d=json.loads(path.read_text()) if path.exists() else dict(protocol=protocol,runs={},started_unix=time.time(),plans={})
    if d['protocol']!=protocol:p.error('Existing output protocol mismatch')
    d.pop('stopped_unix',None)
    d.update(status='running',deadline_unix=a.deadline,reuse_rejections=[])
    save(a.out/'tuning_source.json',src)
    setups={s:make_setup(s,a.smoke) for s in seeds}
    def key(cfg,seed):return hashlib.sha256(json.dumps([cfg,seed],sort_keys=True).encode()).hexdigest()[:20]
    def flush():
        d['updated_unix']=time.time();save(path,d)
    # Import only full time-budget results with matching math, runtime, setup and config.
    for file in a.reuse:
        if not file.exists():continue
        old=json.loads(file.read_text());sp=old.get('protocol',{})
        if sp.get('smoke')!=a.smoke or sp.get('torch')!=str(torch.__version__) or sp.get('device')!=device or any(sp.get('source_sha256',{}).get(n)!=v for n,v in hashes.items()):
            d['reuse_rejections'].append(str(file));continue
        for r in old.get('runs',[]):
            seed=r['seed'];cfg=old['configs'][r['name']]
            if seed not in seeds or any(r.get(k)!=setups[seed][k] for k in ['weights_sha256','data_sha256']):continue
            k=key(cfg,seed)
            if k not in d['runs']:
                imported=dict(r,config=cfg,completed_budget=sp['budget_seconds'] if r['status']=='completed' else 0,reused_from=str(file))
                oldcp=file.parent/f'{r["name"]}_seed{seed}.pt'
                if r['status'] not in ['completed','failed'] and not oldcp.exists():continue
                if oldcp.exists():
                    data=torch.load(oldcp,map_location='cpu',weights_only=False)
                    imported=dict(data['run'],config=cfg,completed_budget=sp['budget_seconds'] if data['run']['status']=='completed' else 0,reused_from=str(file))
                    torch.save(dict(state=data['state'],elapsed=data['elapsed'],run=imported),a.out/f'{k}.pt')
                d['runs'][k]=imported
    def check():
        if time.time()>=a.deadline:raise KeyboardInterrupt()
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    def point(r,b):return next((x for x in reversed(r['history']) if x['seconds']<=b),r['history'][0])
    def trial(cfg,seed,target):
        check();k=key(cfg,seed);r=d['runs'].get(k)
        print(d.get('phase'), 'seed',seed,'alpha',cfg['alpha'],'L0',cfg['L0'],'L1',cfg['L1'],'budget',target,flush=True)
        if r and (r['status']=='failed' or r.get('completed_budget',0)>=target):return r
        cp=a.out/f'{k}.pt';obj=DiffusionObjective(setups[seed],device);conf=LazyCubicConfig(**cfg)
        if cp.exists():
            data=torch.load(cp,map_location=device,weights_only=False);state=data['state'];elapsed=data['elapsed'];r=data['run']
            sync();t=time.perf_counter();obj.hvp(torch.zeros_like(state['w']),state['anchor']);sync();elapsed+=time.perf_counter()-t
        else:
            sync();t=time.perf_counter();state=initial_state(obj,conf);sync();elapsed=time.perf_counter()-t
            r=dict(config=cfg,seed=seed,status='running',history=[],weights_sha256=setups[seed]['weights_sha256'],data_sha256=setups[seed]['data_sha256'],solver_budgets={},hvp_calls=0)
        d['runs'][k]=r;r['status']='running';d['active']=dict(key=k,seed=seed,config=cfg,budget=target)
        def record(sec):
            r['history'].append(dict(step=state['step'],seconds=sec,loss=state['loss'],relative_l2=obj.relative_l2(state['w'])))
        def persist():
            tmp=cp.with_suffix('.tmp');torch.save(dict(state=state,elapsed=elapsed,run=r),tmp);tmp.replace(cp);flush()
        if not r['history']:record(0.)
        accepted=r['history'][-1]['seconds'];last=elapsed
        try:
            while elapsed<target:
                check();sync();t=time.perf_counter();result=lazy_cubic_step(obj,conf,'gradient',state);sync();elapsed+=time.perf_counter()-t
                if result is None or elapsed>target:break
                state,diag=result;accepted=elapsed
                b=str(diag['krylov_budget']);r['solver_budgets'][b]=r['solver_budgets'].get(b,0)+1;r['hvp_calls']+=diag['hvp_calls']
                if elapsed-last>=10:record(accepted);persist();last=elapsed
            if r['history'][-1]['step']!=state['step']:record(accepted)
            r.update(status='completed',completed_budget=target)
        except (SubproblemFailed,FloatingPointError,ValueError,torch.linalg.LinAlgError) as exc:r.update(status='failed',error=str(exc))
        finally:
            if r['history'][-1]['step']!=state['step']:record(accepted)
            persist();obj.clear_hessian()
        return r
    def rank(configs,b):
        rows=[]
        for cfg in configs:
            rs=[d['runs'].get(key(cfg,s)) for s in seeds]
            if all(r and r['status']=='completed' and r.get('completed_budget',0)>=b for r in rs):
                rows.append(dict(config=cfg,median_loss=statistics.median(point(r,b)['loss'] for r in rs),median_l2=statistics.median(point(r,b)['relative_l2'] for r in rs)))
        return sorted(rows,key=lambda r:r['median_loss'])
    def group(name,configs,b):
        d['phase']=name;flush()
        for cfg in configs:
            for seed in seeds:trial(cfg,seed,b)
        rows=rank(configs,b);d[name+'_ranking']=rows;flush()
        if not rows:raise RuntimeError('No eligible candidates in '+name)
        return rows
    # Rendering is CPU-only and outside the optimization clock.
    flush();plot=subprocess.Popen([sys.executable,str(Path(__file__).with_name('nightly_dashboard.py')),str(a.out)])
    try:
        alphas=[asdict(LazyCubicConfig(L0=c['L0'],L1=c['L1'],alpha=x,hessian_period=5,cubic_iters=20,cubic_iters_max=60)) for x in [2.,2.5,3.,3.5,4.]]
        best=group('alpha',alphas,budget)[0]['config'];d['selected_alpha']=best['alpha']
        grid=[dict(best,L0=best['L0']*u,L1=best['L1']*v) for u in [1/3,1,3] for v in [1/3,1,3]]
        rows=group('coefficients_screen',grid,short)
        finalists=[r['config'] for r in rows[:2]]
        # Always retain the alpha-stage winner as a full-budget control, without rerunning it.
        if best not in finalists:finalists.append(best)
        rows=group('coefficients_final',finalists,budget)
        d.update(status='completed',winner=rows[0]['config'],active=None)
    except KeyboardInterrupt:d['status']='paused_or_time_limit'
    except Exception as exc:d.update(status='error',error=str(exc));raise
    finally:
        d['stopped_unix']=time.time();flush();plot.terminate();plot.wait(timeout=5)
        subprocess.run([sys.executable,str(Path(__file__).with_name('nightly_dashboard.py')),str(a.out),'--once'],timeout=10)

if __name__=='__main__':main()
