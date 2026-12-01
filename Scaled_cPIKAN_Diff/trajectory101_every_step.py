"""Seed101: save every weight state and measure third derivative along every incoming step."""
import argparse,hashlib,json,time,subprocess,sys,html,math
from pathlib import Path
import torch
from diffusion_objective import make_setup,DiffusionObjective
from lazy_newton_fp32_floor import LazyCubicConfig,initial_state,SubproblemFailed
from trial011_recovery_solver import adaptive_step
from compare_time import save
ROOT=Path(__file__).parent
class Deadline(Exception):pass
class ReferenceMismatch(Exception):pass

def reference_check(history,reference,tolerance=.25):
    """Operational reproduction gate, not a convergence or numerical-error bound."""
    expected={r['step']:r for r in reference['history']}
    errors=[]
    for r in history:
        if r['step'] not in expected:raise ValueError('Missing reference step')
        ref=expected[r['step']]
        for metric in ['loss','l2']:
            actual=r[metric];target=ref[metric]
            relative=abs(actual-target)/max(abs(target),1e-12)
            if not math.isfinite(relative):raise ValueError('Nonfinite reproduction metric')
            errors.append({'step':r['step'],'metric':metric,'relative_error':relative,'actual':actual,'reference':target})
    worst=max(errors,key=lambda r:r['relative_error']) if errors else None
    return {'passed':worst is not None and worst['relative_error']<=tolerance,
            'relative_tolerance':tolerance,'worst':worst,'checked_points':len(history)}


def atomic_pt(path,obj):
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(path)

from trajectory101 import dense, fd_check

def plot(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d=json.loads((out/'trajectory101_every_step_report.json').read_text());fig,axs=plt.subplots(2,2,figsize=(14,9))
    h=d['history'];axs[0,0].semilogy([r['step'] for r in h],[r['loss'] for r in h],label='Loss')
    axs[0,0].semilogy([r['step'] for r in h],[r['l2'] for r in h],label='Относительная ошибка L2');axs[0,0].set(xlabel='Шаг обучения',title='Траектория seed 101');axs[0,0].legend()
    rs=sorted(d['third'].values(),key=lambda r:r['step'])
    if rs:axs[0,1].semilogy([r['step'] for r in rs],[r['grad_norm'] for r in rs],label='FP64: диагностика')
    axs[0,1].semilogy([r['step'] for r in h],[r['grad_norm'] for r in h],label='FP32: обучение')
    axs[0,1].set(title='Норма градиента',xlabel='Шаг обучения');axs[0,1].legend()
    for name in ['step']:
        rs=sorted([r for r in d['third'].values() if r['direction']==name],key=lambda r:r['step'])
        label={'step':'Направление шага','random0':'Случайное 1','random1':'Случайное 2','random2':'Случайное 3'}[name]
        if rs:
            axs[1,0].semilogy([r['step'] for r in rs],[r['norm'] for r in rs],'o-',label=label)
            axs[1,1].loglog([r['grad_norm'] for r in rs],[r['norm'] for r in rs],'o',label=label)
    axs[1,0].set(title='Направленная третья производная',xlabel='Шаг обучения',ylabel='Спектральная норма DᵥH')
    axs[1,1].set(title='Изменение гессиана и градиент',xlabel='Норма градиента',ylabel='Спектральная норма DᵥH')
    for ax in axs.flat:ax.grid(alpha=.2)
    if d['third']:axs[1,0].legend(fontsize=8);axs[1,1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'curve.tmp.png',dpi=130);plt.close(fig);(out/'curve.tmp.png').replace(out/'curve.png')
    elapsed=d['elapsed_wall_seconds']+(max(0,time.time()-d['updated_unix']) if d['status']=='running' else 0)
    status=d['status'];banner='RUNNING' if status=='running' else ('COMPLETED' if status=='completed' else 'STOPPED · '+status.upper());color='#bd6b00' if status=='running' else ('#187d35' if status=='completed' else '#b52828')
    body=f'''<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="10"><style>body{{font-family:Arial;margin:0;background:#f7f7f7}}header{{background:{color};color:white;text-align:center;padding:24px;font-size:80px;font-weight:bold}}main{{padding:20px}}.timer{{font-size:36px}}</style><header>{banner}</header><main><div class="timer">{int(elapsed)//3600:02}:{int(elapsed)//60%60:02}:{int(elapsed)%60:02}</div><p>{html.escape(d.get('phase',''))}</p><p>Сохранено точек: {d.get('saved_points',0)}/{len(d['protocol']['snapshots'])}; направленные производные: {len(d['third'])}/{len(d['protocol']['snapshots'])}</p><p>Обучение FP32. Диагностика FP64 на CPU, без изменения весов. Направление шага — входящий шаг; в точке 0 — первый исходящий. Все веса и обучающие данные сохранены для последующего анализа других направлений.</p><img width="100%" src="curve.png?t={time.time()}"><p>{html.escape(d.get('error',''))}</p></main>'''
    (out/'dashboard.tmp').write_text(body);(out/'dashboard.tmp').replace(out/'dashboard.html')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('runs/trajectory101_every_step'));p.add_argument('--wall-seconds',type=float,default=48600);p.add_argument('--resume',action='store_true');p.add_argument('--watch',action='store_true');p.add_argument('--cpu-check',action='store_true');p.add_argument('--diagnostics-only',action='store_true');a=p.parse_args()
    if a.watch:
        while True:plot(a.out);time.sleep(10)
    if a.wall_seconds<=0:p.error('Positive wall budget required')
    if not a.cpu_check and not a.diagnostics_only and (not torch.cuda.is_available() or str(torch.__version__)!='2.8.0+cu128'):p.error('Requires torch 2.8.0+cu128 and CUDA')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    final=2 if a.cpu_check else 736;snapshots=list(range(final+1))
    files=['trajectory101_reference.json','trajectory101_every_step.py','trajectory101.py','ChebyKANLayer.py','trial011_recovery_solver.py','trial011_adaptive_solver.py','incremental_krylov.py','lazy_newton_fp32_floor.py','diffusion_objective.py','run_diffusion_adam.py','VS_ChebKAN.py']
    setup=make_setup(101,a.cpu_check);device='cpu' if a.cpu_check else 'cuda'
    protocol={'seed':101,'snapshots':snapshots,'final_step':final,'training_device':device,'diagnostic_device':'cpu','torch':str(torch.__version__),'smoke':a.cpu_check,'weights_sha256':setup['weights_sha256'],'data_sha256':setup['data_sha256'],'source_hashes':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in files}}
    reference=None if a.cpu_check else json.loads((ROOT/'trajectory101_reference.json').read_text())
    if reference and any(reference[k]!=protocol[k] for k in ['seed','weights_sha256','data_sha256']):p.error('Reference initialization/data mismatch')
    protocol['reference_relative_tolerance']=.25
    if a.diagnostics_only and not a.resume:p.error('--diagnostics-only requires --resume')
    a.out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(a.out/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    report=a.out/'trajectory101_every_step_report.json'
    if a.resume:
        d=json.loads(report.read_text())
        if d['protocol']!=protocol:p.error('Source/protocol mismatch')
    else:
        if report.exists():p.error('Use --resume or new --out')
        d={'protocol':protocol,'history':[],'third':{},'elapsed_wall_seconds':0,'training_seconds':0}
    source_dir=a.out/'sources';source_dir.mkdir(exist_ok=True)
    for name in files:
        destination=source_dir/name
        if not destination.exists():destination.write_bytes((ROOT/name).read_bytes())
    previous=d['elapsed_wall_seconds'];started=time.monotonic();deadline=started+a.wall_seconds
    def guard():
        if time.monotonic()>=deadline:raise Deadline()
    def persist():
        d.update(elapsed_wall_seconds=previous+time.monotonic()-started,updated_unix=time.time());save(report,d)
    d.update(status='running',phase='Обучение: сохранение траектории');persist()
    proc=subprocess.Popen([sys.executable,__file__,'--watch','--out',str(a.out)])
    try:
        cfg=LazyCubicConfig(L0=.42004168200420927,L1=243.08178149075988,alpha=1.0497147981924668,subproblem_rtol=.1,cubic_iters=20,cubic_iters_max=528)
        checkpoint=a.out/'training.pt'
        if a.diagnostics_only:
            if not checkpoint.exists() or torch.load(checkpoint,map_location='cpu',weights_only=True)['state']['step']!=final:raise ValueError('Training must be complete before diagnostics-only')
        device='cpu' if a.diagnostics_only else device
        obj=DiffusionObjective(setup,device,torch.float32)
        if not (a.out/'training_setup.pt').exists():atomic_pt(a.out/'training_setup.pt',setup)
        if checkpoint.exists():state=torch.load(checkpoint,map_location=device,weights_only=True)['state']
        else:state=initial_state(obj,cfg);state['calibration_seed']=101
        def sync():
            if device=='cuda':torch.cuda.synchronize()
        original=obj.hvp
        def guarded_hvp(v,w):guard();return original(v,w)
        obj.hvp=guarded_hvp
        def record():
            d['history'].append({'step':state['step'],'loss':float(obj.value(state['w'])),'l2':obj.relative_l2(state['w']),'grad_norm':float(state['grad'].norm())})
        def verify_reference():
            if reference is None:return
            d['reference_check']=reference_check(d['history'],reference)
            if not d['reference_check']['passed']:
                persist()
                raise ReferenceMismatch('Loss/L2 deviated by more than 25% from the saved seed101 trajectory; weights retained, diagnostics not started')
        if not d['history']:record()
        verify_reference()
        while state['step']<final:
            guard();sync();t=time.monotonic();result=adaptive_step(obj,cfg,state,'incremental');sync();d['training_seconds']+=time.monotonic()-t
            if result is None:raise RuntimeError('Converged before requested trajectory endpoint')
            new,diag=result;delta=(new['w']-state['w']).detach().cpu().double();v=delta/delta.norm()
            if state['step']==0:atomic_pt(a.out/'point_0.pt',{'w':state['w'].cpu(),'direction':v,'direction_kind':'outgoing','step':0,'step_length':float(delta.norm()),'gradient_fp32':state['grad'].cpu(),'loss_fp32':state['loss']})
            state=new
            if state['step'] in snapshots:atomic_pt(a.out/f"point_{state['step']}.pt",{'w':state['w'].cpu(),'direction':v,'direction_kind':'incoming','step':state['step'],'step_length':float(delta.norm()),'gradient_fp32':state['grad'].cpu(),'loss_fp32':state['loss']})
            if state['step']%5==0 or state['step']==final:record()
            d['saved_points']=state['step']+1
            atomic_pt(checkpoint,{'state':state});persist();print('training',state['step'],flush=True)
            verify_reference()
        obj.clear_hessian();del obj,state
        if device=='cuda':torch.cuda.empty_cache()
        # First reproduce the old coarse grid, then fill every missing step.
        coarse=[s for s in [0,10,20,40,80,*range(120,737,40),736] if s in snapshots]
        priority=coarse+[s for s in snapshots if s not in coarse]
        if not all((a.out/f'point_{s}.pt').exists() for s in snapshots):raise ValueError('Missing saved weights')
        saved_setup=torch.load(a.out/'training_setup.pt',map_location='cpu',weights_only=True)
        if saved_setup['data_sha256']!=protocol['data_sha256']:raise ValueError('Saved data mismatch')
        setup=saved_setup
        obj=DiffusionObjective(setup,'cpu',torch.float64)
        for step in priority:
            guard();x=torch.load(a.out/f'point_{step}.pt',map_location='cpu',weights_only=True);w=x['w'].double();key=str(step)
            for i,name in enumerate(['step']):
                task=f'{step}_{name}'
                if task in d['third']:continue
                guard();d['phase']=f'Третья производная: шаг {step}, направление {name}';persist();t=time.monotonic()
                v=x['direction']
                grad_norm=float(obj.grad(w).norm())
                T,asym=dense(obj,w,v,guard);e=torch.linalg.eigvalsh(T);checks=fd_check(obj,w,v,T,guard)
                # Record failed verification explicitly; do not silently treat it as validated.
                validated=asym<1e-8 and min(c['relative_error'] for c in checks)<1e-3
                atomic_pt(a.out/f'third_{task}.pt',{'eigenvalues':e,'direction':v})
                d['third'][task]={'step':step,'direction':name,'direction_kind':x['direction_kind'] if i==0 else 'fixed_random','norm':float(e.abs().max()),'grad_norm':grad_norm,'symmetry_relative_error':asym,'finite_difference':checks,'validated':validated,'seconds':time.monotonic()-t};persist();print(task,d['third'][task],flush=True)
        d['status']='completed' if all(r['validated'] for r in d['third'].values()) else 'completed_with_validation_warnings'
    except ReferenceMismatch as exc:d.update(status='reference_mismatch',error=str(exc))
    except (Deadline,KeyboardInterrupt):d['status']='paused'
    except Exception as exc:d.update(status='error',error=str(exc));raise
    finally:persist();proc.terminate();proc.wait();plot(a.out)
if __name__=='__main__':main()
