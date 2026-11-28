"""Resumable adaptive lazy Newton tuning for scaled diffusion, physical M=6."""
from __future__ import annotations
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from diffusion_objective import DiffusionObjective, make_setup, preflight
from lazy_newton import LazyCubicConfig, SubproblemFailed, initial_state, lazy_cubic_step

ROOT = Path(__file__).resolve().parent


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def atomic_save(path, value):
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def source_hashes():
    names = ['tune_lazy_newton.py', 'diffusion_objective.py', 'lazy_newton.py',
             'run_diffusion_adam.py', 'ChebyKANLayer.py', 'VS_ChebKAN.py', 'Data_Diff.py']
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}


class PauseRun(Exception):
    pass


class Suite:
    def __init__(self, args):
        self.args, self.out = args, args.out
        self.dtype = getattr(torch, args.dtype)
        self.started = time.monotonic()
        self.new_steps = 0
        self.objects = {}
        self.report_path = self.out/'tuning_report.json'
        self.spec = dict(seed=args.seed, dtype=args.dtype, device=args.device, smoke=args.smoke,
                         problem_M=6, hessian_period=5, budgets=[25,100,500] if not args.smoke else [2,3,5],
                         alphas=[0.5,1,2,3,4,6], ratios=[0.001,0.01,0.1,0.5],
                         factors=[0.1,1,10], eval_every=5, solver={'initial':20,'maximum':60,'rtol':0.01},
                         source_sha256=source_hashes())
        if args.resume:
            self.report = json.loads(self.report_path.read_text())
            if self.report['protocol'] != self.spec:
                raise ValueError('Resume protocol/source differs; use the same options and source or a new --out')
            current_runtime = dict(torch=str(torch.__version__), numpy=np.__version__,
                                   cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
            if any(self.report['runtime'].get(k) != v for k,v in current_runtime.items()):
                raise ValueError('Numerical environment changed since the saved run')
        else:
            if self.report_path.exists():
                raise ValueError('Run exists: pass --resume or choose a new --out')
            self.report = dict(protocol=self.spec, status='starting', phase='preflight', trials={}, plans={},
                               setups={}, preflight={}, runtime=dict(torch=str(torch.__version__),
                               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                               numpy=np.__version__, python=sys.version, platform=platform.platform(),
                               gpu=torch.cuda.get_device_name() if args.device=='cuda' else None,
                               tf32=False, amp=False), elapsed_seconds=0)
        self.previous_elapsed = self.report.get('elapsed_seconds',0)
        self.report['status'] = 'running'
        self.report.pop('error',None)
        if args.adam_run and 'adam_reference' not in self.report:
            config = json.loads((args.adam_run/'config.json').read_text())
            expected = dict(m=6, seed=args.seed, architecture=[2,8,8,1], degree=5,
                            diffusivity=0.1, loss_weights=[0.01,1.,1.],
                            n_interior=2000,n_initial=400,n_boundary_each=200)
            mismatch = [k for k,v in expected.items() if config.get(k)!=v]
            if mismatch:
                raise ValueError(f'Adam protocol differs: {mismatch}')
            with (args.adam_run/'metrics.csv').open() as f:
                rows = [{k: float(v) if v else None for k,v in row.items()} for row in csv.DictReader(f)]
            self.report['adam_reference'] = dict(config=config, history=rows,
                comparable=(config.get('dtype')==args.dtype and not args.smoke),
                note='Adam losses are before the update; L2 is after it. Newton metrics are after the update.')
        self.save()

    def save(self):
        self.report['elapsed_seconds'] = self.previous_elapsed + time.monotonic()-self.started
        self.report['updated_utc'] = datetime.now(timezone.utc).isoformat()
        atomic_json(self.report_path,self.report)

    def objective(self,seed):
        if seed not in self.objects:
            path=self.out/f'setup_seed{seed}.pt'
            if path.exists():
                setup=torch.load(path,weights_only=False,map_location='cpu')
            else:
                setup=make_setup(seed,self.args.smoke)
                atomic_save(path,setup)
            self.report['setups'][str(seed)]={k:setup[k] for k in ['seed','weights_sha256','data_sha256']}
            self.objects[seed]=DiffusionObjective(setup,self.args.device,self.dtype)
        return self.objects[seed]

    def trial(self,candidate,seed,budget):
        key=f"{candidate['id']}_seed{seed}"
        path=self.out/'checkpoints'/f'{key}.pt'
        obj=self.objective(seed)
        cfg=LazyCubicConfig(L0=candidate['L0'],L1=candidate['L1'],alpha=candidate['alpha'])
        entry=self.report['trials'].setdefault(key,dict(candidate=candidate,seed=seed,status='pending',history=[]))
        if path.exists():
            payload=torch.load(path,weights_only=False,map_location=self.args.device)
            state,rows,seconds=payload['state'],payload['rows'],payload['seconds']
            if payload['candidate']!=candidate or payload['seed']!=seed:
                raise ValueError('Checkpoint candidate mismatch')
            entry['history']=rows
        else:
            state=initial_state(obj,cfg)
            seconds=0.
            rows=[dict(step=0,train_loss=state['loss'],grad_norm=float(state['grad'].norm()),
                       train_seconds=0.,relative_l2=obj.relative_l2(state['w']),total_hvp_calls=0)]
            entry['history']=rows
        if entry['status']=='failed':
            return entry
        if state['step']>=budget or entry['status']=='converged':
            return entry
        entry['status']='running'
        self.report['active']=dict(trial=key,budget=budget,step=state['step'])
        self.save()
        last_report_write = time.monotonic()
        try:
            while state['step']<budget:
                if self.args.device=='cuda': torch.cuda.synchronize()
                start=time.monotonic()
                result=lazy_cubic_step(obj,cfg,'gradient',state)
                if self.args.device=='cuda': torch.cuda.synchronize()
                seconds+=time.monotonic()-start
                if result is None:
                    entry['status']='converged'
                    break
                state,diag=result
                diag['train_seconds']=seconds
                diag['relative_l2']=obj.relative_l2(state['w']) if state['step']%5==0 or state['step']==budget else None
                rows.append(diag)
                atomic_save(path,dict(state=state,rows=rows,seconds=seconds,candidate=candidate,seed=seed))
                self.new_steps+=1
                self.report['active']['step']=state['step']
                self.report['active']['estimated_remaining_seconds']=(budget-state['step'])*seconds/state['step']
                if time.monotonic()-last_report_write >= 5 or state['step']==budget:
                    self.save()
                    last_report_write = time.monotonic()
                if state['step']%5==0 or state['step']==budget:
                    print(f"{self.report['phase']} {key} {state['step']}/{budget} "
                          f"loss={diag['train_loss']:.5g} g={diag['grad_norm']:.3g} "
                          f"L2={diag['relative_l2']:.4g} time={seconds:.1f}s",flush=True)
                if self.args.stop_after and self.new_steps>=self.args.stop_after:
                    raise PauseRun('Requested stop-after reached; resume with --resume')
            if entry['status']!='converged':
                entry['status']='completed'
        except (SubproblemFailed,FloatingPointError,ValueError,torch.linalg.LinAlgError) as exc:
            entry['status']='failed'
            entry['failure']=dict(type=type(exc).__name__,message=str(exc),
                                  diagnostics=getattr(exc,'diagnostics',None),attempt_seconds=seconds)
            print(f"FAILED {key}: {exc}",flush=True)
        finally:
            obj.clear_hessian()
            entry['history']=rows
            self.save()
        return entry

    def score(self,candidate,budget,seed=None):
        seed=self.args.seed if seed is None else seed
        t=self.report['trials'].get(f"{candidate['id']}_seed{seed}")
        if not t or t['status']=='failed' or not t['history']:
            return math.inf
        row=t['history'][-1]
        if row['step']<budget and t['status']!='converged':
            return math.inf
        return row['train_loss']

    def run_group(self,name,candidates,budget,seed=None):
        self.report['phase']=name
        self.report['stage']=dict(candidates=len(candidates),budget=budget,done=0)
        for i,c in enumerate(candidates):
            self.trial(c,self.args.seed if seed is None else seed,budget)
            self.report['stage']['done']=i+1
            self.save()

    def ranked(self,candidates,budget):
        return sorted((c for c in candidates if math.isfinite(self.score(c,budget))),
                      key=lambda c:(self.score(c,budget),c['id']))

    def select(self,key,candidates,budget,count,preserve=False):
        if key not in self.report['plans']:
            ranked=self.ranked(candidates,budget)
            chosen=[]
            if preserve:
                for group in self.spec['alphas']+['fixed']:
                    c=next((c for c in ranked if (c['alpha'] if c['kind']=='adaptive' else 'fixed')==group),None)
                    if c: chosen.append(c)
            for c in ranked:
                if len(chosen)>=count: break
                if c not in chosen: chosen.append(c)
            if not chosen:
                raise RuntimeError(f'No successful configurations at {key}; inspect failures in tuning_report.json')
            self.report['plans'][key]=chosen[:count]
            self.save()
        return self.report['plans'][key]

    def execute(self):
        obj=self.objective(self.args.seed)
        if not self.report['preflight']:
            setup=torch.load(self.out/f'setup_seed{self.args.seed}.pt',weights_only=False)
            self.report['preflight']=preflight(setup,self.args.device,self.dtype)
            self.save()
        if not self.report['preflight']['passed']:
            raise RuntimeError('Derivative preflight failed; inspect report before a full sweep')
        if 'g_ref' not in self.report:
            self.report['g_ref']=float(obj.grad(obj.flat_params()).norm())
            if not self.report['g_ref']>0: raise ValueError('Initial gradient is zero')
            self.save()
        budgets=self.spec['budgets']
        plans=self.report['plans']
        if 'pilot' not in plans:
            values=[1.,100.] if self.args.smoke else [10.**q for q in range(-6,7,2)]
            plans['pilot']=[self.fixed(f'pilot_{i:02}',v) for i,v in enumerate(values)]
        if 'C_star' not in self.report:
            for attempt in range(5):
                self.run_group('pilot',plans['pilot'],budgets[0])
                ranked=self.ranked(plans['pilot'],budgets[0])
                ordered=sorted(plans['pilot'],key=lambda c:c['C'])
                best=ranked[0] if ranked else None
                if self.args.smoke or (best and best not in (ordered[0],ordered[-1])):
                    if not best: raise RuntimeError('All pilot candidates failed')
                    self.report['C_star']=best['C']
                    break
                if len(plans['pilot']) >= 11:
                    raise RuntimeError('Pilot did not bracket a successful optimum after four extensions; inspect report')
                edge=ordered[0]['C']/100 if best==ordered[0] else ordered[-1]['C']*100
                plans['pilot'].append(self.fixed(f'pilot_{len(plans["pilot"]):02}',edge))
                self.save()
            self.save()
        if self.args.pilot_only:
            raise PauseRun('Pilot complete; rerun with --resume without --pilot-only')
        if 'coarse' not in plans:
            cs=[self.report['C_star']*v for v in self.spec['factors']]
            candidates=[self.fixed(f'fixed_{i}',c) for i,c in enumerate(cs)]
            for c in cs:
                for ratio in self.spec['ratios']:
                    for alpha in self.spec['alphas']:
                        candidates.append(self.adaptive(f'adaptive_{len(candidates):03}',c,ratio,alpha))
            plans['coarse']=candidates if not self.args.smoke else [candidates[1],candidates[3],candidates[10],candidates[30]]
            self.save()
        self.run_group('coarse',plans['coarse'],budgets[0])
        promoted=self.select('promoted',plans['coarse'],budgets[0],12 if not self.args.smoke else 2,True)
        self.run_group('promotion',promoted,budgets[1])
        finalists=self.select('coarse_finalists',promoted,budgets[1],3 if not self.args.smoke else 1)
        self.run_group('coarse_final',finalists,budgets[2])
        # Carry a fixed-L control through the full budget even if it was pruned.
        fixed=self.ranked([c for c in plans['coarse'] if c['kind']=='fixed'],budgets[0])
        control=fixed[:1]
        if control: self.run_group('fixed_control',control,budgets[2])
        pool=list(finalists)+[c for c in control if c not in finalists]
        adaptive=self.ranked([c for c in finalists if c['kind']=='adaptive'],budgets[2])
        if adaptive and not self.args.smoke:
            winner=adaptive[0]
            boundary=(any(math.isclose(winner['C']/self.report['C_star'], x) for x in (0.1,10.)) or
                      winner['alpha'] in (0.5,6) or winner['r'] in (0.001,0.5))
            if boundary and 'refinement' not in plans:
                local=[]
                for scale in (1/math.sqrt(10),1.,math.sqrt(10)):
                    for ratio_scale in (1/3,1.,3.):
                        odds=winner['r']/(1-winner['r'])*ratio_scale
                        ratio=odds/(1+odds)
                        for delta in (-0.5,0.,0.5):
                            alpha=max(0.25,winner['alpha']+delta)
                            if scale==ratio_scale==1 and delta==0: continue
                            local.append(self.adaptive(f'refine_{len(local):02}',winner['C']*scale,ratio,alpha))
                plans['refinement']=local
                self.save()
            if plans.get('refinement'):
                self.run_group('refine_short',plans['refinement'],budgets[0])
                p=self.select('refine_promoted',plans['refinement'],budgets[0],6)
                self.run_group('refine_medium',p,budgets[1])
                p=self.select('refine_finalists',p,budgets[1],2)
                self.run_group('refine_final',p,budgets[2])
                pool += p
        final=self.select('finalists',pool,budgets[2],3 if not self.args.smoke else 1)
        validation=final+[c for c in control if c not in final]
        seeds=[self.args.seed,self.args.seed+1,self.args.seed+2] if not self.args.smoke else [self.args.seed,self.args.seed+1]
        for seed in seeds[1:]:
            self.run_group(f'confirmation_seed{seed}',validation,budgets[2],seed)
        ranking=[]
        for c in validation:
            scores=[self.score(c,budgets[2],seed) for seed in seeds]
            ranking.append(dict(candidate=c,seed_losses=scores,eligible=all(math.isfinite(x) for x in scores),
                                median_loss=statistics.median(scores) if all(math.isfinite(x) for x in scores) else None))
        ranking.sort(key=lambda x:x['median_loss'] if x['eligible'] else math.inf)
        self.report['ranking']=ranking
        self.report['winner']=next((r['candidate'] for r in ranking if r['eligible']),None)
        self.report['best_adaptive']=next((r['candidate'] for r in ranking if r['eligible'] and r['candidate']['kind']=='adaptive'),None)
        self.report['status']='completed' if self.report['winner'] else 'no_robust_winner'
        self.report['phase']='finished'
        self.report['active']=None
        self.save()

    @staticmethod
    def fixed(name,c):
        return dict(id=name,kind='fixed',C=c,r=1.,alpha=1.,L0=c,L1=0.)

    def adaptive(self,name,c,r,alpha):
        return dict(id=name,kind='adaptive',C=c,r=r,alpha=alpha,L0=c*r,
                    L1=c*(1-r)/self.report['g_ref']**alpha)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('runs/newton_tuning_m6'))
    p.add_argument('--adam-run',type=Path)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--dtype',choices=['float32','float64'],default='float32')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--pilot-only',action='store_true')
    p.add_argument('--stop-after',type=int,default=0)
    p.add_argument('--no-dashboard',action='store_true')
    args=p.parse_args()
    if args.seed<0 or args.stop_after<0: p.error('seed and stop-after must be nonnegative')
    if args.device=='cuda':
        if not torch.cuda.is_available(): p.error('CUDA unavailable; use --device cpu --smoke for testing')
        if str(torch.__version__)!='2.8.0+cu128' or torch.version.cuda!='12.8':
            p.error('Expected the pinned torch 2.8.0+cu128 / CUDA 12.8 environment')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'checkpoints').mkdir(exist_ok=True)
    with (args.out/'.lock').open('w') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: p.error('Another tuning process owns this output directory')
        suite=Suite(args)
        process=None
        if not args.no_dashboard:
            process=subprocess.Popen([sys.executable,str(ROOT/'tuning_dashboard.py'),str(args.out),'--watch'])
        print(f"Dashboard: {args.out.resolve()/'dashboard.html'}",flush=True)
        try:
            suite.execute()
        except (PauseRun,KeyboardInterrupt) as exc:
            suite.report['status']='paused'
            suite.report['message']=str(exc) or 'Interrupted; resume with --resume'
            print(suite.report['message'],flush=True)
        except Exception as exc:
            suite.report['status']='error'
            suite.report['error']=f'{type(exc).__name__}: {exc}'
            raise
        finally:
            suite.save()
            if process:
                process.terminate()
                process.wait(timeout=10)
                subprocess.run([sys.executable,str(ROOT/'tuning_dashboard.py'),str(args.out)],check=False)
        print(f"Status: {suite.report['status']}. Send {suite.report_path}",flush=True)


if __name__=='__main__':
    main()
