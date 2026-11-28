"""Bounded extended coefficient search, then a solver/period diagnostic."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time
from compare_time import save
from lazy_newton import LazyCubicConfig
from tune_hessian_period import render


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('runs/extended_tuning'))
    p.add_argument('--resume',action='store_true')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(a.out/'.suite.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:p.error('Suite already running')
    path=a.out/'period_report.json'
    if path.exists() and not a.resume:p.error('Output exists: use --resume')
    source=json.loads(a.report.read_text())
    if source.get('status')!='completed':p.error('Need completed original tuning report')
    c=source['best_adaptive'];m=source['protocol']['hessian_period'];solver=source['protocol']['solver']
    base=asdict(LazyCubicConfig(L0=c['L0'],L1=c['L1'],alpha=c['alpha'],hessian_period=m,cubic_iters=solver['initial'],cubic_iters_max=solver['maximum'],subproblem_rtol=solver['rtol']))
    if a.resume:
        d=json.loads(path.read_text())
        if d['base']!=base or d['smoke']!=a.smoke:p.error('Resume configuration mismatch')
    else:
        d=dict(status='running',started_unix=time.time(),base=base,smoke=a.smoke,configs={},runs=[],stages={},plans={},selection='Median final training loss; all required seeds must succeed')
        save(a.out/'tuning_source.json',source)
    d['status']='running';d.pop('stopped_unix',None)
    child=None
    def stage(name,configs,seconds,seeds):
        nonlocal child
        plan=dict(configs=configs,seconds=seconds,seeds=seeds)
        if name in d['plans'] and d['plans'][name]!=plan:raise ValueError('Stage plan changed')
        d['plans'][name]=plan;save(path,d)
        folder=a.out/name;folder.mkdir(exist_ok=True)
        cfgfile=folder/'configs.json';save(cfgfile,configs)
        child_report=folder/'period_report.json'
        def collect():
            if not child_report.exists():return
            report=json.loads(child_report.read_text());d['stages'][name]=report
            d['configs']={};d['runs']=[]
            for stage_name,r in [(name,report)]:
                for key,cfg in r['configs'].items():d['configs'][stage_name+'/'+key]=cfg
                for run in r['runs']:d['runs'].append(dict(run,name=stage_name+'/'+run['name']))
            d['phase']=name;save(path,d);render(a.out)
        if child_report.exists() and json.loads(child_report.read_text())['status']=='completed':
            collect();return d['stages'][name]
        cmd=[sys.executable,str(Path(__file__).with_name('tune_hessian_period.py')),'--report',str(a.out/'tuning_source.json'),'--out',str(folder),'--config-file',str(cfgfile),'--seconds',str(seconds),'--seeds',*[str(s) for s in seeds]]
        if a.smoke:cmd+=['--device','cpu','--smoke']
        if child_report.exists():cmd+=['--resume']
        child=subprocess.Popen(cmd)
        while child.poll() is None:
            time.sleep(2 if a.smoke else 10);collect()
        collect()
        if child.returncode or d['stages'][name]['status']!='completed':raise RuntimeError(f'Stage {name} did not complete; resume after inspecting its report')
        child=None;return d['stages'][name]
    def ranked(report):
        return [r['name'] for r in report['ranking'] if r['eligible']]
    try:
        factors=[.1,10**-.5,1.,10**.5,10.]
        grid={f'g{i}{j}':dict(base,L0=base['L0']*f,L1=base['L1']*g) for i,f in enumerate(factors) for j,g in enumerate(factors)}
        if a.smoke:grid={k:grid[k] for k in ['g22','g00']}
        short=1 if a.smoke else 300;long=2 if a.smoke else 900
        coarse=stage('coarse',grid,short,[0]);pool=dict(grid)
        winners=ranked(coarse)
        if not winners:raise RuntimeError('No successful coarse candidate')
        best=grid[winners[0]]
        edge=any(best[k] in [min(v[k] for v in grid.values()),max(v[k] for v in grid.values())] for k in ['L0','L1'])
        if edge and not a.smoke:
            extra={}
            for i,f in enumerate([10**-.5,1.,10**.5]):
                for j,g in enumerate([10**-.5,1.,10**.5]):
                    cfg=dict(best,L0=best['L0']*f,L1=best['L1']*g)
                    if any(all(abs(cfg[k]/v[k]-1)<1e-8 for k in ['L0','L1']) for v in grid.values()):continue
                    extra[f'e{i}{j}']=cfg
            if extra:
                extended=stage('boundary_extension',extra,short,[0]);pool.update(extra)
                winners+=ranked(extended)
        scores={r['name']:r['history'][-1]['loss'] for name,rep in d['stages'].items() if name in ['coarse','boundary_extension'] for r in rep['runs'] if r['status']=='completed'}
        selected=[key for key in sorted(winners,key=lambda key:scores[key]) if pool[key]!=base][:(1 if a.smoke else 5)]
        finalists={key:pool[key] for key in selected};finalists['baseline']=base
        confirmed=stage('confirmation',finalists,long,[0,1] if a.smoke else [0,1,2])
        order=ranked(confirmed)
        if not order:raise RuntimeError('No robust finalist')
        winner=finalists[order[0]];d['coefficient_winner']=dict(name=order[0],config=winner)
        d['boundary_unresolved']=any(winner[k]<=min(v[k] for v in pool.values()) or winner[k]>=max(v[k] for v in pool.values()) for k in ['L0','L1'])
        probes={f'm{period}_k10':dict(winner,hessian_period=period,L0=winner['L0']*winner['hessian_period']/period,L1=winner['L1']*winner['hessian_period']/period,cubic_iters=10) for period in [1,2,5,10]}
        stage('solver_probe',probes,short,[0])
        d['status']='completed'
    except KeyboardInterrupt:d['status']='paused'
    except Exception as exc:d.update(status='error',error=str(exc));raise
    finally:
        if child and child.poll() is None:
            import signal
            child.send_signal(signal.SIGINT);child.wait()
        d['stopped_unix']=time.time();save(path,d);render(a.out)

if __name__=='__main__':main()
