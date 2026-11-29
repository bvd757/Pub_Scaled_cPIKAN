"""Single-seed, center-out 7x7 exploration around an extended-search winner."""
import argparse
import json
from pathlib import Path
import sys
from compare_time import save
from tune_hessian_period import main as run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('runs/wide_g04'))
    p.add_argument('--seconds',type=float,default=300)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    d=json.loads(a.report.read_text())
    if d.get('status')!='completed' or not d.get('coefficient_winner'):p.error('Need completed extended tuning report')
    center=d['coefficient_winner']['config']
    protocol=d['stages']['confirmation']['protocol']
    if protocol['smoke'] and not a.smoke:p.error('Cannot use smoke report for full experiment')
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'period_report.json').exists() and not a.resume:p.error('Output exists; use --resume')
    pairs=sorted([(i,j) for i in range(-3,4) for j in range(-3,4)],key=lambda x:(max(abs(x[0]),abs(x[1])),abs(x[0])+abs(x[1]),x))
    if a.smoke:pairs=pairs[:3]
    configs={f'L0x1e{i:+d}_L1x1e{j:+d}':dict(center,L0=center['L0']*10**i,L1=center['L1']*10**j) for i,j in pairs}
    cfgpath=a.out/'wide_configs.json'
    if a.resume and json.loads(cfgpath.read_text())!=configs:p.error('Grid differs from saved run')
    save(cfgpath,configs)
    source=dict(status='completed',best_adaptive=dict(id='extended_winner',**center),protocol=dict(problem_M=6,dtype='float32',smoke=protocol['smoke'],hessian_period=center['hessian_period'],solver=dict(initial=center['cubic_iters'],maximum=center['cubic_iters_max'],rtol=center['subproblem_rtol'])))
    save(a.out/'selection_source.json',source)
    save(a.out/'extended_source.json',d)
    sys.argv=[sys.argv[0],'--report',str(a.out/'selection_source.json'),'--config-file',str(cfgpath),'--out',str(a.out),'--seconds',str(a.seconds),'--seeds',str(a.seed)]
    if a.resume:sys.argv+=['--resume']
    if a.smoke:sys.argv+=['--smoke','--device','cpu']
    run()
    result=json.loads((a.out/'period_report.json').read_text())
    if result['status']=='completed' and result.get('winner'):
        winner=configs[result['winner']]
        result['winning_config']=winner
        result['boundary_parameters']=[k for k in ['L0','L1'] if winner[k] in [min(c[k] for c in configs.values()),max(c[k] for c in configs.values())]]
        result['exploration_only']=True
        save(a.out/'period_report.json',result)

if __name__=='__main__':main()
