import sys,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from diffusion_objective import make_setup,DiffusionObjective
from lazy_newton_fp32_floor import LazyCubicConfig,solve_cubic_model_krylov
from incremental_krylov import IncrementalKrylov
from trial011_adaptive_solver import adaptive_step

torch.set_num_threads(1)
# Independent symmetric matrix: exact agreement at common nested dimensions,
# and each matrix-vector product used only once by the incremental basis.
gen=torch.Generator().manual_seed(7);A=torch.randn(90,90,generator=gen,dtype=torch.float64);A=(A+A.T)/2;g=torch.randn(90,generator=gen,dtype=torch.float64);calls=[0]
def mv(v):calls[0]+=1;return A@v
engine=IncrementalKrylov(mv,g,20.)
for j in [20,40,60,90]:
 a=engine.solve(j)[0];b=solve_cubic_model_krylov(lambda v:A@v,g,20.,j)[0]
 assert torch.allclose(a,b,rtol=1e-10,atol=1e-12),(j,float((a-b).norm()))
assert calls[0]<=90
assert float((g+A@a+10*a.norm()*a).norm()/g.norm())<1e-8
print('PASS: nested solves match old implementation, full-space stationary point, no repeated basis HVPs',flush=True)
# Real failed checkpoint: exercise calibration, cached phase floor, then reset.
import argparse
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);args=p.parse_args()
x=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
cfg=LazyCubicConfig(**x['run']['config']);setup=make_setup(0)
results=[]
for mode in ['rebuild','incremental']:
 obj=DiffusionObjective(setup);state=x['state'];records=[]
 for i in range(6):
  state,diag=adaptive_step(obj,cfg,state,mode);records.append(diag)
  assert diag['subproblem_residual']<=max(diag['absolute_tolerance'],diag['relative_bound_absolute'])
  assert diag['predicted_decrease']>0
  if state['step']==206:
   assert diag['hessian_age']==0
   # Old phase's floor is not used in the new phase's strict first attempt.
   if diag['calibration'] is None:assert diag['absolute_tolerance']==0
 assert records[0]['calibration'] is not None
 assert all(r['calibration'] is None for r in records[1:4])
 assert all(r['absolute_tolerance']==records[0]['absolute_tolerance'] for r in records[:4])
 print(mode,'hvp',sum(r['hvp_calls'] for r in records),'loss',state['loss'],flush=True)
 results.append((state,records));obj.clear_hessian()
assert torch.allclose(results[0][0]['w'],results[1][0]['w'],rtol=2e-4,atol=2e-6)
assert sum(r['hvp_calls'] for r in results[1][1])<sum(r['hvp_calls'] for r in results[0][1])
print('PASS: real checkpoint calibration, frozen per-phase floor, reset, and incremental HVP savings',flush=True)
