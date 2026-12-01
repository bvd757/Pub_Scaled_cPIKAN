"""Bounded recovery control flow tests; no GPU or training required."""
from unittest.mock import patch
import torch
import trial011_recovery_solver as solver
from lazy_newton_fp32_floor import LazyCubicConfig, SubproblemFailed

def main():
    cfg=LazyCubicConfig(L0=1,L1=1,cubic_iters_max=528)
    state=dict(step=11,w=torch.ones(2),grad=torch.ones(2),anchor=torch.ones(2),loss=1.,fixed_L=1.,total_hvp_calls=0,floor_phase=10,phase_floor=1e-8)
    class Objective:
        dim=2
        def hvp(self,v,anchor):return v*2 + 1e-6
    class Engine:
        def __init__(self,*args):pass
        def solve(self,n,trace):
            s=torch.tensor([.1,.2]);trace.update(sampled_Hs=2*s,reconstructed_Hs=2*s)
            return s,1.,0.
    calls=[]
    def core(obj,cfg,rule,state,solve):
        calls.append(cfg.absolute_tolerance)
        if len(calls)==1:raise SubproblemFailed({'step':12,'subproblem_relative_residual':1.,'krylov_budget':528})
        return dict(state,step=12),{}
    with patch.object(solver,'IncrementalKrylov',Engine),patch.object(solver,'core_step',core):
        new,diag=solver.adaptive_step(Objective(),cfg,state,'incremental')
    assert new['floor_remeasured_phase']==10
    assert new['phase_floor']>state['phase_floor']
    assert diag['calibration']['reason']=='cached_floor_failure'
    assert len(calls)==2 and 'floor_remeasured_phase' not in state
    # A second failure in the same phase must not measure or retry again.
    calls.clear()
    with patch.object(solver,'IncrementalKrylov',Engine),patch.object(solver,'core_step',core):
        try:solver.adaptive_step(Objective(),cfg,new,'incremental')
        except SubproblemFailed as exc:assert exc.diagnostics['calibration'] is None
        else:raise AssertionError('Repeated recovery accepted')
    assert len(calls)==1
    # Phase marker survives serialization, but expires at the next Hessian phase.
    import io
    buf=io.BytesIO();torch.save(new,buf);buf.seek(0)
    assert torch.load(buf,weights_only=True)['floor_remeasured_phase']==10
    calls.clear()
    next_phase=dict(new,step=15)
    with patch.object(solver,'IncrementalKrylov',Engine),patch.object(solver,'core_step',core):
        advanced,diag=solver.adaptive_step(Objective(),cfg,next_phase,'incremental')
    assert diag['calibration']['reason']=='initial_phase_floor'
    # Mock core copies keys; production core creates a clean state.
    assert advanced['floor_phase']==15 and len(calls)==2
    print('PASS: measured recovery, one retry per phase, immutable input, checkpoint marker, next phase calibration')
if __name__=='__main__':main()
