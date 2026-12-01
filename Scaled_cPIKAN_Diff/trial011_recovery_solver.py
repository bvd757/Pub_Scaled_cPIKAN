"""Measured FP32 floor with at most one cached-floor recovery per Hessian phase."""
from dataclasses import replace
import math
import torch
from lazy_newton_fp32_floor import LazyCubicConfig, SubproblemFailed, solve_cubic_model_krylov
from incremental_krylov import IncrementalKrylov

from trial011_adaptive_solver import core_step

def adaptive_step(obj,cfg,state,mode='rebuild'):
    if mode not in ['rebuild','incremental']:raise ValueError(mode)
    g=state['grad'];gnorm=float(g.norm())
    if gnorm<=cfg.grad_tol:return None
    phase=state['step']-state['step']%cfg.hessian_period
    anchor=state['w'] if state['step']==phase else state['anchor']
    reg=6*cfg.hessian_period*cfg.local_L(gnorm)
    cache_valid=state.get('floor_phase')==phase
    epsilon=state.get('phase_floor',0.) if cache_valid else 0.
    calibration=None;calls=0;attempts=[];last={}
    def hvp(v):
        nonlocal calls
        calls+=1;return obj.hvp(v,anchor)
    class Counted:
        def __getattr__(self,key):return getattr(obj,key)
        def hvp(self,v,ignored_anchor):return hvp(v)
    counted=Counted();engine=IncrementalKrylov(hvp,g,reg) if mode=='incremental' else None
    def solve(n):
        trace={}
        result=engine.solve(n,trace) if engine else solve_cubic_model_krylov(hvp,g,reg,n,trace)
        last.update(s=result[0],trace=trace)
        attempts.append(n)
        return result
    def perform(eps,maximum):
        return core_step(counted,replace(cfg,absolute_tolerance=eps,cubic_iters_max=maximum),'gradient',state,solve)
    remeasured=state.get('floor_remeasured_phase')==phase
    def calibrate(reason):
        nonlocal epsilon,calibration
        # Always measure the same 60-direction candidate; reuse the existing basis.
        solve(min(60,obj.dim))
        s=last['s'];trace=last['trace'];bs=hvp(s)
        linear=float((bs-trace['sampled_Hs']).norm())
        reconstruction=float((trace['sampled_Hs']-trace['reconstructed_Hs']).norm())
        rng=torch.Generator(device='cpu').manual_seed(4100+int(state.get('calibration_seed',0))*100000+phase)
        samples=[]
        for _ in range(8):
            z=torch.randn(s.shape,generator=rng,dtype=s.dtype).to(s.device);z*=s.norm()/z.norm()
            samples.append(float((bs-hvp(.5*s+z)-hvp(.5*s-z)).norm()))
        q90=float(torch.quantile(torch.tensor(samples),.9))
        estimate=max(q90,linear+reconstruction)
        if not math.isfinite(estimate) or estimate<=0:raise FloatingPointError('Invalid FP32 consistency estimate')
        previous=epsilon;epsilon=max(epsilon,2*estimate)
        calibration={'phase':phase,'step':state['step'],'reason':reason,'previous_epsilon':previous,'estimate':estimate,'epsilon':epsilon,'split_samples':samples,'q90':q90,'linearity_defect':linear,'reconstruction_defect':reconstruction,'hvp_calls':17,'candidate_budget':min(60,obj.dim)}
    try:
        if cache_valid:
            try:result=perform(epsilon,528)
            except SubproblemFailed as original_failure:
                if remeasured:raise
                calibrate('cached_floor_failure');remeasured=True
                calibration['original_failure']=dict(original_failure.diagnostics)
                result=perform(epsilon,528)
        else:
            try:result=perform(0.,60)
            except SubproblemFailed:
                calibrate('initial_phase_floor')
                result=perform(epsilon,528)
    except SubproblemFailed as exc:
        exc.diagnostics.update(hvp_calls=calls,attempts=attempts,calibration=calibration,phase_floor=epsilon)
        raise
    next_state,diag=result
    next_state['calibration_seed']=state.get('calibration_seed',0)
    if remeasured:next_state['floor_remeasured_phase']=phase
    if cache_valid or calibration is not None:next_state.update(floor_phase=phase,phase_floor=epsilon)
    next_state['total_hvp_calls']=state['total_hvp_calls']+calls
    diag.update(hvp_calls=calls,total_hvp_calls=next_state['total_hvp_calls'],attempts=attempts,calibration=calibration,phase_floor=epsilon,mode=mode)
    return next_state,diag
