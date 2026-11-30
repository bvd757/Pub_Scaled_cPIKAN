"""Measured absolute floor, frozen within each lazy Hessian phase."""
from dataclasses import replace
import math
import torch
from lazy_newton_fp32_floor import LazyCubicConfig, SubproblemFailed, solve_cubic_model_krylov
from incremental_krylov import IncrementalKrylov

def core_step(obj, cfg, rule, state, solve):
    """Return (new state, diagnostics), or None at the gradient tolerance.

    State is not mutated, including on failure. All HVPs use the complete objective at the anchor. The diffusion
    adapter retains its derivative graph within a phase.
    The gradient at the endpoint is reused on the next call and checkpointed.
    """
    if rule not in ("fixed", "gradient"):
        raise ValueError(f"unknown regularization rule: {rule}")
    w, g, step = state["w"], state["grad"], state["step"]
    gnorm = float(g.norm())
    if gnorm <= cfg.grad_tol:
        return None
    age = step % cfg.hessian_period
    anchor = w.clone() if age == 0 else state["anchor"]
    local_L = cfg.local_L(gnorm)
    reg = 6.0 * cfg.hessian_period * (state["fixed_L"] if rule == "fixed" else local_L)
    if not math.isfinite(reg) or reg <= 0:
        raise ValueError("nonpositive or nonfinite cubic coefficient")
    calls = 0

    def matvec(v):
        nonlocal calls
        calls += 1
        return obj.hvp(v, anchor)

    budget = min(cfg.cubic_iters, obj.dim)
    maximum = min(cfg.cubic_iters_max, obj.dim)
    while True:
        s, _, _ = solve(budget)
        # Check with an actual HVP, independently of the Lanczos reconstruction.
        bs = matvec(s)
        length = float(s.norm())
        residual = float((g + bs + (reg / 2.0) * length * s).norm())
        predicted = -(float(g @ s) + .5 * float(s @ bs) + reg / 6.0 * length**3)
        diagnostics = {
            "step": step + 1, "loss_before": state["loss"], "grad_norm_before": gnorm,
            "regularization": reg, "local_L": local_L, "fixed_L": state["fixed_L"],
            "hessian_age": age, "hessian_step": step - age, "step_norm": length,
            "predicted_decrease": predicted, "subproblem_residual": residual,
            "subproblem_relative_residual": residual / gnorm,
            "effective_relative_tolerance": cfg.subproblem_rtol * min(1.0, length),
            "absolute_tolerance": cfg.absolute_tolerance,
            "relative_bound_absolute": cfg.subproblem_rtol * min(1.0, length) * gnorm,
            "accepted_via_absolute": residual > cfg.subproblem_rtol * min(1.0, length) * gnorm,
            "krylov_budget": budget, "hvp_calls": calls,
        }
        finite = all(math.isfinite(v) for v in (length, residual, predicted))
        if finite and predicted > 0 and residual <= max(cfg.absolute_tolerance, cfg.subproblem_rtol * min(1.0, length) * gnorm):
            break
        if not finite or budget == maximum:
            raise SubproblemFailed(diagnostics)
        # A larger Krylov space is rebuilt; calls from ALL attempts are counted.
        del s, bs
        budget = min(2 * budget, maximum)

    w_next = (w + s).detach()
    if torch.equal(w_next, w):
        raise FloatingPointError("the step is below parameter precision")
    loss_next = float(obj.value(w_next))
    grad_next = obj.grad(w_next)
    if not math.isfinite(loss_next) or not bool(torch.isfinite(grad_next).all()):
        raise FloatingPointError("nonfinite endpoint objective or gradient")
    diagnostics.update(train_loss=loss_next, grad_norm=float(grad_next.norm()),
                       actual_decrease=state["loss"] - loss_next,
                       total_hvp_calls=state["total_hvp_calls"] + calls)
    new_state = {"step": step + 1, "w": w_next, "grad": grad_next, "loss": loss_next,
                 "anchor": anchor, "fixed_L": state["fixed_L"],
                 "total_hvp_calls": state["total_hvp_calls"] + calls}
    return new_state, diagnostics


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
    try:
        if cache_valid:
            result=perform(epsilon,528)
        else:
            try:result=perform(0.,60)
            except SubproblemFailed:
                # Calibrate once per Hessian phase, only after the strict attempt fails.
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
                epsilon=2*estimate
                calibration={'phase':phase,'step':state['step'],'estimate':estimate,'epsilon':epsilon,'split_samples':samples,'q90':q90,'linearity_defect':linear,'reconstruction_defect':reconstruction,'hvp_calls':17}
                result=perform(epsilon,528)
    except SubproblemFailed as exc:
        exc.diagnostics.update(hvp_calls=calls,attempts=attempts,calibration=calibration,phase_floor=epsilon)
        raise
    next_state,diag=result
    next_state['calibration_seed']=state.get('calibration_seed',0)
    if cache_valid or calibration is not None:next_state.update(floor_phase=phase,phase_floor=epsilon)
    next_state['total_hvp_calls']=state['total_hvp_calls']+calls
    diag.update(hvp_calls=calls,total_hvp_calls=next_state['total_hvp_calls'],attempts=attempts,calibration=calibration,phase_floor=epsilon,mode=mode)
    return next_state,diag
