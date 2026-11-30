from __future__ import annotations

"""Controlled comparison of fixed and gradient-dependent lazy cubic steps.

Both rules use the model g·s + s·B·s/2 + M||s||³/6, with the SAME stale
Hessian and inexact Krylov solver. M = 6m L, where L is either fixed or
L0 + L1||g||^alpha. There is no line search, clipping, regularization floor, or
silent acceptance of an unconverged subproblem. Function increases are
recorded: a lazy phase need not decrease the objective at every step.

The residual test controls first-order stationarity of the cubic model;
it does not certify a global minimizer or positive semidefiniteness in
directions outside the Krylov space. Empirical L0/L1 are not certificates.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from typing import Protocol


class BaseObjective(Protocol):
    dim: int
    def flat_params(self) -> Tensor: ...
    def value(self, w: Tensor) -> Tensor: ...
    def grad(self, w: Tensor) -> Tensor: ...
    def hvp(self, v: Tensor, anchor: Tensor) -> Tensor: ...



@dataclass(frozen=True)
class LazyCubicConfig:
    hessian_period: int = 5
    L0: float = 0.0
    L1: float = 558.0
    fixed_L: float | None = None  # None: match L0 + L1||g(w0)||^alpha once.
    cubic_iters: int = 20
    cubic_iters_max: int = 60
    absolute_tolerance: float = 0.0
    subproblem_rtol: float = 1e-2
    grad_tol: float = 1e-6
    alpha: float = 1.0

    def __post_init__(self):
        if not math.isfinite(self.absolute_tolerance) or self.absolute_tolerance < 0:
            raise ValueError("Invalid absolute tolerance")
        for key in ("hessian_period", "cubic_iters", "cubic_iters_max"):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.cubic_iters_max < self.cubic_iters:
            raise ValueError("cubic_iters_max must be >= cubic_iters")
        if any(not math.isfinite(x) or x < 0 for x in (self.L0, self.L1, self.grad_tol)):
            raise ValueError("L0, L1 and grad_tol must be finite and nonnegative")
        if self.L0 == self.L1 == 0:
            raise ValueError("at least one of L0 and L1 must be positive")
        if not math.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        if not 0 < self.subproblem_rtol < 1:
            raise ValueError("subproblem_rtol must be between zero and one")
        if self.fixed_L is not None and (not math.isfinite(self.fixed_L) or self.fixed_L <= 0):
            raise ValueError("fixed_L must be positive and finite, or null")

    def local_L(self, grad_norm: float) -> float:
        """Empirical scale L0 + L1*||g||^alpha, not a smoothness certificate.

        alpha=0 gives the constant L0 + L1, including at zero gradient.
        """
        if not math.isfinite(grad_norm) or grad_norm < 0:
            raise ValueError("gradient norm must be finite and nonnegative")
        try:
            value = self.L0 + self.L1 * grad_norm**self.alpha if self.L1 else self.L0
        except OverflowError as exc:
            raise ValueError("nonfinite gradient-dependent L") from exc
        if not math.isfinite(value):
            raise ValueError("nonfinite gradient-dependent L")
        return value


class SubproblemFailed(RuntimeError):
    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        super().__init__(
            f"cubic subproblem failed at step {diagnostics['step']}: "
            f"relative residual={diagnostics['subproblem_relative_residual']:.3g}, "
            f"Krylov budget={diagnostics['krylov_budget']}"
        )


def initial_state(obj: BaseObjective, cfg: LazyCubicConfig, *, w=None, grad=None, loss=None):
    w = obj.flat_params() if w is None else w.detach().clone()
    grad = obj.grad(w) if grad is None else grad.detach().clone()
    loss = float(obj.value(w)) if loss is None else float(loss)
    if not math.isfinite(loss) or not bool(torch.isfinite(grad).all()):
        raise ValueError("nonfinite initial objective or gradient")
    fixed_L = cfg.fixed_L
    if fixed_L is None:
        fixed_L = cfg.local_L(float(grad.norm()))
    return {"step": 0, "w": w, "grad": grad, "loss": loss,
            "anchor": w.clone(), "fixed_L": fixed_L, "total_hvp_calls": 0}


def lazy_cubic_step(obj: BaseObjective, cfg: LazyCubicConfig, rule: str, state: dict):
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
        s, _, _ = solve_cubic_model_krylov(matvec, g, reg, budget)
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


def solve_cubic_model_krylov(
    matvec, g: Tensor, reg: float, iters: int, trace: dict | None = None
) -> tuple[Tensor, float, float]:
    """Минимум кубической модели в подпространстве Крылова `K_k(B, g)`.

    Те же `iters` произведений `B·v`, что у градиентного спуска, но модель
    минимизируется в `K_k` ТОЧНО (Cartis, Gould, Toint, 2011, §6.2). Спуск
    из нуля с шагом `1/‖B‖` за `k` итераций тоже не выходит из `K_k`, поэтому
    значение модели здесь не хуже его, и на плохо обусловленном `B` разница
    в порядки: спуск за 20 итераций сдвигает точку не дальше `20‖g‖/‖B‖`, в
    какой бы регуляризации ни был, и метод вырождается в градиентный с
    крошечным шагом — так вышло на LSTM и ResNet.

    Ланцош с полной переортогонализацией строит `Q` и тридиагональную `T`;
    в базисе `Q` модель — `‖g‖y₁ + ½yᵀTy + (reg/6)‖y‖³`, и её минимум даёт
    секулярное уравнение: `y(λ) = −(T + λI)⁻¹‖g‖e₁` при `λ = reg‖y‖/2`,
    `λ ≥ max(0, −λmin(T))`. Корень ищется бисекцией по `λ`, где `‖y(λ)‖`
    монотонно убывает. `B·s` восстанавливается по соотношению Ланцоша
    `B·Q = Q·T + β_k q_{k+1} e_kᵀ`, лишнего умножения нет.

    Возвращает то же, что `solve_cubic_model`: шаг, предсказанное убывание и
    невязку градиента модели в найденной точке.
    """
    gnorm = float(g.norm())
    if gnorm == 0.0 or iters <= 0:
        return torch.zeros_like(g), 0.0, gnorm
    n = g.numel()
    k = min(iters, n)
    Q = torch.empty(k + 1, n, device=g.device, dtype=g.dtype)
    alpha = torch.zeros(k, dtype=torch.float64)
    beta = torch.zeros(k, dtype=torch.float64)
    Q[0] = g / gnorm
    m = k
    has_tail = False
    sampled_products = [] if trace is not None else None
    for j in range(k):
        w = matvec(Q[j])
        if trace is not None: sampled_products.append(w.clone())
        alpha[j] = float(Q[j] @ w)
        w = w - (Q[: j + 1].T @ (Q[: j + 1] @ w))
        w = w - (Q[: j + 1].T @ (Q[: j + 1] @ w))
        b = float(w.norm())
        beta[j] = b
        if b <= 1e-8 * max(1.0, float(alpha.abs().max())):
            m = j + 1
            break
        Q[j + 1] = w / b
        has_tail = j == k - 1
    T = torch.diag(alpha[:m]) + torch.diag(beta[: m - 1], 1) + torch.diag(beta[: m - 1], -1)
    evals, evecs = torch.linalg.eigh(T)
    c = evecs[0] * gnorm  # ‖g‖e₁ в собственном базисе T

    def y_norm(lam: float) -> float:
        return float((c / (evals + lam)).norm())

    lo = max(0.0, -float(evals[0]))
    if reg <= 0.0:
        lam = lo + 1e-12 * max(1.0, abs(lo))
    else:
        lam = lo
        if lo > 0.0 or y_norm(lo + 1e-12 * max(1.0, lo)) * reg / 2.0 > lo:
            eps = 1e-10 * max(1.0, lo)
            a, b = lo + eps, max(lo + eps, 1.0)
            while y_norm(b) * reg / 2.0 > b:
                b *= 2.0
            for _ in range(200):
                mid = 0.5 * (a + b)
                if y_norm(mid) * reg / 2.0 > mid:
                    a = mid
                else:
                    b = mid
                if b - a <= 1e-12 * max(1.0, b):
                    break
            lam = 0.5 * (a + b)
    y = -(evecs @ (c / (evals + lam)))
    s = Q[:m].T @ y.to(device=g.device, dtype=g.dtype)
    r = float(y.norm())
    Ty = T @ y
    bs = Q[:m].T @ Ty.to(device=g.device, dtype=g.dtype)
    if m == k and m < n and has_tail:
        bs = bs + float(beta[m - 1] * y[m - 1]) * Q[m]
    if trace is not None:
        trace["reconstructed_Hs"] = bs.detach()
        trace["sampled_Hs"] = torch.stack(sampled_products, dim=1) @ y.to(device=g.device, dtype=g.dtype)
        trace["actual_dimension"] = m
    decrease = -(float((g * s).sum()) + 0.5 * float((bs * s).sum()) + reg / 6.0 * r**3)
    residual = float((g + bs + (reg / 2.0) * r * s).norm())
    return s, decrease, residual
