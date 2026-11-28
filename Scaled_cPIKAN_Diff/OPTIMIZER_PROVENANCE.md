# Optimizer source

Extracted from mojaevr/l0l1-hessian, branch boris-adaptive-newton-code-only,
commit cea32d6. Only LazyCubicConfig/step/state and the Krylov subproblem solver
are included. No dependency on that repository at runtime.

One correction: do not use the uninitialized final Lanczos vector on breakdown.
The cubic coefficient remains 6*m*(L0 + L1*||g||**alpha), with no line search.
The residual test establishes stationarity, not global optimality of the cubic
subproblem outside the explored Krylov space.

trajectory.py: SHA256 48c9c5009a6497f9941a4d14a3e82d5ea7662a7cfb30dbcf21f280119aab12fa
lazy_cubic.py: SHA256 9eeb10d4888d97619509673e20d06ac01772b81347126ae1cfd398f2fffb9224
