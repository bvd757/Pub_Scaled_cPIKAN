"""Incremental counterpart of the existing Lanczos solver; same projected solve."""
import torch
class IncrementalKrylov:
    def __init__(self, matvec, g, reg):
        self.matvec,self.g,self.reg=matvec,g,reg
        self.n=g.numel();self.gnorm=float(g.norm())
        self.Q=torch.empty(self.n+1,self.n,device=g.device,dtype=g.dtype)
        self.alpha=torch.zeros(self.n,dtype=torch.float64)
        self.beta=torch.zeros(self.n,dtype=torch.float64)
        self.Q[0]=g/self.gnorm
        self.built=0;self.stopped=False;self.products=[]
    def solve(self,iters,trace=None):
        g,reg,gnorm,n=self.g,self.reg,self.gnorm,self.n
        Q,alpha,beta=self.Q,self.alpha,self.beta
        k=min(iters,n)
        while self.built<k and not self.stopped:
            j=self.built
            w=self.matvec(Q[j]);self.products.append(w.clone())
            alpha[j]=float(Q[j]@w)
            w=w-(Q[:j+1].T@(Q[:j+1]@w))
            w=w-(Q[:j+1].T@(Q[:j+1]@w))
            b=float(w.norm());beta[j]=b;self.built+=1
            if b<=1e-8*max(1.0,float(alpha.abs().max())):self.stopped=True
            else:Q[j+1]=w/b
        m=min(k,self.built)
        has_tail=not self.stopped or m<self.built
        sampled_products=self.products[:m]
        T=torch.diag(alpha[:m])+torch.diag(beta[:m-1],1)+torch.diag(beta[:m-1],-1)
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
