import unittest
from unittest.mock import patch
import torch
import lazy_newton_schedules as new
import lazy_newton as old

class Quadratic:
    dim=130
    def flat_params(self):return torch.ones(self.dim,dtype=torch.float64)
    def value(self,w):return .5*(w@w)
    def grad(self,w):return w.clone()
    def hvp(self,v,anchor):return v.clone()

class Tests(unittest.TestCase):
    def test_default_equivalence(self):
        obj=Quadratic();a=old.LazyCubicConfig(L0=10,L1=2);b=new.LazyCubicConfig(L0=10,L1=2)
        x=old.initial_state(obj,a);y=new.initial_state(obj,b)
        for _ in range(7):
            x,dx=old.lazy_cubic_step(obj,a,'gradient',x);y,dy=new.lazy_cubic_step(obj,b,'gradient',y)
            torch.testing.assert_close(x['w'],y['w'],rtol=0,atol=0)
            self.assertEqual(dx,dy)
    def test_explicit_retry_sequence(self):
        obj=Quadratic();cfg=new.LazyCubicConfig(L0=10,L1=2,cubic_iters_max=120,budgets=[20,40,60,80,120]);state=new.initial_state(obj,cfg)
        actual=new.solve_cubic_model_krylov;seen=[]
        def fake(matvec,g,reg,iters):
            seen.append(iters)
            return (torch.zeros_like(g),None,None) if iters<120 else actual(matvec,g,reg,iters)
        with patch.object(new,'solve_cubic_model_krylov',fake):new.lazy_cubic_step(obj,cfg,'gradient',state)
        self.assertEqual(seen,[20,40,60,80,120])
    def test_invalid_schedule(self):
        with self.assertRaises(ValueError):new.LazyCubicConfig(budgets=[20,10,60])

if __name__=='__main__':unittest.main()
