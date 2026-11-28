"""Small CPU checks; no full training runs."""
import sys
from pathlib import Path
import tempfile
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Scaled_cPIKAN_Diff'))
from diffusion_objective import DiffusionObjective, make_setup, preflight
from lazy_newton import LazyCubicConfig, initial_state, lazy_cubic_step, solve_cubic_model_krylov


class NewtonChecks(unittest.TestCase):
    def test_derivatives_and_authors_objective(self):
        result=preflight(make_setup(0,True),'cpu',torch.float32)
        self.assertTrue(result['passed'],result)
        self.assertLess(result['authors_loss_relative_error'],1e-10)

    def test_lanczos_breakdown(self):
        g=torch.tensor([1.,0.,0.],dtype=torch.float64)
        s,predicted,residual=solve_cubic_model_krylov(lambda v:2*v,g,30.,1)
        self.assertTrue(torch.isfinite(s).all())
        self.assertGreater(predicted,0.)
        self.assertLess(residual,1e-8)
        self.assertLess(float((g+2*s+15*s.norm()*s).norm()),1e-8)

    def test_resume_across_hessian_phase(self):
        setup=make_setup(0,True)
        cfg=LazyCubicConfig(L0=100.,L1=0.)
        obj=DiffusionObjective(setup)
        state=initial_state(obj,cfg)
        expected=[]
        for _ in range(7):
            state,diag=lazy_cubic_step(obj,cfg,'gradient',state)
            expected.append(state)
        obj.clear_hessian()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint.pt'
            torch.save(expected[2],path)
            resumed=torch.load(path,weights_only=False)
        new_obj=DiffusionObjective(setup)
        for index in range(3,7):
            resumed,diag=lazy_cubic_step(new_obj,cfg,'gradient',resumed)
            torch.testing.assert_close(resumed['w'],expected[index]['w'],rtol=0,atol=0)
            torch.testing.assert_close(resumed['anchor'],expected[index]['anchor'],rtol=0,atol=0)
            self.assertEqual(resumed['total_hvp_calls'],expected[index]['total_hvp_calls'])
            self.assertEqual(diag['hessian_age'],index%5)
        new_obj.clear_hessian()


if __name__=='__main__': unittest.main()
