import torch
from trajectory101 import dense
class Quartic:
    def loss(self,w):return (w**4).sum()/4
w=torch.tensor([.3,-.7,1.2],dtype=torch.float64);v=torch.tensor([1.,2.,3.],dtype=torch.float64);v/=v.norm()
H,_=dense(Quartic(),w);T,_=dense(Quartic(),w,v)
assert torch.allclose(H,torch.diag(3*w*w),atol=1e-12)
assert torch.allclose(T,torch.diag(6*w*v),atol=1e-12)
print('PASS: full Hessian and directional third derivative match analytic quartic')
