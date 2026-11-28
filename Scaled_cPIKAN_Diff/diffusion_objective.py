"""Fixed full-batch PINN objective and derivatives in a flat parameter vector."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch.func import functional_call

from run_diffusion_adam import tensors, validation_grid, loss_terms
from VS_ChebKAN import ChebKAN_Network


def digest(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def make_setup(seed, smoke=False):
    # Same RNG ordering as run_diffusion_adam: initialize model, then sample data.
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = ChebKAN_Network([2, 8, 8, 1], 5, 6.0, 0.1)
    train = tensors(6, torch.device('cpu'))
    if smoke:
        train = tuple(t[:16].clone() for t in train)
    w = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
    return {'w': w, 'train': train, 'seed': seed,
            'weights_sha256': digest([w]), 'data_sha256': digest(train)}


class DiffusionObjective:
    def __init__(self, setup, device='cpu', dtype=torch.float32):
        self.device, self.dtype = torch.device(device), dtype
        self.model = ChebKAN_Network([2, 8, 8, 1], 5, 6.0, 0.1).to(device=device, dtype=dtype)
        self.spec = [(name, p.shape, p.numel()) for name, p in self.model.named_parameters()]
        self.initial = setup['w'].to(device=device, dtype=dtype)
        self.train = tuple(t.to(device=device, dtype=dtype) for t in setup['train'])
        self.dim = self.initial.numel()
        self.grid, self.exact = (t.to(dtype=dtype) for t in validation_grid(6, self.device))
        self.clear_hessian()

    def params(self, w):
        result, offset = {}, 0
        for name, shape, size in self.spec:
            result[name] = w[offset:offset + size].view(shape)
            offset += size
        return result

    def forward(self, w, x):
        return functional_call(self.model, self.params(w), (x,))

    def loss(self, w):
        x, x0, u0, xb, ub = self.train
        u, inputs = self.forward(w, x)
        du = torch.autograd.grad(u.sum(), inputs, create_graph=True)[0]
        uxx = torch.autograd.grad(du[:, :1].sum(), inputs, create_graph=True)[0][:, :1]
        residual = du[:, 1:2] - (0.1 / 36.0) * uxx
        initial = self.forward(w, x0)[0] - u0
        boundary = self.forward(w, xb)[0] - ub
        return 0.01 * residual.square().mean() + initial.square().mean() + boundary.square().mean()

    def flat_params(self):
        return self.initial.clone()

    def value(self, w):
        # Input derivatives require autograd even for evaluation of f(w).
        return self.loss(w.detach()).detach()

    def grad(self, w):
        leaf = w.detach().clone().requires_grad_(True)
        return torch.autograd.grad(self.loss(leaf), leaf)[0].detach()

    def clear_hessian(self):
        self.anchor = self.hessian_leaf = self.hessian_grad = None

    def hvp(self, v, anchor):
        # Retain the derivative graph at a phase anchor across all HVPs.
        if self.anchor is None or not torch.equal(anchor, self.anchor):
            self.clear_hessian()
            self.anchor = anchor.detach().clone()
            self.hessian_leaf = anchor.detach().clone().requires_grad_(True)
            self.hessian_grad = torch.autograd.grad(
                self.loss(self.hessian_leaf), self.hessian_leaf, create_graph=True)[0]
        return torch.autograd.grad(self.hessian_grad, self.hessian_leaf,
                                   grad_outputs=v.detach(), retain_graph=True)[0].detach()

    def relative_l2(self, w):
        with torch.no_grad():
            prediction = torch.cat([self.forward(w, x)[0] for x in self.grid.split(2048)])
            return float((prediction - self.exact).norm() / self.exact.norm())


def preflight(setup, device, dtype):
    """Compare to authors' loss; finite-difference check in float64 + dtype check."""
    reference = DiffusionObjective(setup, device, torch.float64)
    w = reference.flat_params()
    # Deterministic direction without changing the training RNG.
    v = torch.sin(torch.arange(1, w.numel() + 1, device=device, dtype=w.dtype))
    v /= v.norm()
    g = reference.grad(w)
    hv = reference.hvp(v, w)
    h = 1e-4
    fd_grad = (reference.value(w + h*v) - reference.value(w - h*v)) / (2*h)
    fd_hv = (reference.grad(w + h*v) - reference.grad(w - h*v)) / (2*h)
    grad_error = float(abs(fd_grad - g@v) / max(float(g.norm()), 1e-12))
    hvp_error = float((hv - fd_hv).norm() / max(float(hv.norm()), 1e-12))
    torch.nn.utils.vector_to_parameters(w, reference.model.parameters())
    authors_loss = float(loss_terms(reference.model, reference.train)[0].detach())
    ours = float(reference.value(w))
    loss_error = abs(ours - authors_loss) / max(abs(authors_loss), 1e-12)
    selected = DiffusionObjective(setup, device, dtype)
    wd = selected.flat_params()
    chosen_hv = selected.hvp(v.to(dtype), wd).double()
    dtype_error = float((chosen_hv - hv).norm() / max(float(hv.norm()), 1e-12))
    result = dict(gradient_fd_relative_error=grad_error, hvp_fd_relative_error=hvp_error,
                  authors_loss_relative_error=loss_error, dtype_hvp_relative_error=dtype_error,
                  initial_loss=ours, parameters=w.numel())
    reference.clear_hessian()
    selected.clear_hessian()
    result['passed'] = (grad_error < 1e-4 and hvp_error < 1e-3 and
                        loss_error < 1e-10 and dtype_error < 2e-3)
    return result
