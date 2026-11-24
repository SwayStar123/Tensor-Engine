"""Scale of the derivative constants of the limit continuation at the limit point (forward_dense.md §6.4): for the
coincidence pattern (held position 15 = step position 0), f(S) = E[a_out | K~] of the stream Gram K3 + S continued
through the last block's limit maps (attention kernel frozen at its limit value; SwiGLU kernel exact), S a symmetric
perturbation of the last attention block's branch Gram. Prints f, the Frobenius norm of its gradient, the spectral
norm of its Hessian (power iteration) and directional derivatives of orders 2..6 along the Hessian's top direction
(finite differences of the analytic map in float64). Numerical, at one point: an order of magnitude for L_j, which
are suprema over the localised domain and so are larger."""
import math

import torch

import chain as C
import limit as L

torch.set_num_threads(1)
ids = torch.arange(C.T)
ids[C.P + 15] = 0
gen = torch.Generator().manual_seed(3)
k = (ids[:, None] == ids[None]).to(torch.float64)
for layer in range(C.DEPTH):
    branch = L.attention_kernel(L.normalised(k), 400, gen)
    if layer == C.DEPTH - 1:
        break
    k = k + branch
    kh = L.normalised(k)
    k = k + kh * L.silu_kernel(kh)
targets = C.data(0)[1]
_, onehot, pi = C.class_maps(targets)
seeds = torch.cat(((1 / C.K_CLASSES - onehot) / C.P, torch.ones(C.P, 1, dtype=torch.float64)), 1)


def f(s):
    k4 = k + branch + (s + s.T) / 2
    kh = L.normalised(k4)
    kt = L.normalised(k4 + kh * L.silu_kernel(kh))
    r = C.rho(kt, seeds)
    x = math.sqrt(2 / math.pi) * (-r[:, :-1] + r[:, -1:])
    return (x @ (pi - 1 / C.K_CLASSES)).mean()


zero = torch.zeros(C.T, C.T, dtype=torch.float64, requires_grad=True)
value = f(zero)
(grad,) = torch.autograd.grad(value, zero, create_graph=True)
v = torch.randn(C.T, C.T, generator=gen, dtype=torch.float64)
v = (v + v.T) / 2
for _ in range(60):
    (hv,) = torch.autograd.grad((grad * v).sum(), zero, retain_graph=True)
    hv = (hv + hv.T) / 2
    top = hv.norm().item()
    v = hv / hv.norm()
print(f"f = {value.item():.4e}; |grad|_F = {grad.norm().item():.4e}; |Hessian|_op (Frobenius unit directions) = {top:.4e}")
with torch.no_grad():
    t = torch.linspace(-0.3, 0.3, 13, dtype=torch.float64)
    values = torch.stack([f(s * v) for s in t])
    coef = torch.linalg.lstsq(torch.stack([t ** j for j in range(13)], 1), values[:, None]).solution[:, 0]
    print("directional derivatives d^j f / dt^j at 0 along the top Hessian direction, j = 1..6:",
          " ".join(f"{coef[j].item() * math.factorial(j):.3e}" for j in range(1, 7)))
