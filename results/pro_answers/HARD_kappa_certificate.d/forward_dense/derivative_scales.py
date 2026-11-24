"""Order of magnitude of ||D^j f|| (j = 2, 4, 6; Frobenius unit directions) at the limit point for the continuation f
of an attention block's branch Gram (forward_dense.md §6.4): f(S) = E[a_out | K~] with the stream Gram after
attention block ``layer`` perturbed by the symmetric S and continued through the rest of the limit chain (later
attention kernels by Monte Carlo over a frozen set of head blocks, differentiable in their input Gram through a
Cholesky root; SwiGLU kernel exact). Symmetric higher-order power iterations on finite-difference directional
derivatives. Numerical, at one point, on one coincidence pattern: NOT the suprema L_j of a certificate.
Usage: derivative_scales.py layer [finite-difference step]"""
import math
import sys

import torch
import torch.nn.functional as F

import chain as C
import limit as L
from tensor_engine.primitives.rope import rotary

torch.set_num_threads(1)
P, HEAD, GROUPS = C.P, C.HEAD, 40
layer0 = int(sys.argv[1])
ids = torch.arange(C.T)
ids[P + 15] = 0
gen = torch.Generator().manual_seed(3)
noise = [(torch.randn(4 * GROUPS * HEAD, C.T, generator=gen, dtype=torch.float64),
          torch.randn(GROUPS * HEAD, C.T, generator=gen, dtype=torch.float64)) for _ in range(C.DEPTH)]
mask = torch.ones(P, P, dtype=torch.bool).tril()


def attention_kernel(kh, zq, zk):
    r = torch.linalg.cholesky(kh)

    def shaped(z, h):
        return rotary(F.rms_norm((z @ r.T).reshape(h, HEAD, 2, P).permute(2, 3, 0, 1), (HEAD,)))
    q, k = shaped(zq, 4 * GROUPS), shaped(zk, GROUPS).repeat_interleave(4, 2)
    a = (torch.einsum("bthc,bshc->bhts", q, k) / math.sqrt(HEAD)).masked_fill(~mask, -math.inf).softmax(-1)
    rows = []
    for i in range(2):
        rows.append(torch.cat([torch.einsum("hts,su,hvu->tv", a[i], kh[i * P:(i + 1) * P, j * P:(j + 1) * P], a[j])
                               for j in range(2)], 1) / (4 * GROUPS))
    return torch.cat(rows)


def normalised(k):
    d = (k.diagonal() + C.EPS).rsqrt()
    return k * d[:, None] * d[None]


k = (ids[:, None] == ids[None]).to(torch.float64)
with torch.no_grad():
    for layer in range(layer0 + 1):
        branch = L.attention_kernel(L.normalised(k), 400, gen)
        if layer == layer0:
            break
        k = k + branch
        kh = L.normalised(k)
        k = k + kh * L.silu_kernel(kh)
targets = C.data(0)[1]
_, onehot, pi = C.class_maps(targets)
seeds = torch.cat(((1 / C.K_CLASSES - onehot) / P, torch.ones(P, 1, dtype=torch.float64)), 1)


def f(s):
    x = k + branch + (s + s.T) / 2
    for layer in range(layer0, C.DEPTH):
        if layer > layer0:
            x = x + attention_kernel(normalised(x), *noise[layer])
        kh = normalised(x)
        x = x + kh * L.silu_kernel(kh)
    r = C.rho(normalised(x), seeds)
    return ((math.sqrt(2 / math.pi) * (-r[:, :-1] + r[:, -1:])) @ (pi - 1 / C.K_CLASSES)).mean()


STEP = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15
t = torch.linspace(-3 * STEP, 3 * STEP, 9, dtype=torch.float64)
fit = torch.linalg.pinv(torch.stack([t ** j for j in range(9)], 1))      # values -> polynomial coefficients


def directional(v, order):
    return math.factorial(order) * (fit[order] * torch.stack([f(s * v) for s in t])).sum()


print(f"attention block {layer0}: f = {f(torch.zeros(C.T, C.T, dtype=torch.float64)).item():.4e}")
for order in (1, 2, 4, 6):
    best = 0.0
    for restart in range(2):
        v = torch.randn(C.T, C.T, generator=gen, dtype=torch.float64)
        v = ((v + v.T) / 2)
        v = (v / v.norm()).requires_grad_()
        for _ in range(8 if order > 1 else 1):
            (g,) = torch.autograd.grad(directional(v, order), v)
            g = (g + g.T) / 2
            v = (g / g.norm()).detach().requires_grad_()
        best = max(best, abs(directional(v, order).item()))
    print(f"   |D^{order} f| ~ {best:.3e}", flush=True)
