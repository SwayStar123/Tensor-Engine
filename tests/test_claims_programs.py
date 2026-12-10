"""Area Programs (tensor_engine/claims/programs.py): the T-step program of `netsor_mlp_t_steps` is T executed muP SGD
steps (`netsor_mlp_t_steps_executed`), float64 on CPU, with the executed op (`torch_ops.linear`, factor sigma/sqrt(n))."""
import math

import torch

from tensor_engine import torch_ops

from .tp_helpers import _moment, _tsteps_layout

D = torch.float64
T_STEPS, ETA_T = 2, 0.5


def _lib_fns():
    """act = tanh, act' = 1 - tanh^2, and the logistic loss derivative l'(f) = -1/(1 + e^f) (label +1)."""
    return torch.tanh, (lambda v: 1 - torch.tanh(v) ** 2), (lambda f: -1.0 / (1.0 + math.exp(f)))


def _prog_tsteps(T=T_STEPS):
    """The T-step program: x1_t = act(h1_t) through W (forward, t <= T), δh2_t through Wᵀ (t < T); h1, h2, δh2 as in
    `Programs.GenX.h1F`, `h2F`, `d2F`; moments ⟨x1_r, x1_t⟩, f_t, ⟨δh2_r, δh2_t⟩ on placeholder instructions."""
    lay = _tsteps_layout(T)
    K, pos, step = lay["K"], lay["pos"], lay["step"]
    is_w = [k >= 2 and (pos(k) == T or (pos(k) == 2 * T + 2 and step(k) < T)) for k in range(K)]
    mat = tuple(0 if is_w[k] else k + 1 for k in range(K))
    tr = tuple(k >= 2 and pos(k) == 2 * T + 2 and step(k) < T for k in range(K))

    def h1(g, m, t):
        act, dact, _ = _lib_fns()
        if t == 0:
            return g[0]
        s = t - 1
        prev = h1(g, m, s)
        dx1 = g[lay["b"](s)] - ETA_T * sum((m[lay["q"](r, s)] * act(h1(g, m, r)) for r in range(s)),
                                          0 * g[0])
        return prev - ETA_T * dx1 * dact(prev)

    def h2(g, m, t):
        return g[lay["f"](t)] - ETA_T * sum((m[lay["p"](r, t)] * d2(g, m, r) for r in range(t)), 0 * g[0])

    def vt(g, m, t):
        act, _, dl = _lib_fns()
        return g[1] - ETA_T * sum((dl(m[lay["out"](s)]) * act(h2(g, m, s)) for s in range(t)), 0 * g[0])

    def d2(g, m, t):
        _, dact, dl = _lib_fns()
        return dl(m[lay["out"](t)]) * vt(g, m, t) * dact(h2(g, m, t))

    def inputs(g, m, k, n, lib):
        act, _, _ = _lib_fns()
        if k >= 2 and pos(k) == T:
            return act(h1(g, m, step(k)))
        if k >= 2 and pos(k) == 2 * T + 2 and step(k) < T:
            return d2(g, m, step(k))
        return torch.ones(n, dtype=D)

    def moments(g, m, b, lib):
        act, _, _ = _lib_fns()
        if b < 2:
            return None
        p, t = pos(b), step(b)
        if p < T and p < t:
            return act(h1(g, m, p)) * act(h1(g, m, t))
        if p == T + 1:
            return vt(g, m, t) * act(h2(g, m, t))
        if T + 2 <= p < 2 * T + 2 and p - (T + 2) < t:
            return d2(g, m, p - (T + 2)) * d2(g, m, t)
        return None
    return mat, tr, (1.0,) * K, inputs, moments


def _run_tsteps(T, n, gen, keep=False):
    """The executed T-step program at width n: W (one n x n matrix) and the initial vectors g0 = A1/√n, g1 = C1/√n by
    the executed op; the placeholder G-vars (fresh matrices, constant input) are never read by an input or a moment,
    so they are left at 0 (their law does not enter any statistic)."""
    mat, tr, sig, inputs, _ = prog = _prog_tsteps(T)
    K = len(mat)
    w = torch.randn(n, n, generator=gen, dtype=D)
    g, m = [], []
    for k in range(K):
        m.append(_moment(prog, g, m, k, torch))
        if k < 2:
            a = torch.randn(n, n, generator=gen, dtype=D)
            g.append(torch_ops.linear(torch.ones(n, dtype=D), a, 1, 1, factor=1 / math.sqrt(n)))
        elif mat[k] == 0:
            g.append(torch_ops.linear(sig[k] * inputs(g, m, k, n, torch), w, 1, 1, factor=1 / math.sqrt(n),
                                      transpose=tr[k]))
        else:
            g.append(torch.zeros(n, dtype=D))
    m.append(_moment(prog, g, m, K, torch))
    return (g, m, w) if keep else (g, m)


def test_tsteps_program_is_sgd():
    """The program of `netsor_mlp_t_steps` IS T μP SGD steps (lr η n on U, W and v, logistic loss; proved in Lean, `netsor_mlp_t_steps_executed`): with the
    program's arrays as weights (U = g0, v = g1, W), torch autograd's training gives the outputs f_t = m[out(t)] at
    every step t <= T, up to rounding (W_t is never formed in the program: W_t = W_0 − η Σ δh2_s x1_sᵀ/√n)."""
    T, n = 3, 200
    lay = _tsteps_layout(T)
    g, m, w = _run_tsteps(T, n, torch.Generator().manual_seed(9), keep=True)
    U, W, v = g[0].clone().requires_grad_(True), w.clone().requires_grad_(True), g[1].clone().requires_grad_(True)
    for t in range(T + 1):
        h2 = torch_ops.linear(torch.tanh(U), W, 1, 1, factor=1 / math.sqrt(n))
        f = (v * torch.tanh(h2)).sum() / n
        assert abs(float(f.detach()) - m[lay["out"](t)]) < 1e-9, (t, float(f.detach()), m[lay["out"](t)])
        if t < T:
            gU, gW, gv = torch.autograd.grad(torch.nn.functional.softplus(-f), (U, W, v))
            with torch.no_grad():
                U = (U - ETA_T * n * gU).requires_grad_(True)
                W = (W - ETA_T * n * gW).requires_grad_(True)
                v = (v - ETA_T * n * gv).requires_grad_(True)
    assert abs(m[lay["out"](T)] - m[lay["out"](0)]) > 1e-3                 # training moved the output
