"""Area NormLimit (tensor_engine/claims/norm_limit.py): an RMS / L2 normalization layer in a muP network, forward and
backward, at init and in training, in the infinite-width limit.

Network x -> <v, tanh(W x1/sqrt(n))>_n, x1 = gain * RMSNorm(tanh(U x)) (`torch_ops.norm`, eps inside the root), logistic
loss, trained on x0 = (1, 0) by T SGD steps with learning rate eta n on U, W, v (`Programs.NormNet`), float64, CPU.
  * `norm_mlp_t_steps_executed`: the program (G-vars by the executed op on W_0, moments by the exact averages) IS the
    network trained by torch autograd (outputs f_t, norm output, the gradient arriving at / leaving the norm); the Lean
    gradient formulas (`netGradUN` ... with the closed-form norm backward `Ops.rmsnormVjp`) are autograd's;
  * `norm_mlp_gradient_is_derivative`: the same at any gain g (the U-gradient goes through the norm), with dL/dg;
  * the engine's muP SGD rules for the same graph (derive_for, a norm between the activation and the hidden matrix) are this
    network in another gauge (same run), and its norm rules are the limit statements: output exponent 0 (gain), backward
    exponent g + gain − x;
  * `norm_mlp_t_steps_limit`, `norm_mlp_executed_limits`: the moments f_t, mu_t, tau_t, upsilon_t, D_t at widths 256..2048
    approach the limit row map (Monte Carlo, `_limit_m`), the error shrinking with the width; the engine's norm rules hold in the
    limit (ms(x1) -> gain² mu*/(mu* + eps), D* = upsilon*/(mu* + eps) − tau*² (mu* + 2 eps)/(mu* + eps)³ ≤ upsilon*/(mu* + eps));
  * `norm_mlp_init_scale`: mu*_0 = E tanh(Z)²;
  * `norm_mlp_init_eps0`: eps = 0 at init: ms(x1) = gamma² exactly, ms(dA) = upsilon/mu − tau²/mu² (finite-width identity), and the
    quantities agree across widths;
  * `norm_l2_gauge`: unit-L2 with eps = n eps_bar is the RMSNorm / sqrt(n), forward and backward (torch_ops, autograd), and the
    network that applies W to the L2 output without the 1/sqrt(n) is the same network.
"""
from __future__ import annotations

import functools
import math
import sys

import numpy as np
import torch

from tensor_engine import SGD, Graph, derive_for, parameterize, torch_ops
from tensor_engine.claims import (NORM_L2_GAUGE, NORM_MLP_INIT_EPS0, NORM_MLP_EXECUTED_LIMITS, NORM_MLP_GRADIENT_IS_DERIVATIVE,
                                  NORM_MLP_INIT_SCALE, NORM_MLP_T_STEPS_EXECUTED, NORM_MLP_T_STEPS_LIMIT, NORM_MLP_TANH_LOGISTIC, NORM_MLP_INIT_BACKWARD_ATTAINED)

from tests import bands
from .quadrature import gauss_avg
from .tp_helpers import _limit_m

D = torch.float64
ETA, GAMMA, EPS = 0.6, 1.3, 0.2
SAMPLES = 40_000       # rows of the limit's Monte Carlo


def _ones(n, lib):
    return torch.ones(n, dtype=D) if lib is torch else np.ones(n)


def _fns(lib):
    tanh = torch.tanh if lib is torch else np.tanh
    return tanh, (lambda v: 1 - tanh(v) ** 2), (lambda f: -1.0 / (1.0 + math.exp(f)))


def _s(mv):
    """`Programs.NormNet.sN ε`: the norm's scale 1/sqrt(max(m, 0) + ε)."""
    return 1.0 / math.sqrt(max(mv, 0.0) + EPS)


class Lay:
    """The instruction layout of `Programs.NormNet.idxN` (Defs.lean): blocks of bz = 2T + 7."""

    def __init__(self, T):
        self.T, self.bz = T, 2 * T + 7
        self.K = 2 + self.bz * (T + 1)

    def idx(self, t, p):
        return 2 + p + self.bz * t

    def mu(self, t): return self.idx(t, 0)
    def p(self, r, t): return self.idx(t, 1 + r)
    def f(self, t): return self.idx(t, self.T + 1)
    def o(self, t): return self.idx(t, self.T + 2)
    def q(self, r, t): return self.idx(t, self.T + 3 + r)
    def b(self, t): return self.idx(t, 2 * self.T + 3)
    def tau(self, t): return self.idx(t, 2 * self.T + 4)
    def up(self, t): return self.idx(t, 2 * self.T + 5)
    def d(self, t): return self.idx(t, 2 * self.T + 6)
    def pos(self, k): return (k - 2) % self.bz
    def step(self, k): return (k - 2) // self.bz


def _prog(T):
    """`Programs.NormNet.matN` / `trN` / `phiN` / `psiN` with the row functions h1N, x1N, dxN, dAN, h2N, vN, d2N."""
    L = Lay(T)
    K, pos, step = L.K, L.pos, L.step
    is_w = [k >= 2 and pos(k) in (T + 1, 2 * T + 3) for k in range(K)]
    mat = tuple(0 if is_w[k] else k + 1 for k in range(K))
    tr = tuple(k >= 2 and pos(k) == 2 * T + 3 for k in range(K))

    def h1(g, m, t, lib):
        act, dact, _ = _fns(lib)
        if t == 0:
            return g[0]
        s = t - 1
        prev = h1(g, m, s, lib)
        return prev - ETA * dact(prev) * dA(g, m, s, lib)

    def x1(g, m, t, lib):
        act, _, _ = _fns(lib)
        return GAMMA * act(h1(g, m, t, lib)) * _s(m[L.mu(t)])

    def dx(g, m, t, lib):
        return g[L.b(t)] - ETA * sum((m[L.q(r, t)] * x1(g, m, r, lib) for r in range(t)), 0 * g[0])

    def dA(g, m, t, lib):
        act, _, _ = _fns(lib)
        s = _s(m[L.mu(t)])
        return GAMMA * dx(g, m, t, lib) * s - act(h1(g, m, t, lib)) * m[L.tau(t)] * s ** 3

    def h2(g, m, t, lib):
        return g[L.f(t)] - ETA * sum((m[L.p(r, t)] * d2(g, m, r, lib) for r in range(t)), 0 * g[0])

    def vt(g, m, t, lib):
        act, _, dl = _fns(lib)
        return g[1] - ETA * sum((dl(m[L.o(s)]) * act(h2(g, m, s, lib)) for s in range(t)), 0 * g[0])

    def d2(g, m, t, lib):
        _, dact, dl = _fns(lib)
        return dl(m[L.o(t)]) * vt(g, m, t, lib) * dact(h2(g, m, t, lib))

    def inputs(g, m, k, n, lib):
        if k >= 2 and pos(k) == T + 1:
            return x1(g, m, step(k), lib)
        if k >= 2 and pos(k) == 2 * T + 3:
            return d2(g, m, step(k), lib)
        return _ones(n, lib)

    def moments(g, m, b, lib):
        act, _, _ = _fns(lib)
        if b < 2:
            return None
        p, t = pos(b), step(b)
        if p == 0:
            return act(h1(g, m, t, lib)) * act(h1(g, m, t, lib))
        if 1 <= p <= T and p - 1 < t:
            return x1(g, m, p - 1, lib) * x1(g, m, t, lib)
        if p == T + 2:
            return vt(g, m, t, lib) * act(h2(g, m, t, lib))
        if T + 3 <= p <= 2 * T + 2 and p - (T + 3) < t:
            return d2(g, m, p - (T + 3), lib) * d2(g, m, t, lib)
        if p == 2 * T + 4:
            return GAMMA * dx(g, m, t, lib) * act(h1(g, m, t, lib))
        if p == 2 * T + 5:
            return (GAMMA * dx(g, m, t, lib)) ** 2
        if p == 2 * T + 6:
            return dA(g, m, t, lib) ** 2
        return None
    fns = dict(h1=h1, x1=x1, dx=dx, dA=dA, h2=h2, vt=vt, d2=d2)
    return (mat, tr, (1.0,) * K, inputs, moments), fns


@functools.lru_cache(maxsize=None)
def _limit(T, samples=SAMPLES, seed=0):
    """The limit moments m*_b of the program (`Programs.NormNet.momStarN`), by Monte Carlo over the limit row map."""
    return _limit_m(_prog(T)[0], samples=samples, seed=seed)[3]


def _moment(prog, g, m, b, lib):
    val = prog[4](g, m, b, lib)
    return 0.0 if val is None else float(val.mean())


def _run(T, n, gen, keep=False):
    """The executed program at width n: W one n x n matrix, g0 = A1/sqrt(n), g1 = C1/sqrt(n) by the executed op; placeholder
    G-vars (fresh matrices, constant input) are never read by an input or a moment, so they are left at 0."""
    prog, fns = _prog(T)
    mat, tr, sig, inputs, _ = prog
    K = len(mat)
    w = torch.randn(n, n, generator=gen, dtype=D)
    g, m = [], []
    for k in range(K):
        m.append(_moment(prog, g, m, k, torch))
        if k < 2:
            a = torch.randn(n, n, generator=gen, dtype=D)
            g.append(torch_ops.linear(_ones(n, torch), a, 1, 1, factor=1 / math.sqrt(n)))
        elif mat[k] == 0:
            g.append(torch_ops.linear(sig[k] * inputs(g, m, k, n, torch), w, 1, 1, factor=1 / math.sqrt(n),
                                      transpose=tr[k]))
        else:
            g.append(torch.zeros(n, dtype=D))
    m.append(_moment(prog, g, m, K, torch))
    return (g, m, w, fns) if keep else (g, m)


def _network(U, W, v, n, gain=GAMMA, eps=EPS):
    """The executed network (torch_ops): returns f and the intermediates (a, x1 are leaves for autograd)."""
    a = torch.tanh(U)
    a.retain_grad()
    x1 = gain * torch_ops.norm(a, (-1,), None, eps, "rms")
    x1.retain_grad()
    h2 = torch_ops.linear(x1, W, 1, 1, factor=1 / math.sqrt(n))
    f = (v * torch.tanh(h2)).sum() / n
    return f, a, x1


def test_claims_have_no_exponent_reading():
    for c in (NORM_MLP_T_STEPS_LIMIT, NORM_MLP_T_STEPS_EXECUTED, NORM_MLP_GRADIENT_IS_DERIVATIVE, NORM_MLP_INIT_SCALE,
              NORM_MLP_EXECUTED_LIMITS, NORM_L2_GAUGE, NORM_MLP_INIT_EPS0, NORM_MLP_TANH_LOGISTIC,
              NORM_MLP_INIT_BACKWARD_ATTAINED):
        assert c.terms == () and c.lean_scaling is None
        assert c.statement and c.lean_identity.strip()


def test_program_is_executed_sgd():
    """`norm_mlp_t_steps_executed` + `norm_mlp_gradient_is_derivative`: with the program's arrays as weights (U = g0, v = g1,
    W = W_0), torch autograd's training of the normalised network (`torch_ops.norm` forward and backward) gives the program's
    moments at every step: f_t, mu_t, tau_t = <gamma dx1, a>, upsilon_t = ms(gamma dx1), D_t = ms(dA) with dA = n dL/da, and
    the norm output's mean square gamma² mu/(mu + eps)."""
    T, n = 3, 200
    L = Lay(T)
    g, m, w, fns = _run(T, n, torch.Generator().manual_seed(9), keep=True)
    U, W, v = g[0].clone().requires_grad_(True), w.clone().requires_grad_(True), g[1].clone().requires_grad_(True)
    for t in range(T + 1):
        f, a, x1 = _network(U, W, v, n)
        assert abs(float(f.detach()) - m[L.o(t)]) < 1e-9, (t, float(f.detach()), m[L.o(t)])
        loss = torch.nn.functional.softplus(-f)
        loss.backward()
        gU, gW, gv, ga, gx1 = U.grad.clone(), W.grad.clone(), v.grad.clone(), a.grad.clone(), x1.grad.clone()
        U.grad = W.grad = v.grad = None
        mu = float((a.detach() ** 2).mean())
        assert abs(mu - m[L.mu(t)]) < 1e-10
        # the norm's output scale: ms(x1) = gamma² mu/(mu + eps)  (`rms_norm_output`)
        ms_x1 = float((x1.detach() ** 2).mean())
        assert abs(ms_x1 - GAMMA ** 2 * mu / (mu + EPS)) < 1e-12
        # backward: n dL/dx1 = delta x1; u = gamma delta x1; n dL/da = dA
        u = GAMMA * n * gx1
        assert abs(float((u * a.detach()).mean()) - m[L.tau(t)]) < 1e-9
        assert abs(float((u ** 2).mean()) - m[L.up(t)]) < 1e-9
        dA = n * ga
        assert abs(float((dA ** 2).mean()) - m[L.d(t)]) < 1e-9
        assert torch.allclose(dA, fns["dA"](g, m, t, torch), rtol=1e-8, atol=1e-10)
        # the closed form of the norm backward (`Ops.rmsnormVjp`): u/r - a <u, a>_n / r^3
        r = math.sqrt(mu + EPS)
        assert torch.allclose(dA, u / r - a.detach() * float((u * a.detach()).mean()) / r ** 3, atol=1e-10)
        if t < T:
            with torch.no_grad():
                U -= ETA * n * gU
                W -= ETA * n * gW
                v -= ETA * n * gv
    assert abs(m[L.o(T)] - m[L.o(0)]) > 1e-3                 # training moved the output


def test_gradient_formulas_are_autograd():
    """`norm_mlp_gradient_is_derivative` at a non-constant gain g: dL/dv_i = l'(f) act(h2_i)/n, dL/dW_ij = delta h2_i
    x1_j/(n sqrt n), dL/dU_i = act'(h1_i) dA_i x_0/n, dA = `Ops.rmsnormGainVjp` (u/r - a <u, a>/(n r^3), u = g * delta x1),
    dL/dg_j = delta x1_j rms(a)_j/n, against autograd."""
    n = 64
    gen = torch.Generator().manual_seed(4)
    U, W, v, gn = (torch.randn(n, generator=gen, dtype=D).requires_grad_(True),
                   torch.randn(n, n, generator=gen, dtype=D).requires_grad_(True),
                   torch.randn(n, generator=gen, dtype=D).requires_grad_(True),
                   (1 + 0.5 * torch.randn(n, generator=gen, dtype=D)).requires_grad_(True))
    f, a, x1 = _network(U, W, v, n, gain=gn)
    loss = torch.nn.functional.softplus(-f)
    loss.backward()
    fd = float(f.detach())
    dl = -1.0 / (1.0 + math.exp(fd))
    with torch.no_grad():
        h1 = U
        ah = torch.tanh(h1)
        r = math.sqrt(float((ah ** 2).mean()) + EPS)
        x1_ = gn * ah / r
        h2 = (W @ x1_) / math.sqrt(n)
        delta2 = dl * v * (1 - torch.tanh(h2) ** 2)
        dx1 = (delta2 @ W) / math.sqrt(n)
        uu = gn * dx1
        dA = uu / r - ah * float((uu * ah).mean()) / r ** 3
        gv = dl * torch.tanh(h2) / n
        gW = torch.outer(delta2, x1_) / (n * math.sqrt(n))
        gU = (1 - ah ** 2) * dA / n
        gG = dx1 * (ah / r) / n
    assert torch.allclose(v.grad, gv, atol=1e-12) and torch.allclose(W.grad, gW, atol=1e-12)
    assert torch.allclose(U.grad, gU, atol=1e-12) and torch.allclose(gn.grad, gG, atol=1e-12)


def test_engine_sgd_rules_are_this_network():
    """The engine's muP SGD rules for `x -> W_in -> tanh -> norm -> W_h -> tanh -> W_out` (derive_for, norm between the first
    activation and the hidden matrix): W_in init Θ(1) lr n; W_h init n^-1/2 lr Θ(1); W_out init 1/n lr 1/n; the norm's
    output exponent is 0 (forward `ln` = 1: Θ(1)) and the gradient at the norm's input a1 is n^-1 (= dA/n, dA = Θ(1)).
    Rendered in that gauge (w_in = U, w_h = W/sqrt(n), w_out = v/n, no multipliers) plain SGD runs the same steps."""
    g = Graph()
    d_in, nn_, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.input("x", d_in)
    h = g.linear(h, nn_, "W_in")
    h = g.act(h, "tanh", name="a1")
    h = g.norm(h, "ln")
    h = g.linear(h, nn_, "W_h")
    h = g.act(h, "tanh", name="a2")
    y = g.linear(h, d_out, "W_out")
    g.loss(y)
    d = derive_for(g, SGD)
    rules = parameterize(d, SGD)
    val = lambda mono, n: mono.value({"width": float(n)})                                   # noqa: E731
    n = 128
    for name, init, lr in (("W_in", 0, 1), ("W_h", -0.5, 0), ("W_out", -1, -1)):
        r = rules[name]
        assert math.isclose(val(r.init_std, n), n ** init) and math.isclose(val(r.lr, n), n ** lr), name
    assert val(d.forward["ln"], n) == 1.0                                                   # norm output: Θ(1) = the gain
    assert math.isclose(val(d.grad["a1"], n), 1.0 / n)                                      # = dA/n with dA Θ(1)
    # run the network in the engine's gauge with a fixed (non-trained) gain GAMMA
    T, nn_w = 2, n
    gen = torch.Generator().manual_seed(5)
    U = torch.randn(nn_w, generator=gen, dtype=D)
    W = torch.randn(nn_w, nn_w, generator=gen, dtype=D)
    v = torch.randn(nn_w, generator=gen, dtype=D)
    ref = []
    Ur, Wr, vr = (U.clone().requires_grad_(True), W.clone().requires_grad_(True), v.clone().requires_grad_(True))
    for t in range(T + 1):
        f, _, _ = _network(Ur, Wr, vr, nn_w)
        ref.append(float(f.detach()))
        torch.nn.functional.softplus(-f).backward()
        with torch.no_grad():
            Ur -= ETA * nn_w * Ur.grad
            Wr -= ETA * nn_w * Wr.grad
            vr -= ETA * nn_w * vr.grad
        Ur.grad = Wr.grad = vr.grad = None
    wi, wh, wo = (U.clone().requires_grad_(True), (W / math.sqrt(nn_w)).requires_grad_(True),
                  (v / nn_w).requires_grad_(True))
    for t in range(T + 1):
        a = torch.tanh(wi)
        x1 = GAMMA * torch_ops.norm(a, (-1,), None, EPS, "rms")
        f = (wo * torch.tanh(wh @ x1)).sum()
        assert abs(float(f.detach()) - ref[t]) < 1e-10, (t, float(f.detach()), ref[t])
        torch.nn.functional.softplus(-f).backward()
        with torch.no_grad():
            wi -= ETA * val(rules["W_in"].lr, nn_w) * wi.grad
            wh -= ETA * val(rules["W_h"].lr, nn_w) * wh.grad
            wo -= ETA * val(rules["W_out"].lr, nn_w) * wo.grad
        wi.grad = wh.grad = wo.grad = None


def test_limit_numeric():
    """`norm_mlp_t_steps_limit`, `norm_mlp_executed_limits` (T = 1): the moments f_t, mu_t, tau_t, upsilon_t, D_t at widths
    256..2048 approach the limit row map (Monte Carlo over xi), errors shrinking with the width; the limit moments satisfy the
    norm rules in the limit."""
    T = 1
    L = Lay(T)
    lim = _limit(T)
    names = {"f": L.o, "mu": L.mu, "tau": L.tau, "up": L.up, "d": L.d}
    targets = {(nm, t): lim[idx(t)] for nm, idx in names.items() for t in (0, 1)}
    # the norm rules in the limit (the program's own moment D_t has the limit D*; the limit D* is given by the formula)
    for t in (0, 1):
        mu, tau, up, dd = (targets[(nm, t)] for nm in ("mu", "tau", "up", "d"))
        assert mu > 0
        formula = up / (mu + EPS) - tau ** 2 * (mu + 2 * EPS) / (mu + EPS) ** 3
        # an identity of the sample moments (D, mu, tau, upsilon are means over the same rows): summation round-off only
        assert abs(dd - formula) <= SAMPLES * sys.float_info.epsilon * max(1.0, abs(dd)), (t, dd, formula)
        assert formula <= up / (mu + EPS) + 1e-12
        if t == 0:
            # tau*_0 = 0 (`norm_mlp_init_backward_attained`): the bound is exact at init; so is f*_0 = 0 (v independent of h2)
            row_sd_tau = math.sqrt(up * mu)       # a row's gamma dx1 * a: independent factors of mean 0 and mean squares up, mu
            row_sd_f = math.sqrt(gauss_avg(lambda z: np.tanh(z) ** 2, GAMMA ** 2 * mu / (mu + EPS)))    # v tanh(h2), ms(h2) = ms(x1)
            assert abs(tau) < bands.gaussian_mean(SAMPLES, row_sd_tau, tests=2), tau
            assert abs(targets[("f", 0)]) < bands.gaussian_mean(SAMPLES, row_sd_f, tests=2), targets[("f", 0)]
        else:
            assert abs(tau) > 0.01 and formula < up / (mu + EPS) - 1e-3  # trained: the radial correction is visible
    assert abs(targets[("f", 1)] - targets[("f", 0)]) > 0.02    # the output moves along training
    widths, seeds = (256, 1024), 8
    errs = []
    for n in widths:
        gen = torch.Generator().manual_seed(100 + n)
        sims = [_run(T, n, gen)[1] for _ in range(seeds)]
        err = []
        for (nm, t), tgt in targets.items():
            vals = np.array([s[names[nm](t)] for s in sims])
            err.append(math.sqrt(np.mean((vals - tgt) ** 2)) / max(abs(tgt), 0.3))
        errs.append(err)
    errs = np.array(errs)
    assert np.all(errs[-1] < 0.12), errs
    assert np.mean(errs[-1]) < 0.75 * np.mean(errs[0]), errs


def test_norm_output_scale_in_the_limit():
    """Forward rule in the limit: ms(x1_t) = gamma² mu_t/(mu_t + eps) at every width (finite-width identity), so with mu_t -> mu*
    the norm's output scale -> gamma² mu*/(mu* + eps) <= gamma²: independent of the input's scale mu* up to eps."""
    T, n = 1, 2048
    L = Lay(T)
    g, m, w, fns = _run(T, n, torch.Generator().manual_seed(1), keep=True)
    for t in (0, 1):
        x1 = fns["x1"](g, m, t, torch)
        ms = float((x1 ** 2).mean())
        mu = m[L.mu(t)]
        assert abs(ms - GAMMA ** 2 * mu / (mu + EPS)) < 1e-12
        assert ms <= GAMMA ** 2


def test_init_scale():
    """`norm_mlp_init_scale`: mu*_0 = E tanh(Z)², Z ~ N(0, 1) (Gauss-Hermite), against the Monte Carlo limit and a wide run."""
    exact = gauss_avg(lambda z: np.tanh(z) ** 2, 1.0, nodes=80)
    sigma = math.sqrt(gauss_avg(lambda z: np.tanh(z) ** 4, 1.0, nodes=80) - exact ** 2)
    T, samples, width, seeds = 1, 40_000, 1024, 12
    L = Lay(T)
    lim = _limit(T, samples=samples)
    assert abs(lim[L.mu(0)] - exact) < bands.gaussian_mean(samples, sigma, tests=2)
    vals = [_run(T, width, torch.Generator().manual_seed(s))[1][L.mu(0)] for s in range(seeds)]
    assert abs(np.mean(vals) - exact) < bands.gaussian_mean(seeds * width, sigma, tests=2)    # rows of A 1 are iid N(0, 1)


def test_l2_norm_is_rms_over_sqrt_n():
    """`norm_l2_gauge`: unit-L2 with eps = n eps_bar is the RMSNorm / sqrt(n), forward and backward (`torch_ops.norm`,
    autograd), and the network that applies W to the L2 output without the 1/sqrt(n) is the RMS network (same f, same dA)."""
    n = 96
    gen = torch.Generator().manual_seed(2)
    x = torch.randn(1, 1, n, generator=gen, dtype=D)
    gain = torch.randn(n, generator=gen, dtype=D)
    l2 = torch_ops.norm(x, (-1,), gain, n * EPS, "l2")
    rms = torch_ops.norm(x, (-1,), gain, EPS, "rms")
    assert torch.allclose(l2, rms / math.sqrt(n), rtol=1e-12, atol=1e-14)
    dy = torch.randn(1, 1, n, generator=gen, dtype=D)
    grads = []
    for kind, eps in (("l2", n * EPS), ("rms", EPS)):
        xx = x.clone().requires_grad_(True)
        (gr,) = torch.autograd.grad(torch_ops.norm(xx, (-1,), gain, eps, kind), xx, grad_outputs=dy)
        grads.append(gr)
    assert torch.allclose(grads[0], grads[1] / math.sqrt(n), rtol=1e-10, atol=1e-13)
    # the networks
    U = torch.randn(n, generator=gen, dtype=D).requires_grad_(True)
    W = torch.randn(n, n, generator=gen, dtype=D).requires_grad_(True)
    v = torch.randn(n, generator=gen, dtype=D)
    out = []
    for kind in ("rms", "l2"):
        a = torch.tanh(U)
        if kind == "rms":
            x1 = GAMMA * torch_ops.norm(a, (-1,), None, EPS, "rms")
            h2 = torch_ops.linear(x1, W, 1, 1, factor=1 / math.sqrt(n))
        else:
            x1 = GAMMA * torch_ops.norm(a, (-1,), None, n * EPS, "l2")
            h2 = torch_ops.linear(x1, W, 1, 1, factor=1.0)
        f = (v * torch.tanh(h2)).sum() / n
        (gu,) = torch.autograd.grad(f, U)
        out.append((float(f.detach()), gu))
    assert abs(out[0][0] - out[1][0]) < 1e-12
    assert torch.allclose(out[0][1], out[1][1], rtol=1e-9, atol=1e-13)


def test_init_eps0():
    """`norm_mlp_init_eps0`: RMSNorm with eps = 0 at init (`torch_ops.norm(eps=0)`): ms(x1) = gamma² (exact), ms(dA) = upsilon/mu -
    tau²/mu² with mu = ms(a), upsilon = ms(gamma dx1), tau = <gamma dx1, a>_n, dA = n dL/da, at widths 512 and 2048; the
    limits upsilon*, mu* agree across widths (the limit exists: the difference of the two widths' means over 8 seeds
    within its band), and tau ~ 0 (GIA at init: each width's mean over the seeds within its band). The widths' O(1/n)
    finite-width offsets are far below the bands."""
    widths, seeds = (512, 2048), 8
    res = {}
    for n in widths:
        gen = torch.Generator().manual_seed(n)
        res[n] = []
        for _ in range(seeds):
            U = torch.randn(n, generator=gen, dtype=D).requires_grad_(True)
            W = torch.randn(n, n, generator=gen, dtype=D)
            v = torch.randn(n, generator=gen, dtype=D)
            f, a, x1 = _network(U, W, v, n, eps=0.0)
            torch.nn.functional.softplus(-f).backward()
            mu = float((a.detach() ** 2).mean())
            assert abs(float((x1.detach() ** 2).mean()) - GAMMA ** 2) < 1e-12
            u = GAMMA * n * x1.grad
            up, tau = float((u ** 2).mean()), float((u * a.detach()).mean())
            dms = float(((n * a.grad) ** 2).mean())
            assert abs(dms - (up / mu - tau ** 2 / mu ** 2)) < 1e-10 * max(1.0, dms)
            res[n].append((mu, up, tau))
    res = {n: np.array(draws) for n, draws in res.items()}
    tests = 4
    for k in (0, 1):
        band = math.hypot(*(bands.mean(res[n][:, k], tests) for n in widths))
        assert abs(res[widths[0]][:, k].mean() - res[widths[1]][:, k].mean()) < band, (k, res)
    for n in widths:
        assert abs(res[n][:, 2].mean()) < bands.mean(res[n][:, 2], tests), (n, res[n][:, 2])
