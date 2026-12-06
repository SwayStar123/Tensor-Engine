"""Area MuonLimit: T executed Muon steps on the n x n hidden matrix of an MLP at the infinite-width limit,
tensor_engine/claims/muon_limit.py.

No engine rule computes from these claims (no exponent reading). The tests check the proved statements numerically,
float64 on CPU:
  * `muon_orthogonalise_core`: the shipped `torch_optim.orthogonalise` (Newton-Schulz, eps) of A C Bᵀ/(n√n) equals
    A R Bᵀ/n with the K x K core R computed from the normalised Gram matrices AᵀA/n, BᵀB/n only (a Python transcription
    of `coreIter`), for a general (not diagonal) C;
  * `muon_mlp_t_steps_executed`: the NETSOR⊤+ program (a transcription of `Programs.GenX.Muon.muPhi` / `muPsi`, run
    with the executed op `torch_ops.linear`) gives the outputs of T training steps of the shipped `EngineOptimizer`
    (direction "muon" on W with lr λ√n, eps ε0/√n, Nesterov momentum μ; "sgd" on U and v with lr η n) at every step,
    up to rounding;
  * `muon_mlp_t_steps_limit`: the outputs f_t, the update inner products, the Frobenius moments τ_w of the Nesterov
    inputs and Muon's change of the hidden pre-activation approach the Monte Carlo limit row map, errors shrinking like
    n^-1/2 (program runs up to n = 2048, and the shipped optimizer up to n = 1024); the pivots and τ*_w (proved
    nonzero and positive in Lean, `muon_mlp_t_steps_pivots`) are positive; the limit update's singular values lie in the
    Newton-Schulz band, the second one at step 1 only because the input's (0.0084) exceeds the threshold 1/500; beyond
    the old pivot hypotheses, act = silu (not injective): the shipped optimizer's outputs approach the program's limit and
    a mutated limit is rejected; the ε0 = 0 condition is needed: with τ*_0 = 0 (squared loss, target 0) f_1 keeps a
    random sign and does not concentrate at ε0 = 0, while at ε0 > 0 it does (`muon_eps0_degenerate_no_limit`,
    `muon_tau_alternative_needed`, `muon_eps0_degenerate_undetermined`: proved).
The network is the engine's Muon μP parameterization of the hidden matrix (lr and eps width-independent on the
effective weight W/√n: `calculus.MUON`), with the engine's SGD μP exponents on U and v. What the limit says about the
engine's rules: proved, the training converges to a width-independent limit; checked numerically (not proved), Muon's
change of h2 in that limit is nonzero, i.e. Θ(1) per coordinate, and its eps sits at the scale of ‖G‖_F (τ*_w = Θ(1)
vs ε0), as the rules assume. "Shipped optimizer" means `EngineOptimizer`'s free path (no sphere).
"""
import math

import numpy as np
import torch

from tensor_engine import Mono, derive_for, parameterize, torch_ops
from tensor_engine.calculus import SGD, Assignment, Chain, Orthogonal
from tensor_engine.param_geometry import both_fans_grow
from tensor_engine.claims import (MUON_EPS0_DEGENERATE_NO_LIMIT, MUON_EPS0_DEGENERATE_UNDETERMINED, MUON_EPS0_ONE_STEP,
                                  MUON_MLP_T_STEPS_EXECUTED, MUON_MLP_T_STEPS_LIMIT, MUON_MLP_T_STEPS_PIVOTS,
                                  MUON_MLP_TRAINED_AVERAGES, MUON_ORTHOGONALISE_CORE, MUON_TAU_ALTERNATIVE_NEEDED,
                                  NEWTON_SCHULZ_BAND)
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, orthogonalise

from tensor_engine.model_zoo.models import mlp
from .tp_helpers import _limit_m, _moment, _tsteps_layout
import pytest

pytestmark = pytest.mark.on_change("tensor_engine/claims/muon_limit.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")

D = torch.float64
T_MU, MU, ETA, LAM, EPS0 = 2, 0.5, 0.5, 0.5, 0.05
KS = NEWTON_SCHULZ_STEPS


def _fns(lib):
    """act = tanh, act' = 1 - tanh², ℓ'(f) = -1/(1 + e^f) (logistic loss, label +1)."""
    tanh = torch.tanh if lib is torch else np.tanh
    return tanh, (lambda v: 1 - tanh(v) ** 2), (lambda f: -1.0 / (1.0 + math.exp(f)))


def _fns_silu(lib):
    """act = silu (not injective: outside the old pivot hypotheses), act' bounded, logistic loss as in `_fns`."""
    sig = torch.sigmoid if lib is torch else (lambda v: 1.0 / (1.0 + np.exp(-v)))
    return (lambda v: v * sig(v)), (lambda v: sig(v) * (1 + v * (1 - sig(v)))), (lambda f: -1.0 / (1.0 + math.exp(f)))


def _ns_core(P, Q, R, steps=KS):
    """`nsCore` iterated: R ← a R + (b S + (c S) S) R, S = R Q Rᵀ P."""
    a, b, c = NEWTON_SCHULZ
    for _ in range(steps):
        S = R @ Q @ R.T @ P
        R = a * R + (b * S + (c * S) @ S) @ R
    return R


def _core_iter(P, Q, C, eps0=EPS0, steps=KS):
    """`coreIter steps (nzExec eps0) P Q C`: start from C/(√τ + eps0), τ = tr(Cᵀ P C Q)."""
    tau = float(np.trace(C.T @ P @ C @ Q))
    return _ns_core(P, Q, C / (math.sqrt(max(tau, 0.0)) + eps0), steps)


def _grams(m, w, lay):
    """(P̂, Q̂, C) of step w from the moments m (`gd`, `gx`, `nest`): P̂ = (⟨δ_r, δ_s⟩), Q̂ = (⟨x_r, x_s⟩), C = Nesterov."""
    P = np.array([[m[lay["q"](min(r, s), max(r, s))] for s in range(w + 1)] for r in range(w + 1)])
    Q = np.array([[m[lay["p"](min(r, s), max(r, s))] for s in range(w + 1)] for r in range(w + 1)])
    C = np.diag([1 + MU if s == w else MU ** (w - s + 1) for s in range(w + 1)])
    return P, Q, C


def _core(m, w, lay, eps0=EPS0):
    """The core R_w (`Programs.GenX.Muon.core`) and τ_w = tr(Cᵀ P̂ C Q̂) (`tauM`) from the moments m."""
    P, Q, C = _grams(m, w, lay)
    return _core_iter(P, Q, C, eps0), float(np.trace(C.T @ P @ C @ Q))


def _psd_sqrt(S):
    """The PSD square root of a symmetric PSD matrix (eigenvalues clipped at 0)."""
    e, v = np.linalg.eigh(S)
    return v @ np.diag(np.sqrt(np.clip(e, 0, None))) @ v.T


def _prog_muon(T=T_MU, _fns=_fns, eps0=EPS0, lam=LAM):
    """The Muon program (`muPhi`, `muPsi` with `h1M`, `h2M`, `vM`, `d2M`, nz = nzExec ε0): layout of `tMat`, `tTr`."""
    lay = _tsteps_layout(T)
    K, pos, step = lay["K"], lay["pos"], lay["step"]
    is_w = [k >= 2 and (pos(k) == T or (pos(k) == 2 * T + 2 and step(k) < T)) for k in range(K)]
    mat = tuple(0 if is_w[k] else k + 1 for k in range(K))
    tr = tuple(k >= 2 and pos(k) == 2 * T + 2 and step(k) < T for k in range(K))

    def h1(g, m, t, lib):
        act, dact, _ = _fns(lib)
        if t == 0:
            return g[0]
        s = t - 1
        prev = h1(g, m, s, lib)
        corr = 0 * g[0]
        for w in range(s):
            R = _core(m, w, lay, eps0)[0]
            for r in range(w + 1):
                corr = corr + sum(R[q, r] * m[lay["q"](q, s)] for q in range(w + 1)) * act(h1(g, m, r, lib))
        return prev - ETA * (g[lay["b"](s)] - lam * corr) * dact(prev)

    def h2(g, m, t, lib):
        corr = 0 * g[0]
        for w in range(t):
            R = _core(m, w, lay, eps0)[0]
            for s in range(w + 1):
                corr = corr + sum(R[s, r] * m[lay["p"](r, t)] for r in range(w + 1)) * d2(g, m, s, lib)
        return g[lay["f"](t)] - lam * corr

    def vt(g, m, t, lib):
        act, _, dl = _fns(lib)
        return g[1] - ETA * sum((dl(m[lay["out"](s)]) * act(h2(g, m, s, lib)) for s in range(t)), 0 * g[0])

    def d2(g, m, t, lib):
        _, dact, dl = _fns(lib)
        return dl(m[lay["out"](t)]) * vt(g, m, t, lib) * dact(h2(g, m, t, lib))

    def inputs(g, m, k, n, lib):
        act, _, _ = _fns(lib)
        if k >= 2 and pos(k) == T:
            return act(h1(g, m, step(k), lib))
        if k >= 2 and pos(k) == 2 * T + 2 and step(k) < T:
            return d2(g, m, step(k), lib)
        return torch.ones(n, dtype=D) if lib is torch else np.ones(n)

    def moments(g, m, b, lib):
        act, _, _ = _fns(lib)
        if b < 2:
            return None
        p, t = pos(b), step(b)
        if p < T and p <= t:
            return act(h1(g, m, p, lib)) * act(h1(g, m, t, lib))
        if p == T + 1:
            return vt(g, m, t, lib) * act(h2(g, m, t, lib))
        if T + 2 <= p < 2 * T + 2 and p - (T + 2) <= t:
            return d2(g, m, p - (T + 2), lib) * d2(g, m, t, lib)
        return None
    return (mat, tr, (1.0,) * K, inputs, moments), dict(h2=h2, lay=lay)


def _run_muon(T, n, gen, keep=False, fns=_fns):
    """The executed program at width n: W (the one reused n x n matrix) through `torch_ops.linear`; g0, g1 ~ N(0, I_n)
    (the law of A1/√n); placeholder G-vars (never read) left at 0."""
    prog, _ = _prog_muon(T, fns)
    mat, tr, sig, inputs, _ = prog
    K = len(mat)
    w = torch.randn(n, n, generator=gen, dtype=D)
    g, m = [], []
    for k in range(K):
        m.append(_moment(prog, g, m, k, torch))
        if k < 2:
            g.append(torch.randn(n, generator=gen, dtype=D))
        elif mat[k] == 0:
            g.append(torch_ops.linear(sig[k] * inputs(g, m, k, n, torch), w, 1, 1, factor=1 / math.sqrt(n),
                                      transpose=tr[k]))
        else:
            g.append(torch.zeros(n, dtype=D))
    m.append(_moment(prog, g, m, K, torch))
    return (g, m, w) if keep else (g, m)


def _logistic(f):
    return torch.nn.functional.softplus(-f)


def _train_shipped(g0, v0, w0, T, act=torch.tanh, loss=_logistic, eps0=EPS0, mu=MU, eta=ETA):
    """T steps of the shipped EngineOptimizer: Muon on W (lr λ√n, eps ε0/√n, Nesterov μ), SGD on U, v (lr η n)."""
    n = g0.shape[0]
    U, v, W = (x.clone().requires_grad_(True) for x in (g0, v0, w0))
    opt = EngineOptimizer([
        dict(optimizer=_MIXED, params=[W], lr=LAM * math.sqrt(n), direction="muon", eps=eps0 / math.sqrt(n), momentum=mu,
             betas=(0.9, 0.99)),
        dict(optimizer=_MIXED, params=[U, v], lr=eta * n, direction="sgd", betas=(0.0, 0.0))])
    outs, dh2 = [], None
    for t in range(T + 1):
        h2 = torch_ops.linear(act(U), W, 1, 1, factor=1 / math.sqrt(n))
        f = (v * act(h2)).sum() / n
        outs.append(float(f.detach()))
        if t == 1:          # Muon's change of h2 on the current input: W_1 x_1/√n - W_0 x_1/√n
            dh2 = (h2 - torch_ops.linear(act(U), w0, 1, 1, factor=1 / math.sqrt(n))).detach()
        if t < T:
            opt.zero_grad()
            loss(f).backward()
            opt.step()
    return outs, dh2


def _stats(T, g, m, h2fn, lib):
    lay = _tsteps_layout(T)
    dh2 = h2fn(g, m, 1, lib) - g[lay["f"](1)]                  # −λ Σ (…) δ_s: Muon's change of h2_1
    taus = [_core(m, w, lay)[1] for w in range(T)]
    return ([m[lay["out"](t)] for t in range(T + 1)] + [m[lay["p"](0, 1)], m[lay["q"](0, 1)]] + taus
            + [float((dh2 ** 2).mean()), float((g[lay["b"](1)] ** 2).mean())])


def test_claims_statements():
    for claim in (MUON_ORTHOGONALISE_CORE, MUON_MLP_T_STEPS_EXECUTED, MUON_MLP_T_STEPS_LIMIT,
                  MUON_MLP_TRAINED_AVERAGES, MUON_MLP_T_STEPS_PIVOTS, MUON_EPS0_ONE_STEP,
                  MUON_EPS0_DEGENERATE_NO_LIMIT, MUON_TAU_ALTERNATIVE_NEEDED, MUON_EPS0_DEGENERATE_UNDETERMINED):
        assert claim.terms == () and claim.lean_scaling is None and claim.constants == ()
    assert "Ops.orthogonalise steps (ε0 / Real.sqrt n)" in MUON_ORTHOGONALISE_CORE.lean_identity
    assert "Programs.GenX.Muon.muState" in MUON_MLP_T_STEPS_EXECUTED.lean_identity
    ident = MUON_MLP_T_STEPS_LIMIT.lean_identity
    # the limit: no pivot or injectivity condition, τ*_w > 0 only as the ε0 = 0 alternative, degree-1 tests
    assert "NonDegenerateG" not in ident and "nzClip" not in ident and "Injective" not in ident
    assert "(0 < ε0 ∨ ∀ w < T, 0 < Programs.GenX.Muon.tauM" in ident and "Limits.PseudoLipschitz f L 1" in ident
    assert "Programs.GenX.Muon.nzExec ε0" in ident and "Programs.GenX.netOut act" in ident
    assert "0.0084" in MUON_MLP_T_STEPS_LIMIT.statement                    # the unit-singular-value caveat
    assert "Programs.GenX.Muon.trainQ" in MUON_MLP_TRAINED_AVERAGES.lean_identity
    # the pivot structure: τ*_w > 0 and tests of every degree under the round-2 hypotheses
    hyps, concl = MUON_MLP_T_STEPS_PIVOTS.lean_identity.split("μ ≠ -1 →", 1)
    assert "Function.Injective act" in hyps and "tauM" not in hyps
    assert "(∀ w < T, 0 < Programs.GenX.Muon.tauM" in concl and "Limits.PseudoLipschitz f L p" in concl
    # the ε0 = 0 counterexample: exact one step, no limit / limit 0, the τ alternative removed from the hypotheses of
    # `muon_mlp_t_steps_limit` (generated from the same strings), one limit program with three executed behaviours
    assert "Programs.GenX.Muon.muRun 0 ks id" in MUON_EPS0_ONE_STEP.lean_identity
    assert "nsPoly^[ks] 1" in MUON_EPS0_ONE_STEP.lean_identity
    no_limit = MUON_EPS0_DEGENERATE_NO_LIMIT.lean_identity
    assert "tauM 1 0" in no_limit and "¬ ∀ ε" in no_limit and "∀ ε0 : ℝ, 0 < ε0" in no_limit
    alt = MUON_TAU_ALTERNATIVE_NEEDED.lean_identity
    assert "(0 < ε0 ∨" not in alt and "tauM" not in alt
    assert all(h in alt for h in ("Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl → ",
                                  "(∃ B, ∀ x, |dact x| ≤ B) → 0 ≤ ε0 →"))
    undet = MUON_EPS0_DEGENERATE_UNDETERMINED.lean_identity
    assert "thetaStarG" in undet and "dl₂ 0 = 0" in undet and "fun x => -|x|" in undet


# The regime trained here, as data: Muon with rank-one updates (`Orthogonal(rank="one")`, the batch-size-1 Tensor Programs
# limit) on operators whose fans both grow (the hidden matrix), SGD elsewhere (input and readout layers, vectors).
_MIXED = Assignment([(both_fans_grow, Chain(Orthogonal(rank="one"), "muon_rank_one"), None),
                     (lambda _param, _geometry: True, SGD, None)],
                    "muon_hidden_sgd_edges")


def test_network_is_the_engines_muon_parameterization():
    """The trained network is the engine's derivation for the regime actually run (one mixed optimizer: rank-one Muon
    on the hidden matrix, SGD on the input and readout layers), multiplier-free gauge: init std 1, n^-1/2, n^-1 for
    W_in, W_h1, W_out; lr n, 1, n^-1; Muon eps 1. In the stored gauge of the test (W = √n W_h1, v = n W_out, U = W_in):
    U, W, v have iid N(0, 1) entries, lr η n on U, λ√n and eps ε0/√n on W, η n on v."""
    opt = _MIXED
    rules = parameterize(derive_for(mlp(act="tanh", biases=False), opt), opt)
    n = lambda p: Mono.of(width=p)  # noqa: E731
    expected = {"W_in": (Mono(), Mono(), n(1)), "W_h1": (Mono(), n(-0.5), Mono()), "W_out": (Mono(), n(-1), n(-1))}
    for name, (mult, init, lr) in expected.items():
        r = rules[name]
        assert (r.multiplier, r.init_std, r.lr) == (mult, init, lr), (name, r)
    assert rules["W_h1"].eps == Mono()


def test_orthogonalise_core_identity():
    """muon_orthogonalise_core (2): torch's orthogonalise of A C Bᵀ/(n√n) (eps ε0/√n) is A R Bᵀ/n, R from the
    normalised Gram matrices only; also for a generic C and for one step (1)."""
    gen = torch.Generator().manual_seed(3)
    for n, K in ((40, 3), (7, 2), (25, 5)):
        A = torch.randn(n, K, generator=gen, dtype=D)
        B = torch.randn(n, K, generator=gen, dtype=D)
        C = torch.randn(K, K, generator=gen, dtype=D)
        g = A @ C @ B.T / (n * math.sqrt(n))
        out = orthogonalise(g, eps=EPS0 / math.sqrt(n))
        P, Q = (A.T @ A / n).numpy(), (B.T @ B / n).numpy()
        R = torch.from_numpy(_core_iter(P, Q, C.numpy()))
        assert torch.allclose(out, A @ R @ B.T / n, atol=1e-12, rtol=1e-9), (n, K)
        # one step on an arbitrary core (no normalisation): nsStepMatrix (A R Bᵀ) = A nsCore(AᵀA, BᵀB, R) Bᵀ
        R0 = torch.randn(K, K, generator=gen, dtype=D) / n
        a, b, c = NEWTON_SCHULZ
        X = A @ R0 @ B.T
        S = X @ X.T
        step = a * X + (b * S + (c * S) @ S) @ X
        core = torch.from_numpy(_ns_core((A.T @ A).numpy(), (B.T @ B).numpy(), R0.numpy(), steps=1))
        assert torch.allclose(step, A @ core @ B.T, atol=1e-10, rtol=1e-9)


def test_program_is_shipped_muon_training():
    """muon_mlp_t_steps_executed: with the program's arrays as weights (U = g0, v = g1, W), the shipped EngineOptimizer
    (Muon on W, SGD on U, v; logistic loss) gives the program's outputs f_t = m[out(t)] at every step t ≤ T, and
    Muon's change of h2_1 equals the program's −λ Σ_s (Σ_r R_0[s,r] ⟨x_r, x_1⟩) δ_s."""
    T, n = 3, 96
    prog, fns = _prog_muon(T)
    lay = fns["lay"]
    g, m, w = _run_muon(T, n, torch.Generator().manual_seed(11), keep=True)
    outs, dh2 = _train_shipped(g[0], g[1], w, T)
    for t in range(T + 1):
        assert abs(outs[t] - m[lay["out"](t)]) < 1e-9, (t, outs[t], m[lay["out"](t)])
    assert torch.allclose(dh2, fns["h2"](g, m, 1, torch) - g[lay["f"](1)], atol=1e-9)
    assert abs(outs[T] - outs[0]) > 1e-2 and float(dh2.abs().mean()) > 1e-2       # training moves the network


def test_muon_limit_numeric():
    """muon_mlp_t_steps_limit (T = 2): outputs f_0..f_2, ⟨x_0, x_1⟩, ⟨δ_0, δ_1⟩, the Frobenius moments τ_0, τ_1, Muon's
    change of h2_1 (mean square) and ms(W_0ᵀ δ_1/√n) approach the limit row map (errors shrink like n^-1/2); the pivots
    NonDegenerateG needs (every use of W but the last) and τ*_w are positive (both proved in Lean); Muon's change of
    h2 has a nonzero limit (numerical only: the Θ(1) effect of the hidden update is not a Lean conclusion)."""
    T = T_MU
    prog, fns = _prog_muon(T)
    lay = fns["lay"]
    c, L, z, m = _limit_m(prog, samples=200_000)
    for k in [lay["f"](t) for t in range(T)] + [lay["b"](t) for t in range(T)]:
        assert L[k, k] > 0.05, (k, L[k, k])
    targets = np.array(_stats(T, z, m, fns["h2"], np))
    assert min(targets[T + 3:T + 3 + T]) > 0.05                           # τ*_w > 0
    # the limit update A R_w Bᵀ/n: singular values = NS image of the Nesterov input's normalised ones (claim caveat)
    delta, lo, hi = (float(NEWTON_SCHULZ_BAND.value(k)) for k in ("delta", "lo", "hi"))
    for w in range(T):
        P, Q, C = _grams(m, w, lay)
        R, tau = _core(m, w, lay)
        s_in = np.linalg.svd(_psd_sqrt(P) @ C @ _psd_sqrt(Q), compute_uv=False) / (math.sqrt(tau) + EPS0)
        s_out = np.linalg.svd(_psd_sqrt(P) @ R @ _psd_sqrt(Q), compute_uv=False)
        assert s_in.min() > delta and np.all((lo <= s_out) & (s_out <= hi)), (w, s_in, s_out)
    # step 1: the second direction is barely above the band's threshold (0.0084 in the claim text)
    assert s_in.min() < 0.02
    assert targets[T + 3 + T] > 1e-3                                       # Θ(1) Muon effect on h2
    assert abs(targets[T] - targets[0]) > 0.02                             # the output moves along training
    widths, seeds = (256, 1024, 2048), 4
    errors = []
    for width in widths:
        gen = torch.Generator().manual_seed(900 + width)
        sims = np.array([_stats(T, *_run_muon(T, width, gen), fns["h2"], torch) for _ in range(seeds)])
        errors.append(np.sqrt(np.mean((sims - targets) ** 2, axis=0)) / np.maximum(np.abs(targets), 0.1))
    errors = np.array(errors)
    assert np.all(errors[-1] < 0.12), errors
    assert np.all(errors[-1].mean() < errors[0].mean() / 2), errors
    # the shipped optimizer itself, at n = 256 and 1024: its outputs approach the limit outputs
    err_shipped = []
    for width in (256, 1024):
        gen = torch.Generator().manual_seed(1300 + width)
        runs = []
        for _ in range(4):
            g, _, w = _run_muon(T, width, gen, keep=True)
            runs.append(_train_shipped(g[0], g[1], w, T)[0])
        err_shipped.append(np.sqrt(np.mean((np.array(runs) - targets[:T + 1]) ** 2)))
    assert err_shipped[-1] < 0.05 and err_shipped[-1] < err_shipped[0], err_shipped


def test_non_injective_activation_limit_shipped():
    """muon_mlp_t_steps_limit beyond the old pivot hypotheses: act = silu (not injective, act' bounded), ε0 > 0. The
    shipped optimizer's outputs approach the program's limit (errors shrink with n) and are rejected by a mutated
    limit (Muon's lr 2λ in the program)."""
    T = T_MU
    act = torch.nn.functional.silu
    targets = np.array([_limit_m(_prog_muon(T, _fns_silu)[0], samples=200_000)[3][_tsteps_layout(T)["out"](t)]
                        for t in range(T + 1)])
    mutant = np.array([_limit_m(_prog_muon(T, _fns_silu, lam=2 * LAM)[0], samples=200_000)[3][_tsteps_layout(T)["out"](t)]
                       for t in range(T + 1)])
    assert abs(targets[T] - targets[0]) > 0.02                             # the output moves along training
    errs = []
    for width in (256, 1024):
        gen = torch.Generator().manual_seed(1700 + width)
        runs = []
        for _ in range(4):
            g, _, w = _run_muon(T, width, gen, keep=True, fns=_fns_silu)
            runs.append(_train_shipped(g[0], g[1], w, T, act=act)[0])
        errs.append(np.sqrt(np.mean((np.array(runs) - targets) ** 2)))
    err_mut = np.sqrt(np.mean((np.array(runs) - mutant) ** 2))
    assert errs[-1] < 0.05 and errs[-1] < errs[0], errs
    assert err_mut > 3 * errs[-1], (err_mut, errs)


def test_tau_condition_is_needed_at_eps0_zero():
    """Why `muon_mlp_t_steps_limit` asks ε0 > 0 or τ*_w > 0: with the squared loss and target 0, f*_0 = 0, so the
    gradient vanishes in the limit (τ*_0 = 0). At ε0 = 0 Muon normalises it anyway: W moves by Θ(1) along the sign of
    f_0, so f_1 keeps a random sign across seeds and |f_1| does not shrink with n. At ε0 > 0 the update vanishes as
    n → ∞, but only once ε0 beats the Newton-Schulz gain a^ks ≈ 485 on the normalised gradient (singular value ≈
    |f_0|/ε0 ~ n^-1/2/ε0): ε0 = 30 and 100 are still partly saturated at n ≤ 1024 and ε0 = 300 sits at a cancellation
    (the update nearly undoes f_0, rms f_1 0.0077 at n = 128 and 1024 alike, 6 nets), so neither is a clean proxy. ε0 = 1000
    is: Newton-Schulz is in its linear regime from n = 128 on, the update is ∝ f_0/ε0 (about a quarter of f_0), and
    the n → ∞ limit f_1 → 0 is read off at n = 128 → 1024. The setting is the proved witness of
    `muon_eps0_degenerate_no_limit`: μ = 0, act = id, η = 0 (U and v frozen), x0 = (1, 0). Deterministic: rms f_1
    (24 nets at 128, 8 at 1024) is 0.0633 → 0.0285 at ε0 = 1000, ratio 0.45 against the threshold 0.6 (n^-1/2 gives
    0.35; the worst of five other seed families is 0.47), and Muon's own change f_1 - f_0 shrinks by 0.42; at ε0 = 0
    rms f_1 is 0.28 → 0.31, ratio 1.10 against 0.9. The last assert compares ε0 = 1000 with ε0 = 0 at n = 1024: measured
    0.092 against 0.2 (2.2x margin; the first version of this test used 0.4). Nets per width differ because a width-1024
    Muon run (Newton-Schulz on 1024-wide matrices) is far more expensive than a width-128 one: 8 nets keep it bounded,
    and the cheap width 128 gets 24 to lower the sampling noise of its rms (relative ~ 1/√(2k) for k nets), the
    reference of every shrinkage ratio."""
    nets_per_width, rms, update = {128: 24, 1024: 8}, {}, {}
    for width, count in nets_per_width.items():
        gen = torch.Generator().manual_seed(2024)
        nets = [_run_muon(1, width, gen, keep=True) for _ in range(count)]
        for e in (0.0, 1000.0):
            outs = np.array([_train_shipped(g[0], g[1], w, 1, act=lambda x: x, loss=lambda f: 0.5 * f ** 2, eps0=e,
                                            mu=0.0, eta=0.0)[0] for g, _, w in nets])
            rms[width, e] = float(np.sqrt(np.mean(outs[:, 1] ** 2)))
            update[width, e] = float(np.sqrt(np.mean((outs[:, 1] - outs[:, 0]) ** 2)))
            if e == 0.0:
                assert np.abs(outs[:, 1]).min() > 0.1 and outs[:, 1].min() < 0 < outs[:, 1].max(), (width, outs)
    assert rms[1024, 0.0] > 0.9 * rms[128, 0.0], rms                    # does not concentrate
    assert rms[1024, 1000.0] < 0.6 * rms[128, 1000.0] and rms[1024, 1000.0] < 0.2 * rms[1024, 0.0], rms
    assert update[1024, 1000.0] < 0.6 * update[128, 1000.0], update      # not only f_0's own n^-1/2
