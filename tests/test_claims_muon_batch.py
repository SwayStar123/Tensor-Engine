"""Area MuonBatch: T executed Muon steps with a batch of B inputs per step on the n x n hidden matrix of an MLP at the
infinite-width limit, tensor_engine/claims/muon_batch.py.

No engine rule computes from these claims (no exponent reading). The tests check the proved statements numerically,
float64 on CPU:
  * `muon_batch_gradient`: torch autograd of the batch-mean loss with distinct per-sample losses (labels y_b, weights
    w_b) equals the Lean backward maps (δh2_b = ℓ'_b(f_b) v act'(h2_b), δx1_b = Wᵀ δh2_b/√n, batch means `bGradW`,
    `bGradU`, `bGradV`);
  * `muon_batch_executed`: the NETSOR⊤+ program (a transcription of `Programs.GenX.MuonBatch.muPhi` / `muPsi`, run with
    the executed op `torch_ops.linear`) gives the outputs on every training input of T training steps of the shipped
    `EngineOptimizer` (direction "muon" on W with lr λ√n, eps ε0/√n, Nesterov momentum μ; "sgd" on U and v with lr η n)
    on the batch-mean loss at every step, up to rounding;
  * `muon_batch_limit`: the outputs, the Frobenius moments τ_w of the Nesterov inputs approach the Monte Carlo limit row
    map, errors shrinking with the width; the limit update's singular values lie in the Newton-Schulz band when the
    input's exceed the threshold;
  * `muon_batch_pivots`: the pivots (proved nonzero in Lean under the input condition) and τ*_w (proved positive) are
    positive; identical inputs (singular Gram matrix) give a zero pivot (why the pivot claim states an input condition,
    which the limit does not need); B = 3 > d = 2 linearly dependent inputs (nonzero, pairwise distinct up to sign) give
    nonzero pivots, x_1 = −x_0 a zero one.
The network is the engine's Muon μP parameterization of the hidden matrix (lr and eps width-independent on the
effective weight W/√n: `calculus.MUON`), with the engine's SGD μP exponents on U and v; the update has rank ≤ T B
(a constant), the engine's `Orthogonal(rank="one")` regime. "Shipped optimizer" means `EngineOptimizer`'s free path
(no sphere). That this network is the engine's derivation for the regime run (the mixed
optimizer `_MIXED`: rank-capped Muon on the hidden matrix, SGD on the input and readout layers; multiplier-free gauge
init std 1, n^-1/2, n^-1, lr n, 1, n^-1, Muon eps 1) is checked by `test_network_is_the_engines_muon_parameterization`.
"""
import math

import numpy as np
import torch

from tensor_engine import ADAM, Mono, derive_for, parameterize, torch_ops
from tensor_engine.calculus import SGD, Assignment, Chain, Orthogonal
from tensor_engine.claims import (MUON_BATCH_EXECUTED, MUON_BATCH_GRADIENT, MUON_BATCH_LIMIT, MUON_BATCH_PIVOTS,
                                  MUON_BATCH_WITNESS, NEWTON_SCHULZ_BAND)
from tensor_engine.model_zoo.models import mlp
from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS
from tensor_engine.param_geometry import both_fans_grow
from tensor_engine.torch_optim import EngineOptimizer

from tests.conftest import torch_threads
from .tp_programs import _lib_fns as _fns
from .tp_helpers import _cls_g, _limit_m, _moment


D = torch.float64
T_B, B_B = 2, 2
MU, ETA, LAM, EPS0 = 0.5, 0.5, 0.5, 0.05
KS = NEWTON_SCHULZ_STEPS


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


def _psd_sqrt(S):
    """The PSD square root of a symmetric PSD matrix (eigenvalues clipped at 0)."""
    e, v = np.linalg.eigh(S)
    return v @ np.diag(np.sqrt(np.clip(e, 0, None))) @ v.T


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
XS = np.array([[1.0, 0.3, -0.2], [-0.4, 0.9, 0.5]])          # B = 2 inputs in R^3 (Gram matrix nonsingular)


def _batch_layout(T, B, d):
    """The instruction layout of `Programs.GenX.MuonBatch.Lay` (Layout.lean): e = d + 1 initial instructions,
    S = T B training columns, S + B blocks of 2S + 3."""
    e, S = d + 1, T * B
    nb, bsz = S + B, 2 * S + 3
    return dict(e=e, S=S, nb=nb, bsz=bsz, K=e + bsz * nb, f=lambda t: e + S + bsz * t,
                b=lambda t: e + 2 * S + 2 + bsz * t, out=lambda t: e + S + 1 + bsz * t,
                p=lambda r, t: e + r + bsz * t, q=lambda r, t: e + S + 2 + r + bsz * t,
                pos=lambda k: (k - e) % bsz, step=lambda k: (k - e) // bsz)


def _prog_batch(T=T_B, B=B_B, X=XS):
    """The batch Muon program (`muPhi`, `muPsi` with `h1B`, `h2B`, `vB`, `d2B`, `coreB`; nz = nzExec ε0): layout of
    `Lay.tMat`, `Lay.tTr`. Row functions are memoised per program (they read earlier G-vars and moments only)."""
    d = X.shape[1]
    lay = _batch_layout(T, B, d)
    e, S, K, pos, step = lay["e"], lay["S"], lay["K"], lay["pos"], lay["step"]
    f_, b_, out, p_, q_ = lay["f"], lay["b"], lay["out"], lay["p"], lay["q"]
    is_w = [k >= e and (pos(k) == S or (pos(k) == 2 * S + 2 and step(k) < S)) for k in range(K)]
    mat = tuple(0 if is_w[k] else k + 1 for k in range(K))
    tr = tuple(k >= e and pos(k) == 2 * S + 2 and step(k) < S for k in range(K))
    ker = X @ X.T
    cache = {}

    def memo(key, make):
        if key not in cache:
            cache[key] = make()
        return cache[key]

    def grams(m, w):
        """(P̂, Q̂, C) of step w (`gdB`, `gxB`, `nestB`) over the N_w = (w + 1) B columns."""
        N = (w + 1) * B
        P = np.array([[m[q_(min(r, s), max(r, s))] for s in range(N)] for r in range(N)])
        Q = np.array([[m[p_(min(r, s), max(r, s))] for s in range(N)] for r in range(N)])
        C = np.diag([(1 / B) * ((1 + MU) if s // B == w else MU ** (w - s // B + 1)) for s in range(N)])
        return P, Q, C

    def core(m, w):
        P, Q, C = grams(m, w)
        return memo(("core", w), lambda: _core_iter(P, Q, C, EPS0))

    def h1(g, m, p, lib):
        act, dact, _ = _fns(lib)

        def make():
            t, b = divmod(p, B)
            val = sum(X[b, k] * g[k] for k in range(d))
            for w in range(t):
                for a in range(B):
                    col = w * B + a
                    corr = 0 * g[0]
                    for w2 in range(w):
                        R = core(m, w2)
                        for r in range((w2 + 1) * B):
                            corr = corr + sum(R[s, r] * m[q_(s, col)] for s in range((w2 + 1) * B)) \
                                * act(h1(g, m, r, lib))
                    val = val - ETA / B * ker[a, b] * (g[b_(col)] - LAM * corr) * dact(h1(g, m, col, lib))
            return val
        return memo(("h1", p), make)

    def h2(g, m, p, lib):
        def make():
            corr = 0 * g[0]
            for w in range(p // B):
                R = core(m, w)
                for s in range((w + 1) * B):
                    corr = corr + sum(R[s, r] * m[p_(r, p)] for r in range((w + 1) * B)) * d2(g, m, s, lib)
            return g[f_(p)] - LAM * corr
        return memo(("h2", p), make)

    def vt(g, m, p, lib):
        act, _, dl = _fns(lib)
        return memo(("v", p), lambda: g[d] - ETA / B * sum(
            (dl(m[out(s)]) * act(h2(g, m, s, lib)) for s in range((p // B) * B)), 0 * g[0]))

    def d2(g, m, p, lib):
        _, dact, dl = _fns(lib)
        return memo(("d2", p), lambda: dl(m[out(p)]) * vt(g, m, p, lib) * dact(h2(g, m, p, lib)))

    def inputs(g, m, k, n, lib):
        act, _, _ = _fns(lib)
        if k >= e and pos(k) == S:
            return act(h1(g, m, step(k), lib))
        if k >= e and pos(k) == 2 * S + 2 and step(k) < S:
            return d2(g, m, step(k), lib)
        return torch.ones(n, dtype=D) if lib is torch else np.ones(n)

    def moments(g, m, b, lib):
        act, _, _ = _fns(lib)
        if b < e:
            return None
        ps, st = pos(b), step(b)
        if ps < S and ps <= st:
            return act(h1(g, m, ps, lib)) * act(h1(g, m, st, lib))
        if ps == S + 1:
            return vt(g, m, st, lib) * act(h2(g, m, st, lib))
        if S + 2 <= ps < 2 * S + 2 and ps - (S + 2) <= st:
            return d2(g, m, ps - (S + 2), lib) * d2(g, m, st, lib)
        return None
    return (mat, tr, (1.0,) * K, inputs, moments), dict(lay=lay, grams=grams, core=core, B=B, d=d)


def _run_batch(prog, n, gen, keep=False):
    """The executed program at width n: W (the one reused n x n matrix) through `torch_ops.linear`; the first d + 1
    G-vars ~ N(0, I_n) (the law of A_k 1/√n); placeholder G-vars (never read) left at 0."""
    mat, tr, sig, inputs, _ = prog
    K = len(mat)
    e = _batch_layout(T_B, B_B, XS.shape[1])["e"]
    w = torch.randn(n, n, generator=gen, dtype=D)
    g, m = [], []
    for k in range(K):
        m.append(_moment(prog, g, m, k, torch))
        if k < e:
            g.append(torch.randn(n, generator=gen, dtype=D))
        elif mat[k] == 0:
            g.append(torch_ops.linear(sig[k] * inputs(g, m, k, n, torch), w, 1, 1, factor=1 / math.sqrt(n),
                                      transpose=tr[k]))
        else:
            g.append(torch.zeros(n, dtype=D))
    m.append(_moment(prog, g, m, K, torch))
    return (g, m, w) if keep else (g, m)


def _train_shipped(g, w, T=T_B, X=XS):
    """T steps of the shipped EngineOptimizer on the batch-mean loss: Muon on W (lr λ√n, eps ε0/√n, Nesterov μ), SGD on
    U = [g_0 .. g_(d−1)] and v = g_d (lr η n). Returns f_b after t steps, t = 0..T."""
    n, d = g[0].shape[0], X.shape[1]
    U = torch.stack([g[k] for k in range(d)], dim=1).clone().requires_grad_(True)
    v, W = g[d].clone().requires_grad_(True), w.clone().requires_grad_(True)
    Xt = torch.tensor(X, dtype=D)
    opt = EngineOptimizer([
        dict(optimizer=ADAM, params=[W], lr=LAM * math.sqrt(n), direction="muon", eps=EPS0 / math.sqrt(n), momentum=MU,
             betas=(0.9, 0.99)),
        dict(optimizer=ADAM, params=[U, v], lr=ETA * n, direction="sgd", betas=(0.0, 0.0))])
    outs = []
    for t in range(T + 1):
        fs = []
        for b in range(X.shape[0]):
            h2 = torch_ops.linear(torch.tanh(U @ Xt[b]), W, 1, 1, factor=1 / math.sqrt(n))
            fs.append((v * torch.tanh(h2)).sum() / n)
        outs.append([float(f.detach()) for f in fs])
        if t < T:
            opt.zero_grad()
            sum(torch.nn.functional.softplus(-f) for f in fs).div(len(fs)).backward()
            opt.step()
    return outs


def _taus(prog, fns, m, T=T_B):
    lay = fns["lay"]
    return [float(np.trace(C.T @ P @ C @ Q)) for P, Q, C in (fns["grams"](m, w) for w in range(T))] if lay else []


def _stats(prog, fns, g, m, T=T_B, B=B_B):
    lay = fns["lay"]
    return ([m[lay["out"](t * B + b)] for t in range(T + 1) for b in range(B)] + [m[lay["p"](0, 1)], m[lay["q"](0, 1)]]
            + _taus(prog, fns, m, T))


def test_claims_statements():
    for claim in (MUON_BATCH_GRADIENT, MUON_BATCH_EXECUTED, MUON_BATCH_LIMIT, MUON_BATCH_PIVOTS, MUON_BATCH_WITNESS):
        assert claim.terms == () and claim.lean_scaling is None and claim.constants == ()
    assert "Programs.GenX.MuonBatch.bGradW C act dact dl W U v i j" in MUON_BATCH_GRADIENT.lean_identity
    assert "Programs.GenX.MuonBatch.muState" in MUON_BATCH_EXECUTED.lean_identity
    ident = MUON_BATCH_LIMIT.lean_identity
    # the limit: no input, pivot or injectivity condition; τ*_w > 0 only as the ε0 = 0 alternative; degree-1 tests
    assert "C.ker" not in ident and "FwdCond" not in ident and "Injective" not in ident
    assert "NonDegenerateG" not in ident and "nzClip" not in ident
    assert "(0 < ε0 ∨ ∀ w < C.T, 0 < Programs.GenX.MuonBatch.tauB" in ident
    assert "Limits.PseudoLipschitz f L 1" in ident
    assert "Programs.GenX.Muon.nzExec ε0" in ident and "BatchLimit.netOut act" in ident
    assert f"≥ {NEWTON_SCHULZ_BAND.value('delta')} =" in MUON_BATCH_LIMIT.statement     # the band's own threshold
    # the pivot structure: the input condition gives τ*_w > 0 and tests of every degree
    piv = MUON_BATCH_PIVOTS.lean_identity
    hyps, concl = piv.split("μ ≠ -1 →", 1)
    assert "FwdCond C act dact" in hyps and "tauB" not in hyps
    assert "(∀ w (hd_step_index : w < C.T), 0 < Programs.GenX.MuonBatch.tauB" in concl and "Limits.PseudoLipschitz f L p" in concl
    # non-vacuity: every T and B >= 1 has a configuration with a nonsingular Gram matrix (the standard basis) and
    # tanh / logistic meet the activation hypotheses
    assert "∀ T B : ℕ, ∀ (hr_at_least_one_term : 0 < B),\n  ∃ C" in MUON_BATCH_WITNESS.lean_identity
    X = np.eye(5)
    assert abs(np.linalg.det(X @ X.T) - 1) < 1e-12


def test_backward_maps_are_batch_mean_gradients():
    """muon_batch_gradient: autograd of (1/B) Σ_b ℓ_b(f(x_b)) with distinct per-sample losses ℓ_b(f) = w_b
    softplus(−y_b f) equals the batch means of the per-sample backward maps with ℓ'_b = `dl b`."""
    n, d, B = 9, 3, 4
    gen = torch.Generator().manual_seed(5)
    X = torch.randn(B, d, generator=gen, dtype=D)
    ys, ws = (1.0, -1.0, 2.0, -0.5), (1.0, 0.5, 2.0, 1.5)
    U, W, v = (torch.randn(*s, generator=gen, dtype=D).requires_grad_(True) for s in ((n, d), (n, n), (n,)))
    sn = math.sqrt(n)
    fs = []
    for b in range(B):
        h2 = torch_ops.linear(torch.tanh(U @ X[b]), W, 1, 1, factor=1 / sn)
        fs.append((v * torch.tanh(h2)).sum() / n)
    sum(w * torch.nn.functional.softplus(-y * f) for w, y, f in zip(ws, ys, fs)).div(B).backward()
    gW, gU, gV = torch.zeros(n, n, dtype=D), torch.zeros(n, d, dtype=D), torch.zeros(n, dtype=D)
    with torch.no_grad():
        for b in range(B):
            h1 = U @ X[b]
            h2 = W @ torch.tanh(h1) / sn
            f = (v * torch.tanh(h2)).sum() / n
            dl = -ws[b] * ys[b] / (1 + torch.exp(ys[b] * f))
            delta2 = dl * v * (1 - torch.tanh(h2) ** 2)                      # netDelta2
            dx1 = W.T @ delta2 / sn                                           # netDx1
            gW += torch.outer(delta2, torch.tanh(h1)) / (n * sn) / B          # netGradW
            gU += torch.outer(dx1 * (1 - torch.tanh(h1) ** 2), X[b]) / n / B  # netGradU
            gV += dl * torch.tanh(h2) / n / B                                 # netGradV
    assert torch.allclose(W.grad, gW, atol=1e-14) and torch.allclose(U.grad, gU, atol=1e-14)
    assert torch.allclose(v.grad, gV, atol=1e-14)


def test_program_is_shipped_muon_training():
    """muon_batch_executed: with the program's arrays as weights (U = [g_0, g_1, g_2], v = g_3, W), the shipped
    EngineOptimizer (Muon on W, SGD on U, v; logistic loss, batch mean over B = 2 inputs) gives the program's outputs
    f_(tB+b) = m[out(tB+b)] on every training input at every step t ≤ T."""
    T, n = T_B, 48
    prog, fns = _prog_batch()
    lay = fns["lay"]
    g, m, w = _run_batch(prog, n, torch.Generator().manual_seed(11), keep=True)
    with torch_threads(1):                           # small matrices: many threads are far slower on a loaded machine
        outs = _train_shipped(g, w)
    for t in range(T + 1):
        for b in range(B_B):
            assert abs(outs[t][b] - m[lay["out"](t * B_B + b)]) < 1e-9, (t, b)
    assert abs(outs[T][0] - outs[0][0]) > 1e-2                                 # training moves the network


def test_muon_batch_limit_numeric():
    """muon_batch_limit (T = 2, B = 2): the outputs f_(t,b), ⟨x_0, x_1⟩, ⟨δ_0, δ_1⟩ and the Frobenius moments τ_0, τ_1
    approach the limit row map (errors shrink with the width); the pivots NonDegenerateG needs (every use of W but the
    last) and τ*_w are positive (`muon_batch_pivots`, proved for a nonsingular Gram matrix); the limit update's singular
    values lie in the Newton-Schulz band; with identical inputs (singular Gram matrix) the pivot of the second forward use is
    zero."""
    T, B = T_B, B_B
    prog, fns = _prog_batch()
    lay = fns["lay"]
    c, L, z, m = _limit_m(prog, samples=40_000)
    S, nb = lay["S"], lay["nb"]
    # every use of W but the last: forward p < nb − 1, transposed p < S
    for p in range(nb - 1):
        assert L[lay["f"](p), lay["f"](p)] > 0.02, (p, L[lay["f"](p), lay["f"](p)])
    for p in range(S):
        assert L[lay["b"](p), lay["b"](p)] > 0.02, (p, L[lay["b"](p), lay["b"](p)])
    targets = np.array(_stats(prog, fns, z, m))
    taus = targets[-T:]
    assert taus.min() > 0.01                                               # τ*_w > 0
    # the limit update A R_w Bᵀ/n: singular values = NS image of the Nesterov input's normalised ones (claim caveat)
    for w in range(T):
        P, Q, C = fns["grams"](m, w)
        R = fns["core"](m, w)
        tau = float(np.trace(C.T @ P @ C @ Q))
        s_in = np.linalg.svd(_psd_sqrt(P) @ C @ _psd_sqrt(Q), compute_uv=False) / (math.sqrt(tau) + EPS0)
        s_out = np.linalg.svd(_psd_sqrt(P) @ R @ _psd_sqrt(Q), compute_uv=False)
        above = s_in > float(NEWTON_SCHULZ_BAND.value("delta"))
        assert np.all((0.68 <= s_out[above]) & (s_out[above] <= 1.21)), (w, s_in, s_out)
    assert abs(targets[(T) * B] - targets[0]) > 0.02                       # the output moves along training
    widths, seeds = (128, 512, 1024), 4
    errors = []
    for width in widths:
        gen = torch.Generator().manual_seed(900 + width)
        sims = []
        for _ in range(seeds):
            p2, f2 = _prog_batch()
            sims.append(_stats(p2, f2, *_run_batch(p2, width, gen)))
        sims = np.array(sims)
        errors.append(np.sqrt(np.mean((sims - targets) ** 2, axis=0)) / np.maximum(np.abs(targets), 0.1))
    errors = np.array(errors)
    assert np.all(errors[-1] < 0.15), errors
    assert errors[-1].mean() < errors[0].mean() / 1.5, errors


def test_singular_gram_gives_zero_pivot():
    """Why `muon_batch_pivots` needs an input condition (`muon_batch_limit` does not): with x_1 = x_0 the two forward
    uses of W in step 0 have the same input (h1_(0,1) = h1_(0,0)), so the limit pivot of the second one is zero."""
    X = np.array([[1.0, 0.3, -0.2], [1.0, 0.3, -0.2]])
    prog, fns = _prog_batch(X=X)
    lay = fns["lay"]
    c, L, z, m = _limit_m(prog, samples=20_000)
    assert L[lay["f"](0), lay["f"](0)] > 0.05                                # the first use is fine
    assert L[lay["f"](1), lay["f"](1)] < 1e-6                                # the second is the same input
    assert [k for k in range(len(prog[0])) if _cls_g(prog[0], prog[1], k) == _cls_g(prog[0], prog[1], lay["f"](0))][:2] \
        == [lay["f"](0), lay["f"](1)]


def _w_pivots(X, B, seed):
    """The limit pivots the nondegeneracy reads (forward uses p < nb − 1, transposed p < S), Monte Carlo."""
    prog, fns = _prog_batch(B=B, X=X)
    lay = fns["lay"]
    _, L, _, _ = _limit_m(prog, samples=20_000, seed=seed)
    return np.array([L[lay["f"](p), lay["f"](p)] for p in range(lay["nb"] - 1)]
                    + [L[lay["b"](p), lay["b"](p)] for p in range(lay["S"])])


def test_dependent_inputs_give_nonzero_pivots():
    """`muon_batch_pivots`: every pivot the nondegeneracy reads is nonzero for linearly dependent inputs, both
    B = 3 > d = 2 ((1, 0), (0, 1), (1, 1)) and the Lean witness d = 1, x_b = b + 1. Thresholds come from two nulls: the
    Monte Carlo noise (two seeds; each pivot must exceed 5 times their difference) and exact dependence (x_1 = −x_0:
    tanh(h1_1) = −tanh(h1_0), whose forward pivot sits at roundoff, the witness' pivots 10^4 times above it)."""
    null = abs(_w_pivots(np.array([[1.0, 0.3, -0.2], [-1.0, -0.3, 0.2]]), 2, 0)[1])
    assert null < 1e-6, null
    for X in (np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), np.array([[1.0], [2.0]])):
        assert abs(np.linalg.det(X @ X.T)) < 1e-12
        p1, p2 = _w_pivots(X, len(X), 0), _w_pivots(X, len(X), 1)
        assert np.all(np.minimum(p1, p2) > 5 * np.abs(p1 - p2)), (p1, p2)
        assert np.all(np.minimum(p1, p2) > 1e4 * null), (p1, null)

def _net(n, gen):
    """The width-n weights W, U, v of the hidden-matrix MLP, N(0, 1) entries (the draws of the program's run)."""
    w = torch.randn(n, n, generator=gen, dtype=D)
    return torch.randn(n, generator=gen, dtype=D), torch.randn(n, generator=gen, dtype=D), w


def _train_shipped_mlp(g0, v0, w0, T, act, loss, eps0, mu, eta):
    """T steps of the shipped EngineOptimizer on a one-input MLP: Muon on W (lr λ√n, eps ε0/√n, Nesterov μ), SGD on U, v
    (lr η n). Returns f after t steps, t = 0..T."""
    n = g0.shape[0]
    U, v, W = (x.clone().requires_grad_(True) for x in (g0, v0, w0))
    opt = EngineOptimizer([
        dict(optimizer=_MIXED, params=[W], lr=LAM * math.sqrt(n), direction="muon", eps=eps0 / math.sqrt(n), momentum=mu,
             betas=(0.9, 0.99)),
        dict(optimizer=_MIXED, params=[U, v], lr=eta * n, direction="sgd", betas=(0.0, 0.0))])
    outs = []
    for t in range(T + 1):
        f = (v * act(torch_ops.linear(act(U), W, 1, 1, factor=1 / math.sqrt(n)))).sum() / n
        outs.append(float(f.detach()))
        if t < T:
            opt.zero_grad()
            loss(f).backward()
            opt.step()
    return outs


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
        nets = [_net(width, gen) for _ in range(count)]
        for e in (0.0, 1000.0):
            outs = np.array([_train_shipped_mlp(g0, v0, w, 1, act=lambda x: x, loss=lambda f: 0.5 * f ** 2, eps0=e,
                                            mu=0.0, eta=0.0) for g0, v0, w in nets])
            rms[width, e] = float(np.sqrt(np.mean(outs[:, 1] ** 2)))
            update[width, e] = float(np.sqrt(np.mean((outs[:, 1] - outs[:, 0]) ** 2)))
            if e == 0.0:
                assert np.abs(outs[:, 1]).min() > 0.1 and outs[:, 1].min() < 0 < outs[:, 1].max(), (width, outs)
    assert rms[1024, 0.0] > 0.9 * rms[128, 0.0], rms                    # does not concentrate
    assert rms[1024, 1000.0] < 0.6 * rms[128, 1000.0] and rms[1024, 1000.0] < 0.2 * rms[1024, 0.0], rms
    assert update[1024, 1000.0] < 0.6 * update[128, 1000.0], update      # not only f_0's own n^-1/2
