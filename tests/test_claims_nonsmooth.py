"""Area NonSmooth: Tensor Programs limits with relu (relu' = 1[x > 0], torch's backward), tensor_engine/claims/nonsmooth.py.

No engine rule computes from these claims (no exponent reading). The tests check the proved statements numerically,
float64 on CPU, with the executed ops (`torch_ops.linear` at factor 1/sqrt(n), `torch_ops.act(·, "relu")`):
  * `netsor_relu_mlp_init` / `netsor_gia_diagonal_limit`: a deep relu MLP at init, forward and backward of the readout
    (D = 3 hidden n x n layers): the program's backward G-vars ARE torch autograd's backprop of n·⟨v, relu(h^D)⟩_n;
    the mean square of every G-var approaches ℓ_c² (forward s0² (σw²/2)^l, backward (σw²/2)^(j+1): E relu'(Z)² = 1/2),
    the fraction of positive coordinates approaches 1/2, and the Ż (gradient-independence) correlations vanish,
    errors shrinking with n;
  * `netsor_relu_mlp_t_steps` / `netsor_piecewise_master_theorem`: round 2's T-step program (T = 2) with relu: the
    program IS T executed μP SGD steps (torch autograd with relu), and its outputs f_0..f_T, update inner products and
    G-var averages approach the Monte Carlo limit row map (`Programs.GenX.zG`, `thetaStarG`, transcribed), errors
    shrinking with n; the pivots the claim proves nonzero (NonDegenerateG, the last forward use) are positive;
  * `nonsmooth_no_atom`: in the limit row map the kinks h1_1, h1_2, h2_0, h2_1 of the training program have a bounded
    density at 0 (P(|h| < δ)/δ stays bounded as δ -> 0), while a variable with an atom does not;
  * a sanity check outside the claims (no claim is about smoothing): the executed backward pass with relu'
    replaced by a ramp of width δ approaches the relu one in mean square as δ -> 0.
"""
import math

import numpy as np
import pytest
import torch

from tensor_engine import torch_ops
from tensor_engine.claims import (NETSOR_GIA_DIAGONAL_LIMIT, NETSOR_PIECEWISE_MASTER_FROZEN,
                                  NETSOR_PIECEWISE_MASTER_THEOREM, NETSOR_PIECEWISE_RANK_STABLE, NETSOR_RELU_MLP_INIT,
                                  NETSOR_RELU_MLP_T_STEPS, NONSMOOTH_NO_ATOM)

pytestmark = pytest.mark.on_change("tensor_engine/claims/nonsmooth.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")

DT = torch.float64


def _relu_t(x):
    return torch_ops.act(x, "relu")


def _drelu_t(x):
    return (x > 0).to(x.dtype)


def test_claims_have_no_exponent_reading():
    for c in (NONSMOOTH_NO_ATOM, NETSOR_PIECEWISE_MASTER_THEOREM, NETSOR_PIECEWISE_RANK_STABLE,
              NETSOR_PIECEWISE_MASTER_FROZEN, NETSOR_GIA_DIAGONAL_LIMIT, NETSOR_RELU_MLP_INIT, NETSOR_RELU_MLP_T_STEPS):
        assert c.terms == () and c.lean_scaling is None
    assert "KinksOK" in NETSOR_PIECEWISE_MASTER_THEOREM.lean_identity
    # rank stability and the frozen route: no pivot hypothesis, only no atom (and moment-free degenerate inputs)
    general, witness = NETSOR_PIECEWISE_RANK_STABLE.lean_identity.strip().split(") ∧\n(", 1)
    for identity in (general, NETSOR_PIECEWISE_MASTER_FROZEN.lean_identity):
        assert "KinksOK" in identity and "NonDegenerate" not in identity
    assert general.endswith(
        "Programs.GenX.RankStableG mat tr σ (Programs.GenX.NonSmooth.pwFun eφ) (Programs.GenX.NonSmooth.pwFun eψ) K")
    assert "DegMomentFree" in general
    # the witness: inputs equal exactly off {g0 = 0}, every hypothesis, a zero limit pivot, NonDegenerateG fails
    ns = "Programs.GenX.NonSmooth"
    prog = f"{ns}.aeMat (fun _ => false) (fun _ => 1) ({ns}.pwFun {ns}.aePhiE) ({ns}.pwFun {ns}.mlpPsiE)"
    flat = " ".join(witness.split())
    for part in (f"(∀ u : Fin 2 → ℝ, {ns}.pwFun {ns}.aePhiE 2 0 u = {ns}.pwFun {ns}.aePhiE 1 0 "
                 "(fun c => u (Fin.castLE one_le_two c)) ↔ u 0 ≠ 0) ∧",
                 f"{ns}.PWF {ns}.aePhiE ∧ {ns}.PWF {ns}.mlpPsiE ∧",
                 f"{ns}.KinksOK {ns}.aeMat (fun _ => false) (fun _ => 1) {ns}.aePhiE {ns}.mlpPsiE 4 ∧",
                 f"Programs.GenX.DegMomentFree {prog} 4 ∧",
                 f"Programs.cholRec (Programs.cls {ns}.aeMat (fun _ => false)) (Programs.GenX.gramG {ns}.aeMat "
                 f"(fun _ => false) (fun _ => 1) ({ns}.pwFun {ns}.aePhiE) 2 (Programs.GenX.thetaStarG {prog} 4 2)) "
                 "2 2 = 0 ∧",
                 f"¬ Programs.GenX.NonDegenerateG {prog} 4 ∧"):
        assert part in flat, part
    assert flat.endswith(f"Programs.GenX.RankStableG {prog} 4)")
    assert "RankStableG" not in NETSOR_PIECEWISE_MASTER_FROZEN.lean_identity
    assert "Limits.PseudoLipschitz f L 1" in NETSOR_PIECEWISE_MASTER_FROZEN.lean_identity
    # the T-step instance: hypotheses ℓ' Lipschitz and never 0, η ≠ 0; NonDegenerateG is a CONCLUSION
    t_lines = NETSOR_RELU_MLP_T_STEPS.lean_identity.strip().splitlines()
    assert t_lines[0] == "∀ (dl : ℝ → ℝ) (η : ℝ) (T : ℕ), Programs.GenX.Lip dl → (∀ f, dl f ≠ 0) → η ≠ 0 →", t_lines[0]
    assert t_lines[1].strip().startswith("Programs.GenX.NonDegenerateG")
    # the init instance has exactly two hypotheses, s0 ≠ 0 and σw ≠ 0; everything else is a conclusion
    lines = NETSOR_RELU_MLP_INIT.lean_identity.strip().splitlines()
    assert lines[0] == "∀ (D : ℕ) {s0 σw : ℝ}, s0 ≠ 0 → σw ≠ 0 →", lines[0]
    assert lines[1].strip().startswith("Programs.GenX.NonDegenerateG")
    assert "→" not in " ".join(lines[1:3])


# ----- deep relu MLP at init, forward and backward (`netsor_relu_mlp_init`) -------------------------------------------

D_HID, S0, SW = 3, 1.0, 1.4


def _ell():
    """`NonSmooth.mlpEll D s0 σw`: ℓ_0 = 1 (v), ℓ_1 = |s0| (h^0), ℓ_k = (|σw|/√2) ℓ_(k-1), ℓ_(D+2) = (|σw|/√2) ℓ_0."""
    ell = [1.0, abs(S0)]
    for k in range(2, 2 * D_HID + 2):
        ell.append(abs(SW) / math.sqrt(2) * (1.0 if k == D_HID + 2 else ell[k - 1]))
    return ell


def _run_mlp(n, gen):
    """The program `mlpMat`, `mlpTr`, `mlpSig`, `mlpPhiE` with the executed ops; returns the 2D + 2 G-vars and the
    weights (for the autograd check)."""
    v = torch_ops.linear(torch.ones(n, dtype=DT), torch.randn(n, n, generator=gen, dtype=DT), 1, 1,
                         factor=1 / math.sqrt(n))
    h = [S0 * torch_ops.linear(torch.ones(n, dtype=DT), torch.randn(n, n, generator=gen, dtype=DT), 1, 1,
                               factor=1 / math.sqrt(n))]
    ws = []
    for _ in range(D_HID):
        w = torch.randn(n, n, generator=gen, dtype=DT)
        ws.append(w)
        h.append(torch_ops.linear(SW * _relu_t(h[-1]), w, 1, 1, factor=1 / math.sqrt(n)))
    g = [v] + h
    delta = v * _drelu_t(h[D_HID])                                   # δ^D = v relu'(h^D)
    for j in range(D_HID):
        w = ws[D_HID - 1 - j]                                        # W_(D-j)
        back = torch_ops.linear(SW * delta, w, 1, 1, factor=1 / math.sqrt(n), transpose=True)
        g.append(back)
        delta = back * _drelu_t(h[D_HID - 1 - j])                    # δ^(D-j-1)
    return g, ws, h


def test_mlp_program_is_backprop():
    """The backward instructions are the chain rule: σw W_lᵀ δ^l/√n equals autograd's ∂(n·f)/∂relu(h^(l-1)) where
    f = ⟨v, relu(h^D)⟩_n (relu' = 1[x > 0], torch's convention)."""
    n = 64
    g, ws, h = _run_mlp(n, torch.Generator().manual_seed(3))
    x = [_relu_t(h[0]).clone().requires_grad_(True)]
    hh = []
    for l in range(D_HID):
        hh.append(torch_ops.linear(SW * x[-1], ws[l], 1, 1, factor=1 / math.sqrt(n)))
        x.append(_relu_t(hh[-1]))
    f = (g[0] * x[-1]).sum()                                         # n·f
    for j in range(D_HID):
        l = D_HID - j                                                # W_l
        grad = torch.autograd.grad(f, x[l - 1], retain_graph=True)[0]
        assert torch.allclose(grad, g[D_HID + 2 + j], atol=1e-10), (j, float((grad - g[D_HID + 2 + j]).abs().max()))


def _mlp_stats(g):
    ell2 = [e * e for e in _ell()]
    ms = [float((x ** 2).mean()) for x in g]
    pos = [float((x > 0).to(DT).mean()) for x in g]
    # Ż correlations of the transposed uses with their forward use (GIA: 0 in the limit)
    # (normalised by the two limit standard deviations)
    ell = _ell()
    zdot = [float((g[D_HID + 2 + j] * g[D_HID + 1 - j]).mean()) / (ell[D_HID + 2 + j] * ell[D_HID + 1 - j])
            for j in range(D_HID)]
    return np.array(ms + pos + zdot), np.array(ell2 + [0.5] * len(g) + [0.0] * D_HID)


def test_relu_mlp_init_limit_numeric():
    """Every mean square approaches ℓ_c² (forward s0² (σw²/2)^l, backward (σw²/2)^(j+1)), every fraction of positive
    coordinates 1/2, every Ż correlation 0; errors shrink with n."""
    ell2 = [e * e for e in _ell()]
    for l in range(D_HID + 1):
        assert abs(ell2[l + 1] - S0 ** 2 * (SW ** 2 / 2) ** l) < 1e-12
    for j in range(D_HID):
        assert abs(ell2[D_HID + 2 + j] - (SW ** 2 / 2) ** (j + 1)) < 1e-12
    widths, seeds = (256, 1024, 4096), 4
    errors, zdot_rms = [], []
    nz = D_HID
    for width in widths:
        gen = torch.Generator().manual_seed(100 + width)
        sims = []
        for _ in range(seeds):
            stats, target = _mlp_stats(_run_mlp(width, gen)[0])
            sims.append(stats)
        sims = np.array(sims)
        errors.append(np.sqrt(np.mean((sims[:, :-nz] - target[:-nz]) ** 2, axis=0)) / np.abs(target[:-nz]))
        zdot_rms.append(np.sqrt(np.mean(sims[:, -nz:] ** 2, axis=0)) * math.sqrt(width))
    errors = np.array(errors)
    assert np.all(errors[-1] < 0.1), errors
    assert np.mean(errors[-1]) < np.mean(errors[0]) / 2.5, errors
    # the normalised Ż correlations are O(n^-1/2) fluctuations around 0
    assert np.all(np.array(zdot_rms) < 2.5), zdot_rms


# ----- T SGD steps with relu (`netsor_relu_mlp_t_steps`) -------------------------------------------------------------

T_STEPS, ETA_T = 2, 0.5


def _cls(mat, tr, s):
    return 2 * mat[s] + int(tr[s])


def _opp(mat, tr, s):
    return 2 * mat[s] + 1 - int(tr[s])


def _chol_rec(gram, cl, k, s, memo):
    """`Programs.cholRec` with a class map (division by 0 read as 0)."""
    key = (k, s)
    if key in memo:
        return memo[key]
    if s < k:
        if cl[s] == cl[k]:
            acc = sum(_chol_rec(gram, cl, s, t, memo) * _chol_rec(gram, cl, k, t, memo) for t in range(s)
                      if cl[t] == cl[k])
            piv = _chol_rec(gram, cl, s, s, memo)
            val = (gram[k][s] - acc) / piv if piv != 0 else 0.0
        else:
            val = 0.0
    elif s == k:
        acc = sum(_chol_rec(gram, cl, k, t, memo) ** 2 for t in range(k) if cl[t] == cl[k])
        val = math.sqrt(max(gram[k][k] - acc, 0.0))
    else:
        val = 0.0
    memo[key] = val
    return val


def _layout(T):
    bsz = 2 * T + 3
    return dict(bsz=bsz, K=2 + bsz * (T + 1), f=lambda t: 2 + T + bsz * t, b=lambda t: 2 + 2 * T + 2 + bsz * t,
                out=lambda t: 2 + T + 1 + bsz * t, p=lambda r, t: 2 + r + bsz * t, q=lambda r, t: 2 + T + 2 + r + bsz * t,
                pos=lambda k: (k - 2) % bsz, step=lambda k: (k - 2) // bsz)


def _fns(lib):
    """act = relu, act' = relu' = 1[x > 0], the logistic loss derivative ℓ'(f) = -1/(1 + e^f)."""
    if lib is torch:
        return _relu_t, _drelu_t, (lambda f: -1.0 / (1.0 + math.exp(f)))
    return (lambda v: np.maximum(v, 0.0)), (lambda v: (v > 0).astype(float)), (lambda f: -1.0 / (1.0 + math.exp(f)))


def _prog(T=T_STEPS):
    """`Programs.GenX.tMat`, `tTr`, `tPhi Ops.relu heav`, `tPsi Ops.relu heav` (= `pwFun (NonSmooth.tPhiE …)`)."""
    lay = _layout(T)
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
        dx1 = g[lay["b"](s)] - ETA_T * sum((m[lay["q"](r, s)] * act(h1(g, m, r, lib)) for r in range(s)), 0 * g[0])
        return prev - ETA_T * dx1 * dact(prev)

    def h2(g, m, t, lib):
        return g[lay["f"](t)] - ETA_T * sum((m[lay["p"](r, t)] * d2(g, m, r, lib) for r in range(t)), 0 * g[0])

    def vt(g, m, t, lib):
        act, _, dl = _fns(lib)
        return g[1] - ETA_T * sum((dl(m[lay["out"](s)]) * act(h2(g, m, s, lib)) for s in range(t)), 0 * g[0])

    def d2(g, m, t, lib):
        _, dact, dl = _fns(lib)
        return dl(m[lay["out"](t)]) * vt(g, m, t, lib) * dact(h2(g, m, t, lib))

    def inputs(g, m, k, n, lib):
        act, _, _ = _fns(lib)
        if k >= 2 and pos(k) == T:
            return act(h1(g, m, step(k), lib))
        if k >= 2 and pos(k) == 2 * T + 2 and step(k) < T:
            return d2(g, m, step(k), lib)
        return torch.ones(n, dtype=DT) if lib is torch else np.ones(n)

    def moments(g, m, b, lib):
        act, _, _ = _fns(lib)
        if b < 2:
            return None
        p, t = pos(b), step(b)
        if p < T and p < t:
            return act(h1(g, m, p, lib)) * act(h1(g, m, t, lib))
        if p == T + 1:
            return vt(g, m, t, lib) * act(h2(g, m, t, lib))
        if T + 2 <= p < 2 * T + 2 and p - (T + 2) < t:
            return d2(g, m, p - (T + 2), lib) * d2(g, m, t, lib)
        return None
    return dict(mat=mat, tr=tr, inputs=inputs, moments=moments, h1=h1, h2=h2, lay=lay, K=K)


def _moment(prog, g, m, b, lib):
    val = prog["moments"](g, m, b, lib)
    return 0.0 if val is None else float(val.mean())


def _run_t(n, gen, keep=False):
    """The executed program at width n (placeholder G-vars are never read: left at 0)."""
    prog = _prog()
    K = prog["K"]
    w = torch.randn(n, n, generator=gen, dtype=DT)
    g, m = [], []
    for k in range(K):
        m.append(_moment(prog, g, m, k, torch))
        if k < 2:
            g.append(torch_ops.linear(torch.ones(n, dtype=DT), torch.randn(n, n, generator=gen, dtype=DT), 1, 1,
                                      factor=1 / math.sqrt(n)))
        elif prog["mat"][k] == 0:
            g.append(torch_ops.linear(prog["inputs"](g, m, k, n, torch), w, 1, 1, factor=1 / math.sqrt(n),
                                      transpose=prog["tr"][k]))
        else:
            g.append(torch.zeros(n, dtype=DT))
    m.append(_moment(prog, g, m, K, torch))
    return (g, m, w) if keep else (g, m)


def _limit(samples=400_000, seed=0):
    """The limit row map with moments (`Programs.GenX.zG K θ*`, `thetaStarG`) by Monte Carlo over ξ ~ N(0, I_K)."""
    prog = _prog()
    mat, tr, K, inputs = prog["mat"], prog["tr"], prog["K"], prog["inputs"]
    cl = [_cls(mat, tr, s) for s in range(K)]
    xi = np.random.default_rng(seed).standard_normal((K, samples))
    z, dirs, L, lam, c, m = [], [], {}, {}, {}, []
    for k in range(K):
        m.append(_moment(prog, z, m, k, np))
        xs = {b: inputs(z, m, b, samples, np) for b in range(k + 1) if cl[b] == cl[k]}
        gram = [[float(np.mean(xs[a] * xs[b])) if (a in xs and b in xs) else 0.0 for b in range(k + 1)]
                for a in range(k + 1)]
        memo = {}
        for t in range(k + 1):
            L[k, t] = _chol_rec(gram, cl, k, t, memo)
        same = [s for s in range(k) if cl[s] == cl[k]]
        opp = [t for t in range(k) if cl[t] == _opp(mat, tr, k)]
        for t in opp:
            c[k, t] = float(np.mean(xi[t] * xs[k])) - sum(L[k, u] * float(np.mean(xi[t] * dirs[u])) for u in same)
        used_later = any(mat[j] == mat[k] for j in range(k + 1, K))
        lam[k] = 1.0 / L[k, k] if used_later and L[k, k] != 0 else 0.0

        def gam(s):
            return lam[s] * (L[s, s] * xi[s] + sum(c[s, t] * dirs[t] for t in range(s) if cl[t] == _opp(mat, tr, s)))
        z.append(L[k, k] * xi[k] + sum(L[k, s] * gam(s) for s in same) + sum(c[k, t] * dirs[t] for t in opp))
        dirs.append(lam[k] * (xs[k] - sum(L[k, u] * dirs[u] for u in same)))
    m.append(_moment(prog, z, m, K, np))
    return L, z, m


def _t_stats(g, m):
    lay = _layout(T_STEPS)
    act = (lambda v: (v > 0)) if isinstance(g[0], np.ndarray) else (lambda v: (v > 0).to(DT))
    return [m[lay["out"](t)] for t in range(T_STEPS + 1)] + [
        m[lay["p"](0, 1)], m[lay["q"](0, 1)], float((g[lay["f"](1)] ** 2).mean()), float((g[lay["b"](1)] ** 2).mean()),
        float((g[lay["f"](T_STEPS)] * g[lay["f"](0)]).mean()), float(act(g[lay["f"](1)]).mean())]


def test_relu_tsteps_program_is_sgd():
    """The relu program IS T μP SGD steps: with the program's arrays as weights (U = g0, v = g1, W), torch autograd's
    training of x ↦ ⟨v, relu(W relu(U)/√n)⟩_n (logistic loss, lr η n on U, W, v) gives the outputs f_t = m[out(t)]."""
    n = 200
    lay = _layout(T_STEPS)
    g, m, w = _run_t(n, torch.Generator().manual_seed(9), keep=True)
    U, W, v = g[0].clone().requires_grad_(True), w.clone().requires_grad_(True), g[1].clone().requires_grad_(True)
    for t in range(T_STEPS + 1):
        h2 = torch_ops.linear(_relu_t(U), W, 1, 1, factor=1 / math.sqrt(n))
        f = (v * _relu_t(h2)).sum() / n
        assert abs(float(f.detach()) - m[lay["out"](t)]) < 1e-9, (t, float(f.detach()), m[lay["out"](t)])
        if t < T_STEPS:
            gU, gW, gv = torch.autograd.grad(torch.nn.functional.softplus(-f), (U, W, v))
            with torch.no_grad():
                U = (U - ETA_T * n * gU).requires_grad_(True)
                W = (W - ETA_T * n * gW).requires_grad_(True)
                v = (v - ETA_T * n * gv).requires_grad_(True)
    assert abs(m[lay["out"](T_STEPS)] - m[lay["out"](0)]) > 1e-3


@pytest.fixture(scope="module")
def relu_limit():
    return _limit()


def test_relu_tsteps_pivots_positive(relu_limit):
    """The pivots `netsor_relu_mlp_t_steps` proves nonzero (NonDegenerateG: the uses of W used again; the last
    forward use) are positive in the limit."""
    L, _, _ = relu_limit
    lay = _layout(T_STEPS)
    for k in [lay["f"](t) for t in range(T_STEPS + 1)] + [lay["b"](t) for t in range(T_STEPS)]:
        assert L[k, k] > 0.05, (k, L[k, k])


def test_relu_tsteps_limit_numeric(relu_limit):
    """Outputs f_0, f_1, f_2, the update inner products, averages of W's outputs and the fraction of active units of
    h2_1 approach the limit row map, errors shrinking with n."""
    _, z, m = relu_limit
    targets = np.array(_t_stats(z, m), dtype=float)
    assert abs(targets[2] - targets[0]) > 0.02
    widths, seeds = (256, 1024, 4096), 5
    errors = []
    for width in widths:
        gen = torch.Generator().manual_seed(800 + width)
        sims = np.array([_t_stats(*_run_t(width, gen)) for _ in range(seeds)], dtype=float)
        errors.append(np.sqrt(np.mean((sims - targets) ** 2, axis=0)) / np.maximum(np.abs(targets), 0.1))
    errors = np.array(errors)
    assert np.all(errors[-1] < 0.12), errors
    assert np.mean(errors[-1]) < np.mean(errors[0]) / 2, errors


def test_kinks_have_bounded_density(relu_limit):
    """`nonsmooth_no_atom` on the training program's limit: P(|h| < δ)/δ stays bounded as δ -> 0 for the kinks h1_1,
    h1_2 (relu' of an expression with steps) and h2_0, h2_1; a variable with an atom (relu(h1_1), zero on half the
    rows) has P(|·| < δ)/δ blowing up like 1/δ."""
    _, z, m = relu_limit
    prog = _prog()
    kinks = [prog["h1"](z, m, 1, np), prog["h1"](z, m, 2, np), prog["h2"](z, m, 0, np), prog["h2"](z, m, 1, np)]
    for h in kinks:
        dens = [float(np.mean(np.abs(h) < d)) / d for d in (0.1, 0.03, 0.01)]
        assert max(dens) < 3.0 and dens[-1] < 2.5 * dens[0] + 0.2, dens
    atom = np.maximum(kinks[0], 0.0)
    dens = [float(np.mean(np.abs(atom) < d)) / d for d in (0.1, 0.01)]
    assert dens[1] > 5 * dens[0], dens


# ----- smoothing: relu' by a ramp of width δ (`netsor_piecewise_master_theorem` replaced this route) -----------------

def test_smoothed_backward_approaches_relu():
    """Sanity check outside the claims: the executed backward pass of the init MLP with relu' replaced by the ramp
    s_δ(x) = clamp(x/δ, 0, 1)
    approaches the relu one in mean square as δ -> 0, at width 2048 and in the limit (ms of the difference ≈ C δ,
    C from the density of the pre-activation at 0)."""
    n = 2048
    gen = torch.Generator().manual_seed(5)
    g, ws, h = _run_mlp(n, gen)

    def backward(dact):
        delta, out = g[0] * dact(h[D_HID]), []
        for j in range(D_HID):
            back = torch_ops.linear(SW * delta, ws[D_HID - 1 - j], 1, 1, factor=1 / math.sqrt(n), transpose=True)
            out.append(back)
            delta = back * dact(h[D_HID - 1 - j])
        return out

    exact = backward(_drelu_t)
    for j in range(D_HID):
        assert torch.allclose(exact[j], g[D_HID + 2 + j])
    gaps = []
    for d in (0.4, 0.1, 0.025):
        smooth = backward(lambda x: torch.clamp(x / d, 0.0, 1.0))
        gaps.append(max(float(((a - b) ** 2).mean()) / float((b ** 2).mean()) for a, b in zip(smooth, exact)))
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 0.03 and gaps[2] < gaps[0] / 6, gaps
