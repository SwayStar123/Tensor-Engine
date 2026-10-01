"""Numeric checks for formal/TensorEngine/Proofs/Programs/Training/*.lean (stage 4: one μP SGD step, TP4).

Network (Lean `Programs.Training`): input ξ ∈ R^d (d fixed), width n,
    h = torch_ops.linear(ξ, U, factor=1/√d)      U_ij ~ N(0, 1)
    f = torch_ops.linear(φ(h), v, factor=m)      v_i ~ N(0, 1), μP readout m = 1/n
squared loss ½(f - y)², so χ = ℓ'(f) = f - y; one SGD step with lr = η n on U and v (μP in this gauge).

  * `training_step_exact`: torch autograd of the executed ops gives `gradU` / `gradV`; the stepped network equals
    the closed forms h̄' = h̄ - lr χ m (⟨ξ,ξ̄⟩/d) v ⊙ φ'(h) and f' = m Σ_i (v_i - lr χ m φ(h_i)) φ(h̄'_i).
  * `training_step_mup_limit`: f' → f̊' = E[(Z^v - η χ̊ φ(Z^h)) φ(Z^h̄ - η χ̊ (⟨ξ,ξ̄⟩/d) Z^v φ'(Z^h))],
    χ̊ = ℓ'(0) = -y, (Z^h, Z^h̄) ~ N(0, Gram/d), Z^v ~ N(0, 1) independent (quadrature / Monte Carlo), with error
    ~ n^(-1/2); ms(h̄' - h̄) → (η χ̊ ⟨ξ,ξ̄⟩/d)² E φ'(Z^h)² > 0 (Θ(1) feature change); relu included (φ' bounded,
    measurable).
  * `training_step_ntk_contrast`: readout 1/√n, lr η: ms(h̄' - h̄) ~ 1/n.
  * The engine: derive_for(mlp(depth=1), SGD) predicts width exponent 0 for the feature change and the output
    change and n^(-1/2) for the output at init; its rendered rules (init/lr exponents, μP gauge) run the same
    network as the Lean gauge (abc symmetry) step for step.
CPU, float64.
"""
import math

import numpy as np
import pytest
import torch

from tensor_engine import SGD, Mono, derive_for, parameterize, torch_ops

from .models import mlp

D = torch.float64
D_IN = 3
XI = torch.tensor([1.0, -0.5, 0.8], dtype=D)
XI_BAR = torch.tensor([0.9, -0.2, 1.1], dtype=D)
ETA, Y = 1.0, 1.0                                  # lr constant, target (χ̊ = ℓ'(0) = -Y)
WIDTHS = (256, 1024, 4096, 8192)


def _dphi(act, x):
    if act == "tanh":
        return 1 - torch.tanh(x) ** 2
    if act == "relu":
        return (x > 0).to(x.dtype)
    raise ValueError(act)


def _gram(a, b):
    return float(a @ b) / D_IN


# ----- the network, executed with torch_ops, one SGD step by autograd ----------------------------------------

def _step(U, v, act, m, lr_u, lr_v, xi=XI, xi_bar=XI_BAR):
    """One SGD step of the Lean network through torch_ops + autograd. Returns a dict of tensors."""
    n = v.shape[0]
    U = U.clone().requires_grad_(True)
    v = v.clone().requires_grad_(True)
    h = torch_ops.linear(xi, U, 1, 1, factor=1 / math.sqrt(D_IN))
    f = torch_ops.linear(torch_ops.act(h, act), v.reshape(1, n), 1, 1, factor=m)[0]
    loss = 0.5 * (f - Y) ** 2
    gU, gv = torch.autograd.grad(loss, (U, v))
    with torch.no_grad():
        U1, v1 = U - lr_u * gU, v - lr_v * gv
        hb0 = torch_ops.linear(xi_bar, U, 1, 1, factor=1 / math.sqrt(D_IN))
        hb1 = torch_ops.linear(xi_bar, U1, 1, 1, factor=1 / math.sqrt(D_IN))
        f0b = torch_ops.linear(torch_ops.act(hb0, act), v.reshape(1, n), 1, 1, factor=m)[0]
        f1 = torch_ops.linear(torch_ops.act(hb1, act), v1.reshape(1, n), 1, 1, factor=m)[0]
    return {"h": h.detach(), "f": f.detach(), "chi": (f - Y).detach(), "gU": gU, "gv": gv,
            "hb0": hb0, "hb1": hb1, "f0b": f0b, "f1": f1}


def _draw(n, seed):
    g = torch.Generator().manual_seed(seed)
    E = torch.randn(n, D_IN + 1, generator=g, dtype=D)          # rows (U_i, v_i), as `Programs.Training.Ue/ve`
    return E[:, :D_IN].contiguous(), E[:, D_IN].contiguous()


def _mup(n, seed, act):
    U, v = _draw(n, seed)
    return _step(U, v, act, m=1 / n, lr_u=ETA * n, lr_v=ETA * n)


def _ntk(n, seed, act):
    U, v = _draw(n, seed)
    return _step(U, v, act, m=1 / math.sqrt(n), lr_u=ETA, lr_v=ETA)


# ----- the limit (TP4 formula) ------------------------------------------------------------------------------

def _limit(act, n_quad=80, n_mc=4_000_000):
    """f̊' and the feature-change limit (η χ̊ c)² E φ'(Z^h)²; tanh by Gauss-Hermite, relu by Monte Carlo."""
    chi0 = -Y
    c = _gram(XI, XI_BAR)
    cov = torch.tensor([[_gram(XI, XI), _gram(XI, XI_BAR)], [_gram(XI_BAR, XI), _gram(XI_BAR, XI_BAR)]], dtype=D)
    L = torch.linalg.cholesky(cov)
    phi = {"tanh": torch.tanh, "relu": torch.relu}[act]
    if act == "tanh":
        x, w = np.polynomial.hermite_e.hermegauss(n_quad)      # weight exp(-x²/2)
        x, w = torch.tensor(x, dtype=D), torch.tensor(w / w.sum(), dtype=D)
        a, b, z = torch.meshgrid(x, x, x, indexing="ij")
        weight = (w[:, None, None] * w[None, :, None] * w[None, None, :]).flatten()
        a, b, zv = a.flatten(), b.flatten(), z.flatten()
    else:
        g = torch.Generator().manual_seed(12345)
        a, b, zv = torch.randn(3, n_mc, generator=g, dtype=D)
        weight = torch.full((n_mc,), 1.0 / n_mc, dtype=D)
    zh = L[0, 0] * a
    zhb = L[1, 0] * a + L[1, 1] * b
    integrand = (zv - ETA * chi0 * phi(zh)) * phi(zhb - ETA * chi0 * c * zv * _dphi(act, zh))
    f_lim = float((weight * integrand).sum())
    feat_lim = (ETA * chi0 * c) ** 2 * float((weight * _dphi(act, zh) ** 2).sum())
    return f_lim, feat_lim


# ----- training_step_exact ------------------------------------------------------------------------------------

@pytest.mark.parametrize("act", ["tanh", "relu"])
def test_autograd_is_the_backward_map(act):
    """torch autograd through torch_ops = `gradU`, `gradV` (χ m v_i φ'(h_i) ξ_j/√d and χ m φ(h_i))."""
    n, m = 64, 1 / 64
    U, v = _draw(n, 1)
    r = _step(U, v, act, m=m, lr_u=0.0, lr_v=0.0)
    chi = r["chi"]
    gU = chi * m * (v * _dphi(act, r["h"]))[:, None] * XI[None, :] / math.sqrt(D_IN)
    gv = chi * m * torch_ops.act(r["h"], act)
    assert torch.allclose(r["gU"], gU, rtol=1e-12, atol=1e-15)
    assert torch.allclose(r["gv"], gv, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("act", ["tanh", "relu"])
@pytest.mark.parametrize("scaling", ["mup", "ntk", "other"])
def test_step_closed_forms(act, scaling):
    """`hidAfter_eq`, `outAfter_eq` (any m, lrU, lrV) and the μP row form `outAfter_mup` / `featureChange_mup`."""
    n = 300
    m, lr_u, lr_v = {"mup": (1 / n, ETA * n, ETA * n), "ntk": (1 / math.sqrt(n), ETA, ETA),
                     "other": (0.37, 1.3, -0.4)}[scaling]
    U, v = _draw(n, 2)
    r = _step(U, v, act, m=m, lr_u=lr_u, lr_v=lr_v)
    chi, c = r["chi"], _gram(XI, XI_BAR)
    dphi_h = _dphi(act, r["h"])
    hb1 = r["hb0"] - lr_u * chi * m * c * (v * dphi_h)
    phi = lambda x: torch_ops.act(x, act)
    f1 = m * ((v - lr_v * chi * m * phi(r["h"])) * phi(hb1)).sum()
    assert torch.allclose(r["hb1"], hb1, rtol=1e-12, atol=1e-12)
    assert abs(float(r["f1"] - f1)) < 1e-12
    if scaling == "mup":
        step_map = (v - ETA * chi * phi(r["h"])) * phi(r["hb0"] - ETA * chi * c * v * dphi_h)
        assert abs(float(r["f1"] - step_map.mean())) < 1e-12
        assert torch.allclose(r["hb1"] - r["hb0"], -(ETA * chi * c) * v * dphi_h, rtol=1e-10, atol=1e-12)


# ----- training_step_mup_limit -------------------------------------------------------------------------------

def _slope(ns, ys):
    return float(np.polyfit(np.log(ns), np.log(ys), 1)[0])


@pytest.mark.parametrize("act", ["tanh", "relu"])
def test_mup_one_step_converges_to_tp4_limit(act):
    """f' → f̊' and ms(h̄' - h̄) → (η χ̊ ⟨ξ,ξ̄⟩/d)² E φ'(Z^h)² > 0, RMS error over seeds ~ n^(-1/2)."""
    f_lim, feat_lim = _limit(act)
    assert feat_lim > 0.05                                      # Θ(1) feature learning
    seeds = range(60)
    f_err, feat_err, chi_err = [], [], []
    for n in WIDTHS:
        runs = [_mup(n, 1000 * n + s, act) for s in seeds]
        f_err.append(math.sqrt(np.mean([(float(r["f1"]) - f_lim) ** 2 for r in runs])))
        feat = [float(((r["hb1"] - r["hb0"]) ** 2).mean()) for r in runs]
        feat_err.append(math.sqrt(np.mean([(x - feat_lim) ** 2 for x in feat])))
        chi_err.append(math.sqrt(np.mean([(float(r["chi"]) + Y) ** 2 for r in runs])))
    ns = np.array(WIDTHS, dtype=float)
    # at the largest width the error is a few n^(-1/2) units, and it decays like n^(-1/2)
    for err in (f_err, feat_err, chi_err):
        assert err[-1] < 3.0 / math.sqrt(WIDTHS[-1]) * (1 + abs(f_lim) + feat_lim), (err, f_lim, feat_lim)
        assert -0.8 < _slope(ns, err) < -0.3, (err, _slope(ns, err))
    assert abs(f_lim) > 0.05                                    # the output moved by Θ(1)


def test_tp4_limit_by_monte_carlo_matches_quadrature():
    """The quadrature of the limit formula (tanh) agrees with a Monte Carlo of the same formula."""
    f_q, feat_q = _limit("tanh")
    chi0, c = -Y, _gram(XI, XI_BAR)
    g = torch.Generator().manual_seed(7)
    k = 4_000_000
    # (Z^h, Z^h̄) realised as in the Lean statement: rows r ~ N(0, I_(d+1)), Z^h = hrow ξ r, Z^v = vrow r
    r = torch.randn(k, D_IN + 1, generator=g, dtype=D)
    zh, zhb, zv = r[:, :D_IN] @ XI / math.sqrt(D_IN), r[:, :D_IN] @ XI_BAR / math.sqrt(D_IN), r[:, D_IN]
    integrand = (zv - ETA * chi0 * torch.tanh(zh)) * torch.tanh(zhb - ETA * chi0 * c * zv * _dphi("tanh", zh))
    se = float(integrand.std()) / math.sqrt(k)
    assert abs(float(integrand.mean()) - f_q) < 5 * se
    # `rowZ_cov`: covariance of (Z^h, Z^h̄, Z^v) is [[|ξ|²/d, ⟨ξ,ξ̄⟩/d, 0], [., |ξ̄|²/d, 0], [0, 0, 1]]
    Z = torch.stack([zh, zhb, zv])
    cov = Z @ Z.T / k
    want = torch.tensor([[_gram(XI, XI), c, 0], [c, _gram(XI_BAR, XI_BAR), 0], [0, 0, 1]], dtype=D)
    assert torch.allclose(cov, want, atol=5e-3)


# ----- training_step_ntk_contrast ----------------------------------------------------------------------------

def test_ntk_feature_change_vanishes():
    """Readout 1/√n, lr η: ms(h̄' - h̄) ∝ 1/n (slope -1), while μP keeps it Θ(1) (slope 0)."""
    seeds = range(20)
    ntk, mup = [], []
    for n in WIDTHS:
        ntk.append(np.mean([float(((r["hb1"] - r["hb0"]) ** 2).mean()) for r in
                            (_ntk(n, 7000 * n + s, "tanh") for s in seeds)]))
        mup.append(np.mean([float(((r["hb1"] - r["hb0"]) ** 2).mean()) for r in
                            (_mup(n, 7000 * n + s, "tanh") for s in seeds)]))
    ns = np.array(WIDTHS, dtype=float)
    assert -1.15 < _slope(ns, ntk) < -0.85, ntk
    assert abs(_slope(ns, mup)) < 0.05, mup


# ----- the engine ---------------------------------------------------------------------------------------------

def _engine(act):
    g = mlp(depth=1, act=act, biases=False)
    d = derive_for(g, SGD)
    return d, parameterize(d, SGD)


@pytest.mark.parametrize("act", ["tanh", "relu"])
def test_engine_predicts_the_theorem_exponents(act):
    """The engine's μP derivation: feature change and output change Θ(1) (exponent 0), output at init n^(-1/2)
    (so χ → ℓ'(0), the χ̊ of the theorem), lr ∝ n on the input weights, readout init and lr ∝ 1/n."""
    d, rules = _engine(act)
    assert d.issues == []
    assert d.delta["W_in"] == Mono.of() and d.delta["h0"] == Mono.of()        # h̄' - h̄ = Θ(1) per coordinate
    assert d.delta["W_out"] == Mono.of()                                     # f' - f = Θ(1)
    assert d.forward["W_out"] == Mono.of(width=-0.5)                         # f at init → 0
    assert rules["W_in"].lr == Mono.of(width=1) and rules["W_in"].init_std == Mono.of()
    assert rules["W_out"].lr == Mono.of(width=-1) and rules["W_out"].init_std == Mono.of(width=-1)
    assert rules["W_in"].multiplier == Mono.of() and rules["W_out"].multiplier == Mono.of()


@pytest.mark.parametrize("act", ["tanh", "relu"])
def test_engine_rules_run_the_same_network(act):
    """Rendered in the engine's gauge (W_in = U/√d · n^e, W_out = v · n^e, multipliers n^e, lr ∝ n^e, all e read
    from the rules; O(1) base constants chosen to match), one SGD step is the Lean network's step exactly
    (abc symmetry: readout multiplier 1/n folded into the init, lr η n -> η/n)."""
    _, rules = _engine(act)
    for n in (256, 2048):
        U, v = _draw(n, 5)
        ref = _step(U, v, act, m=1 / n, lr_u=ETA * n, lr_v=ETA * n)
        val = lambda mono: mono.value({"width": float(n)})
        w_in = (U / math.sqrt(D_IN) * val(rules["W_in"].init_std)).requires_grad_(True)
        w_out = (v * val(rules["W_out"].init_std)).reshape(1, n).requires_grad_(True)
        m_in, m_out = val(rules["W_in"].multiplier), val(rules["W_out"].multiplier)
        h = torch_ops.linear(XI, w_in, 1, 1, factor=m_in)
        f = torch_ops.linear(torch_ops.act(h, act), w_out, 1, 1, factor=m_out)[0]
        g_in, g_out = torch.autograd.grad(0.5 * (f - Y) ** 2, (w_in, w_out))
        with torch.no_grad():
            w_in1 = w_in - ETA / D_IN * val(rules["W_in"].lr) * g_in
            w_out1 = w_out - ETA * val(rules["W_out"].lr) * g_out
            hb1 = torch_ops.linear(XI_BAR, w_in1, 1, 1, factor=m_in)
            f1 = torch_ops.linear(torch_ops.act(hb1, act), w_out1, 1, 1, factor=m_out)[0]
        assert abs(float(f1 - ref["f1"])) < 1e-10
        assert torch.allclose(hb1, ref["hb1"], rtol=1e-10, atol=1e-12)
