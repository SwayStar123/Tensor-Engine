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
  * `training_step_ntk_contrast`: readout 1/√n, lr η, squared loss (continuous ℓ'): ms(h̄' - h̄) ~ 1/n.
  * `training_multistep_mup_limit`: T = 3 μP SGD steps; exactly the per-row recursion `rs` at the realised χ_t;
    χ_t, the test output and ms(h̄^T - h̄^0) converge to the TP4 limit recursion (3-D quadrature) ~ n^(-1/2).
  * `training_adam_step_limit`: one Adam step through the shipped `EngineOptimizer` (lr η, eps ε/n): exactly
    the row map `adamMap`; converges to its expectation; the engine's Adam rules run the same step.
  * `adam_moving_event_iff(_slow)`, `adam_cumulative_moving_event_iff(_exp)`: on the shipped Adam run with batch 1,
    a repeated input and prescribed θ, the false side is exactly zero on every unit, the true side moves units.
  * The engine: derive_for(mlp(depth=1), SGD) predicts width exponent 0 for the feature change and the output
    change and n^(-1/2) for the output at init; its rendered rules (init/lr exponents, μP gauge) run the same
    network as the Lean gauge (abc symmetry) step for step.
CPU, float64.
"""
import math

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, SGD, Mono, derive_for, parameterize, torch_ops
from tensor_engine.torch_optim import EngineOptimizer

from tensor_engine.model_zoo.models import mlp
from tests import bands
from tests.cached import cache
from tests.gaussian_blocks import randn_blocks
from .quadrature import normal_grid

pytestmark = pytest.mark.torch_threads(1)    # small matrices: intra-op threads only add contention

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
    if act == "gelu":
        return 0.5 * (1 + torch.erf(x / math.sqrt(2))) + x * torch.exp(-x ** 2 / 2) / math.sqrt(2 * math.pi)
    if act == "silu":
        sigmoid = torch.sigmoid(x)
        return sigmoid * (1 + x * (1 - sigmoid))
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

@cache
def _limit(act, n_quad=80, n_mc=4_000_000):
    """f̊' and the feature-change limit (η χ̊ c)² E φ'(Z^h)²; tanh by Gauss-Hermite, relu by Monte Carlo."""
    chi0 = -Y
    c = _gram(XI, XI_BAR)
    cov = torch.tensor([[_gram(XI, XI), _gram(XI, XI_BAR)], [_gram(XI_BAR, XI), _gram(XI_BAR, XI_BAR)]], dtype=D)
    L = torch.linalg.cholesky(cov)
    phi = {"tanh": torch.tanh, "relu": torch.relu}[act]
    if act == "tanh":
        points, weight = normal_grid(n_quad, 3)
        a, b, zv = (torch.tensor(points[:, i], dtype=D) for i in range(3))
        weight = torch.tensor(weight, dtype=D)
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
    f_q, _ = _limit("tanh")
    chi0, c = -Y, _gram(XI, XI_BAR)
    g = torch.Generator().manual_seed(7)
    k = 4_000_000
    total = total_sq = 0.0
    cross = torch.zeros(3, 3, dtype=D)
    # (Z^h, Z^h̄) realised as in the Lean statement: rows r ~ N(0, I_(d+1)), Z^h = hrow ξ r, Z^v = vrow r
    for r in randn_blocks(k, (D_IN + 1,), 250_000, g, D):
        zh = r[:, :D_IN] @ XI / math.sqrt(D_IN)
        zhb = r[:, :D_IN] @ XI_BAR / math.sqrt(D_IN)
        zv = r[:, D_IN]
        integrand = (zv - ETA * chi0 * torch.tanh(zh)) * torch.tanh(zhb - ETA * chi0 * c * zv * _dphi("tanh", zh))
        total += float(integrand.sum())
        total_sq += float(integrand.square().sum())
        Z = torch.stack([zh, zhb, zv])
        cross += Z @ Z.T
        del r, zh, zhb, zv, integrand, Z
    mean = total / k
    se = math.sqrt((total_sq - total * mean) / (k - 1) / k)
    assert abs(mean - f_q) < bands.z(tests=7) * se
    # `rowZ_cov`: covariance of (Z^h, Z^h̄, Z^v) is [[|ξ|²/d, ⟨ξ,ξ̄⟩/d, 0], [., |ξ̄|²/d, 0], [0, 0, 1]]
    cov = cross / k
    want = torch.tensor([[_gram(XI, XI), c, 0], [c, _gram(XI_BAR, XI_BAR), 0], [0, 0, 1]], dtype=D)
    # Gaussian rows: Var(Z_i Z_j) = want_ii want_jj + want_ij^2 per sample, six distinct entries (seven bands with the mean's)
    band = bands.z(tests=7) * torch.sqrt((want.diagonal()[:, None] * want.diagonal()[None, :] + want ** 2) / k)
    assert ((cov - want).abs() <= band).all()


# ----- training_step_ntk_contrast ----------------------------------------------------------------------------

def test_ntk_feature_change_vanishes():
    """Readout 1/√n, lr η: ms(h̄' - h̄) ∝ 1/n (slope -1), while μP keeps it Θ(1) (slope 0)."""
    seeds = range(64)       # the per-seed mean squares are skewed (~0.4 at n = 256): 20 seeds' t band was liberal
    ntk, mup = [], []
    for n in WIDTHS:
        ntk.append(np.array([float(((r["hb1"] - r["hb0"]) ** 2).mean()) for r in
                             (_ntk(n, 7000 * n + s, "tanh") for s in seeds)]))
        mup.append(np.array([float(((r["hb1"] - r["hb0"]) ** 2).mean()) for r in
                             (_mup(n, 7000 * n + s, "tanh") for s in seeds)]))
    ns = np.array(WIDTHS, dtype=float)
    assert -1.15 < _slope(ns, [d.mean() for d in ntk]) < -0.85, ntk
    # the slope is linear in log of the width means: its spread is the weighted spread of their relative bands
    x = np.log(ns)
    weights = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
    band = math.sqrt(sum((w * bands.mean_rel(d, d.mean())) ** 2 for w, d in zip(weights, mup)))
    assert abs(_slope(ns, [d.mean() for d in mup])) < band, mup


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


# ----- training_multistep_mup_limit --------------------------------------------------------------------------

T_STEPS = 3
ETA_T = 0.5


def _forward(U, v, act, m, x):
    h = torch_ops.linear(x, U, 1, 1, factor=1 / math.sqrt(D_IN))
    return h, torch_ops.linear(torch_ops.act(h, act), v.reshape(1, -1), 1, 1, factor=m)[0]


def _train_sgd(U, v, act, steps, eta=ETA_T):
    """`Programs.Training.traj`: `steps` μP SGD steps (m = 1/n, lr = η n, autograd through torch_ops)."""
    n = v.shape[0]
    chis = []
    for _ in range(steps):
        U = U.clone().requires_grad_(True)
        v = v.clone().requires_grad_(True)
        _, f = _forward(U, v, act, 1 / n, XI)
        chis.append(float(f.detach() - Y))
        gU, gv = torch.autograd.grad(0.5 * (f - Y) ** 2, (U, v))
        with torch.no_grad():
            U, v = U - eta * n * gU, v - eta * n * gv
    with torch.no_grad():
        h_bar, f_bar = _forward(U, v, act, 1 / n, XI_BAR)
    return {"chis": chis, "U": U.detach(), "v": v.detach(), "hb": h_bar, "f_bar": float(f_bar)}


def _rs(h, hb, v, thetas, act, eta=ETA_T):
    """`Programs.Training.rs`: the per-row recursion at given loss gradients."""
    phi = {"tanh": torch.tanh, "relu": torch.relu}[act]
    c_tt, c_tb = _gram(XI, XI), _gram(XI, XI_BAR)
    for th in thetas:
        dp = _dphi(act, h)
        h, hb, v = h - eta * th * c_tt * v * dp, hb - eta * th * c_tb * v * dp, v - eta * th * phi(h)
    return h, hb, v


def _quad3(n_quad=48):
    points, weight = normal_grid(n_quad, 3)
    a, b, z = (torch.tensor(points[:, i], dtype=D) for i in range(3))
    weight = torch.tensor(weight, dtype=D)
    cov = torch.tensor([[_gram(XI, XI), _gram(XI, XI_BAR)], [_gram(XI_BAR, XI), _gram(XI_BAR, XI_BAR)]], dtype=D)
    L = torch.linalg.cholesky(cov)
    return L[0, 0] * a, L[1, 0] * a + L[1, 1] * b, z, weight


def _multistep_limit(act="tanh", steps=T_STEPS):
    """The TP4 limit recursion (`thetaStar`): χ̊_t = ℓ'(E[Z^(v_t) φ(Z^(h_t))]), rows updated with χ̊_t."""
    zh, zhb, zv, w = _quad3()
    phi = {"tanh": torch.tanh, "relu": torch.relu}[act]
    h, hb, v, thetas = zh, zhb, zv, []
    for _ in range(steps):
        thetas.append(float((w * v * phi(h)).sum()) - Y)
        h, hb, v = _rs(h, hb, v, thetas[-1:], act)
    return {"chis": thetas, "f_bar": float((w * v * phi(hb)).sum()), "feat": float((w * (hb - zhb) ** 2).sum())}


def test_multistep_is_the_row_recursion():
    """`traj_rows`: after t steps, h, h̄ and v are `rs t` of the initial row at the realised χ_0..χ_(t-1)."""
    n = 300
    U, v = _draw(n, 11)
    r = _train_sgd(U, v, "tanh", T_STEPS)
    h0 = torch_ops.linear(XI, U, 1, 1, factor=1 / math.sqrt(D_IN))
    hb0 = torch_ops.linear(XI_BAR, U, 1, 1, factor=1 / math.sqrt(D_IN))
    h, hb, vt = _rs(h0, hb0, v, r["chis"], "tanh")
    assert torch.allclose(hb, r["hb"], rtol=1e-10, atol=1e-12)
    assert torch.allclose(vt, r["v"], rtol=1e-10, atol=1e-12)
    assert torch.allclose(h, torch_ops.linear(XI, r["U"], 1, 1, factor=1 / math.sqrt(D_IN)), rtol=1e-10, atol=1e-12)
    # `chiHat_eq`: χ_t is ℓ' of the row average of fRow_t at the earlier χ's
    for t in range(T_STEPS):
        ht, _, vt_ = _rs(h0, hb0, v, r["chis"][:t], "tanh")
        assert abs(float((vt_ * torch.tanh(ht)).mean()) - Y - r["chis"][t]) < 1e-12


def test_multistep_converges_to_tp4_recursion():
    """χ_t → χ̊_t (t < 3), the test output and ms(h̄^3 - h̄^0) after 3 steps → the limit recursion, ~ n^(-1/2)."""
    lim = _multistep_limit()
    assert lim["feat"] > 0.05 and abs(lim["chis"][-1] - lim["chis"][0]) > 0.05      # features and χ move
    errs = {k: [] for k in ("chi", "f_bar", "feat")}
    for n in WIDTHS:
        runs = []
        for s in range(40):
            U, v = _draw(n, 3000 * n + s)
            r = _train_sgd(U, v, "tanh", T_STEPS)
            hb0 = torch_ops.linear(XI_BAR, U, 1, 1, factor=1 / math.sqrt(D_IN))
            r["feat"] = float(((r["hb"] - hb0) ** 2).mean())
            runs.append(r)
        errs["chi"].append(math.sqrt(np.mean([max(abs(a - b) for a, b in zip(r["chis"], lim["chis"])) ** 2
                                              for r in runs])))
        errs["f_bar"].append(math.sqrt(np.mean([(r["f_bar"] - lim["f_bar"]) ** 2 for r in runs])))
        errs["feat"].append(math.sqrt(np.mean([(r["feat"] - lim["feat"]) ** 2 for r in runs])))
    ns = np.array(WIDTHS, dtype=float)
    for k, err in errs.items():
        assert err[-1] < 4.0 / math.sqrt(WIDTHS[-1]), (k, err)
        assert -0.8 < _slope(ns, err) < -0.3, (k, err, _slope(ns, err))


def test_multistep_limit_at_one_step_is_outlimit():
    """`out_one_step_limit_eq`: the recursion at T = 1 gives the one-step `outLimit` with χ̊_0 = ℓ'(0) = -y."""
    lim = _multistep_limit(steps=1)
    assert abs(lim["chis"][0] + Y) < 1e-12                       # `thetaStar_zero`
    zh, zhb, zv, w = _quad3()
    chi0, c = -Y, _gram(XI, XI_BAR)
    direct = (w * (zv - ETA_T * chi0 * torch.tanh(zh))
              * torch.tanh(zhb - ETA_T * chi0 * c * zv * _dphi("tanh", zh))).sum()
    assert abs(float(direct) - lim["f_bar"]) < 1e-12


def test_engine_multistep_rules_run_the_same_network():
    """The engine's SGD μP rules (rendered as in `test_engine_rules_run_the_same_network`) iterated 3 steps."""
    _, rules = _engine("tanh")
    n = 1024
    U, v = _draw(n, 21)
    ref = _train_sgd(U, v, "tanh", T_STEPS)
    val = lambda mono: mono.value({"width": float(n)})
    w_in = U / math.sqrt(D_IN) * val(rules["W_in"].init_std)
    w_out = (v * val(rules["W_out"].init_std)).reshape(1, n)
    for _ in range(T_STEPS):
        w_in, w_out = w_in.clone().requires_grad_(True), w_out.clone().requires_grad_(True)
        f = torch_ops.linear(torch.tanh(torch_ops.linear(XI, w_in, 1, 1)), w_out, 1, 1)[0]
        g_in, g_out = torch.autograd.grad(0.5 * (f - Y) ** 2, (w_in, w_out))
        with torch.no_grad():
            w_in = w_in - ETA_T / D_IN * val(rules["W_in"].lr) * g_in
            w_out = w_out - ETA_T * val(rules["W_out"].lr) * g_out
    with torch.no_grad():
        hb = torch_ops.linear(XI_BAR, w_in, 1, 1)
    assert torch.allclose(hb, ref["hb"], rtol=1e-9, atol=1e-11)


# ----- training_adam_step_limit -------------------------------------------------------------------------------

EPS0, BETAS = 0.3, (0.9, 0.99)


def _adam_step(U, v, act, eps0=EPS0):
    """One μP Adam step through the shipped `EngineOptimizer` (lr η, eps ε/n on both tensors)."""
    n = v.shape[0]
    U = U.clone().requires_grad_(True)
    v = v.clone().requires_grad_(True)
    opt = EngineOptimizer([{"optimizer": ADAM, "betas": BETAS, "params": [U], "lr": ETA, "eps": eps0 / n, "direction": "adam"},
                           {"optimizer": ADAM, "betas": BETAS, "params": [v], "lr": ETA, "eps": eps0 / n, "direction": "adam"}])
    h, f = _forward(U, v, act, 1 / n, XI)
    chi = float(f.detach() - Y)
    (0.5 * (f - Y) ** 2).backward()
    opt.step()
    with torch.no_grad():
        hb1, f1 = _forward(U, v, act, 1 / n, XI_BAR)
    return {"h": h.detach(), "chi": chi, "hb1": hb1, "f1": float(f1)}


def _adam_map(h, hb, v, chi, act, eps0=EPS0):
    """`Programs.Training.adamMap` / `adamFeat`: (v - η ψ(χ φ(h))) φ(h̄ + feat), feat = -η/√d Σ_j ξ̄_j ψ(χ v φ'(h) ξ_j/√d)."""
    phi = {"tanh": torch.tanh, "relu": torch.relu}[act]
    psi = lambda x: x / (x.abs() + eps0)
    s = sum(psi(chi * v * _dphi(act, h) * XI[j] / math.sqrt(D_IN)) * XI_BAR[j] for j in range(D_IN))
    feat = -ETA * s / math.sqrt(D_IN)
    return (v - ETA * psi(chi * phi(h))) * phi(hb + feat), feat


@pytest.mark.parametrize("betas", [(0.0, 0.5), (0.9, 0.99), (0.99, 0.999)])
def test_shipped_adam_first_step_is_lean_adam_dir(betas):
    """`adamFirst_eq`: bias correction cancels both betas, giving Lean's g / (|g| + eps)."""
    initial = torch.tensor([[0.4, -1.2, 0.0], [2.1, 0.3, -0.7]], dtype=D)
    gradient = torch.tensor([[3.0, -0.25, 0.0], [-2.0, 1e-4, 0.8]], dtype=D)
    lr, eps = 0.17, 0.03
    parameter = initial.clone().requires_grad_(True)
    parameter.grad = gradient.clone()
    optimizer = EngineOptimizer(
        [{"optimizer": ADAM, "betas": betas, "params": [parameter], "lr": lr, "eps": eps, "direction": "adam"}])

    optimizer.step()

    lean_direction = gradient / (gradient.abs() + eps)
    torch.testing.assert_close(parameter, initial - lr * lean_direction, rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize("act", ["relu", "gelu", "silu"])
@pytest.mark.parametrize("xi", [torch.tensor([1.2, -0.7, 0.4], dtype=D),
                                torch.tensor([0.0, -1.1, 0.6], dtype=D)], ids=["mixed", "sparse"])
def test_adam_self_input_feature_change_is_coordinatewise_formula(act, xi):
    """The executed first Adam step on its training input is `adamFeat`, including exact GELU and SiLU."""
    U = torch.tensor([[0.4, -0.8, 1.1], [-1.3, 0.2, 0.7], [0.6, 1.4, -0.5], [-0.9, -0.3, 1.2]], dtype=D)
    v = torch.tensor([0.8, -1.1, 0.5, -0.7], dtype=D)
    n = len(v)
    U_exec = U.clone().requires_grad_(True)
    v_exec = v.clone().requires_grad_(True)
    optimizer = EngineOptimizer([
        {"optimizer": ADAM, "betas": BETAS, "params": [U_exec], "lr": ETA, "eps": EPS0 / n, "direction": "adam"},
        {"optimizer": ADAM, "betas": BETAS, "params": [v_exec], "lr": ETA, "eps": EPS0 / n, "direction": "adam"}])
    h0, f0 = _forward(U_exec, v_exec, act, 1 / n, xi)
    chi = f0.detach() - Y
    (0.5 * (f0 - Y) ** 2).backward()
    optimizer.step()

    row_factor = chi * v * _dphi(act, h0.detach())
    scaled_gradient = row_factor[:, None] * xi[None, :] / math.sqrt(D_IN)
    direction = scaled_gradient / (scaled_gradient.abs() + EPS0)
    expected = -ETA * (direction @ xi) / math.sqrt(D_IN)
    h1, _ = _forward(U_exec.detach(), v_exec.detach(), act, 1 / n, xi)
    torch.testing.assert_close(h1 - h0.detach(), expected, rtol=1e-13, atol=1e-14)
    assert expected.square().mean() > 0


@pytest.mark.parametrize("act", ["relu", "gelu", "silu"])
@pytest.mark.parametrize("control", ["zero_loss_derivative", "zero_input"])
def test_adam_self_input_zero_update_controls(act, control):
    """The self-input feature formula and executed update both vanish when χ or ξ vanishes."""
    U, v = _draw(8, 47)
    xi = torch.zeros(D_IN, dtype=D) if control == "zero_input" else XI
    U_exec = U.clone().requires_grad_(True)
    v_exec = v.clone().requires_grad_(True)
    h0, f0 = _forward(U_exec, v_exec, act, 1 / len(v), xi)
    target = float(f0.detach()) if control == "zero_loss_derivative" else Y
    optimizer = EngineOptimizer([
        {"optimizer": ADAM, "betas": BETAS, "params": [U_exec], "lr": ETA, "eps": EPS0 / len(v), "direction": "adam"},
        {"optimizer": ADAM, "betas": BETAS, "params": [v_exec], "lr": ETA, "eps": EPS0 / len(v), "direction": "adam"}])
    (0.5 * (f0 - target) ** 2).backward()
    optimizer.step()

    h1, _ = _forward(U_exec.detach(), v_exec.detach(), act, 1 / len(v), xi)
    torch.testing.assert_close(h1, h0.detach(), rtol=0, atol=0)


@pytest.mark.parametrize("act", ["tanh", "relu"])
def test_adam_step_is_the_row_map(act):
    """`adam_out_eq`, `adamU_hid`: the shipped optimizer's first step is u = g/(|g| + ε) and the stepped network
    is the row map at the realised χ."""
    n = 300
    U, v = _draw(n, 31)
    r = _adam_step(U, v, act)
    hb0 = torch_ops.linear(XI_BAR, U, 1, 1, factor=1 / math.sqrt(D_IN))
    out, feat = _adam_map(r["h"], hb0, v, r["chi"], act)
    assert torch.allclose(r["hb1"] - hb0, feat, rtol=1e-9, atol=1e-12)
    assert abs(r["f1"] - float(out.mean())) < 1e-12


@pytest.mark.parametrize("act", ["tanh", "relu"])
def test_adam_step_converges_to_its_limit(act):
    """f' → E adamMap(χ̊, Z) and ms(h̄' - h̄) → E adamFeat(χ̊, Z)² > 0, error ~ n^(-1/2)."""
    zh, zhb, zv, w = _quad3(64 if act == "tanh" else 96)
    out, feat = _adam_map(zh, zhb, zv, -Y, act)
    f_lim, feat_lim = float((w * out).sum()), float((w * feat ** 2).sum())
    assert feat_lim > 0.05
    f_err, feat_err = [], []
    for n in WIDTHS:
        runs = []
        for s in range(40):
            U, v = _draw(n, 5000 * n + s)
            r = _adam_step(U, v, act)
            r["feat"] = float(((r["hb1"] - torch_ops.linear(XI_BAR, U, 1, 1, factor=1 / math.sqrt(D_IN))) ** 2).mean())
            runs.append(r)
        f_err.append(math.sqrt(np.mean([(r["f1"] - f_lim) ** 2 for r in runs])))
        feat_err.append(math.sqrt(np.mean([(r["feat"] - feat_lim) ** 2 for r in runs])))
    ns = np.array(WIDTHS, dtype=float)
    for err in (f_err, feat_err):
        assert err[-1] < 4.0 / math.sqrt(WIDTHS[-1]) + 2e-3, (err, f_lim, feat_lim)
        assert -0.8 < _slope(ns, err) < -0.25, (err, _slope(ns, err))


def test_engine_adam_rules_run_the_same_step():
    """derive_for(mlp(depth=1), ADAM): feature/output change Θ(1), lr(W_in) Θ(1), eps(W_in) ∝ 1/n,
    lr(W_out) ∝ 1/n, eps(W_out) Θ(1); rendered in its gauge (base constants lr_in = η/√d, eps_in = √d ε / n,
    lr_out = η, eps_out = ε) the shipped optimizer takes the Lean gauge's step."""
    d = derive_for(mlp(depth=1, act="tanh", biases=False), ADAM)
    rules = parameterize(d, ADAM)
    assert d.delta["W_in"] == Mono.of() and d.delta["W_out"] == Mono.of()
    assert rules["W_in"].lr == Mono.of() and rules["W_in"].eps == Mono.of(width=-1)
    assert rules["W_out"].lr == Mono.of(width=-1) and rules["W_out"].eps == Mono.of()
    n = 1024
    U, v = _draw(n, 41)
    ref = _adam_step(U, v, "tanh")
    val = lambda mono: mono.value({"width": float(n)})
    w_in = (U / math.sqrt(D_IN) * val(rules["W_in"].init_std)).requires_grad_(True)
    w_out = (v * val(rules["W_out"].init_std)).reshape(1, n).requires_grad_(True)
    opt = EngineOptimizer([
        {"optimizer": ADAM, "betas": BETAS, "params": [w_in], "lr": ETA / math.sqrt(D_IN) * val(rules["W_in"].lr),
         "eps": math.sqrt(D_IN) * EPS0 * val(rules["W_in"].eps), "direction": "adam"},
        {"optimizer": ADAM, "betas": BETAS, "params": [w_out], "lr": ETA * val(rules["W_out"].lr), "eps": EPS0 * val(rules["W_out"].eps),
         "direction": "adam"}])
    f = torch_ops.linear(torch.tanh(torch_ops.linear(XI, w_in, 1, 1)), w_out, 1, 1)[0]
    (0.5 * (f - Y) ** 2).backward()
    opt.step()
    with torch.no_grad():
        hb = torch_ops.linear(XI_BAR, w_in, 1, 1)
        f1 = torch_ops.linear(torch.tanh(hb), w_out, 1, 1)[0]
    assert torch.allclose(hb, ref["hb1"], rtol=1e-9, atol=1e-11)
    assert abs(float(f1) - ref["f1"]) < 1e-10


# ----- training_batch_sgd_limit / training_adam_multistep_limit (row programs) -----------------------------------

XIS = [XI, torch.tensor([-0.4, 1.1, 0.3], dtype=D)]
YS = [1.0, -0.5]
PHI = {"tanh": torch.tanh, "relu": torch.relu}


def _rows_quad(n_quad=20):
    """Gauss-Hermite nodes for a row r ~ N(0, I_(d+1)): (u (K, d), v (K,), weights)."""
    points, weights = normal_grid(n_quad, D_IN + 1)
    pts, wts = torch.tensor(points, dtype=D), torch.tensor(weights, dtype=D)
    return pts[:, :D_IN], pts[:, D_IN], wts


def _rows_mc(k=2_000_000, seed=777):
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(k, D_IN + 1, generator=g, dtype=D)
    return r[:, :D_IN], r[:, D_IN], torch.full((k,), 1.0 / k, dtype=D)


def _hu(u, x):
    return u @ x / math.sqrt(D_IN)


def _batch_grads(u, v, thetas, act):
    """Per-row batch gradients (rescaled by n): g_u = (1/B) Σ_b θ_b v φ'(h_b) ξ_b/√d, g_v = (1/B) Σ_b θ_b φ(h_b)."""
    B = len(XIS)
    gu = sum(th * (v * _dphi(act, _hu(u, xi)))[:, None] * xi[None, :] / math.sqrt(D_IN)
             for th, xi in zip(thetas, XIS)) / B
    gv = sum(th * PHI[act](_hu(u, xi)) for th, xi in zip(thetas, XIS)) / B
    return gu, gv


def _sgd_rows(u, v, act, steps, eta, w=None, thetas_given=None, sample_weights=None):
    """`rsB`: the per-row recursion. Limit mode (w given): θ_(t,b) = E[v φ(h_b)] - y_b (`thetaStarB`)."""
    thetas_all = []
    for t in range(steps):
        if thetas_given is None:
            weights = sample_weights if sample_weights is not None else [1.0] * len(XIS)
            thetas = [a * (float((w * v * PHI[act](_hu(u, xi))).sum()) - y)
                      for a, xi, y in zip(weights, XIS, YS)]
        else:
            thetas = thetas_given[t]
        thetas_all.append(thetas)
        gu, gv = _batch_grads(u, v, thetas, act)
        u, v = u - eta * gu, v - eta * gv
    return u, v, thetas_all


def _adam_rows(u, v, act, steps, eta, eps0, betas, w=None, thetas_given=None):
    """`rsA`: per-row Adam with rescaled moments m (= n m_exec) and N (= n √w_exec)."""
    b1, b2 = betas
    m, N = torch.zeros_like(u), torch.zeros_like(u)
    mv, Nv = torch.zeros_like(v), torch.zeros_like(v)
    thetas_all = []
    for t in range(steps):
        if thetas_given is None:
            thetas = [float((w * v * PHI[act](_hu(u, xi))).sum()) - y for xi, y in zip(XIS, YS)]
        else:
            thetas = thetas_given[t]
        thetas_all.append(thetas)
        gu, gv = _batch_grads(u, v, thetas, act)
        m, mv = b1 * m + (1 - b1) * gu, b1 * mv + (1 - b1) * gv
        N, Nv = torch.sqrt(b2 * N ** 2 + (1 - b2) * gu ** 2), torch.sqrt(b2 * Nv ** 2 + (1 - b2) * gv ** 2)
        c1, c2 = 1 - b1 ** (t + 1), 1 - b2 ** (t + 1)
        u = u - eta * (m / c1) / (N / math.sqrt(c2) + eps0)
        v = v - eta * (mv / c1) / (Nv / math.sqrt(c2) + eps0)
    return u, v, thetas_all, (m, N)


def _train_batch(U, v, act, steps, opt="sgd", eta=ETA_T, eps0=EPS0, betas=BETAS, sample_weights=None):
    """Executed run: mean loss over the batch, autograd through torch_ops; SGD (lr η n) or the shipped
    `EngineOptimizer` Adam (lr η, eps ε/n)."""
    n = v.shape[0]
    U = U.clone().requires_grad_(True)
    v = v.clone().requires_grad_(True)
    optim = None
    if opt == "adam":
        optim = EngineOptimizer([{"optimizer": ADAM, "betas": betas, "params": [U], "lr": eta, "eps": eps0 / n, "direction": "adam"},
                                 {"optimizer": ADAM, "betas": betas, "params": [v], "lr": eta, "eps": eps0 / n, "direction": "adam"}])
    weights = sample_weights if sample_weights is not None else [1.0] * len(XIS)
    chis = []
    for _ in range(steps):
        fs = [_forward(U, v, act, 1 / n, xi)[1] for xi in XIS]
        chis.append([a * (float(f.detach()) - y) for a, f, y in zip(weights, fs, YS)])
        loss = sum(a * 0.5 * (f - y) ** 2 for a, f, y in zip(weights, fs, YS)) / len(XIS)
        if optim is None:
            gU, gv = torch.autograd.grad(loss, (U, v))
            with torch.no_grad():
                U = (U - eta * n * gU).requires_grad_(True)
                v = (v - eta * n * gv).requires_grad_(True)
        else:
            optim.zero_grad()
            loss.backward()
            optim.step()
    with torch.no_grad():
        hb, fb = _forward(U, v, act, 1 / n, XI_BAR)
    state = optim.state[U] if optim is not None else None
    return {"chis": chis, "U": U.detach(), "v": v.detach(), "hb": hb, "f_bar": float(fb), "state": state}


@pytest.mark.parametrize("opt", ["sgd", "adam"])
@pytest.mark.parametrize("act", ["tanh", "relu"])
def test_batch_run_is_the_row_recursion(opt, act):
    """`trajB_rows` / `trajA_rows`: the executed batch run is the per-row recursion at the realised χ_(t,b);
    Adam's moments are m/n and N²/n²."""
    n, steps = 200, T_STEPS
    U, v = _draw(n, 51)
    r = _train_batch(U, v, act, steps, opt)
    if opt == "sgd":
        u_t, v_t, _ = _sgd_rows(U, v, act, steps, ETA_T, thetas_given=r["chis"])
    else:
        u_t, v_t, _, (m, N) = _adam_rows(U, v, act, steps, ETA_T, EPS0, BETAS, thetas_given=r["chis"])
        assert torch.allclose(r["state"]["m"], m / n, rtol=1e-8, atol=1e-14)
        assert torch.allclose(r["state"]["v"], N ** 2 / n ** 2, rtol=1e-8, atol=1e-16)
    assert torch.allclose(u_t, r["U"], rtol=1e-9, atol=1e-11)
    assert torch.allclose(v_t, r["v"], rtol=1e-9, atol=1e-11)


def test_weighted_sgd_batch_is_the_row_recursion():
    """`training_batch_sgd_limit` includes arbitrary unequal fixed sample weights by taking
    dloss b = weight_b * loss'_b; the exact executed SGD run is still `rsB`."""
    n, steps = 200, T_STEPS
    U, v = _draw(n, 57)
    weights = [0.25, 1.75]
    r = _train_batch(U, v, "tanh", steps, "sgd", sample_weights=weights)
    u_t, v_t, _ = _sgd_rows(U, v, "tanh", steps, ETA_T, w=torch.ones(n, dtype=U.dtype) / n,
                            sample_weights=weights)
    unweighted = _train_batch(U, v, "tanh", steps, "sgd")
    assert torch.allclose(u_t, r["U"], rtol=1e-9, atol=1e-11)
    assert torch.allclose(v_t, r["v"], rtol=1e-9, atol=1e-11)
    assert not torch.allclose(r["U"], unweighted["U"], rtol=1e-6, atol=1e-8)
    assert not torch.allclose(r["v"], unweighted["v"], rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("opt", ["sgd", "adam"])
@pytest.mark.parametrize("act", ["tanh", "relu"])
def test_batch_run_converges_to_row_program_limit(opt, act):
    """χ_(t,b) → χ̊_(t,b), the test output and ms(h̄^T - h̄^0) after T = 3 steps → the limit recursion
    (`thetaStarB` / `thetaStarA`; quadrature for tanh, Monte Carlo for relu), ~ n^(-1/2)."""
    u0, v0, w = _rows_quad() if act == "tanh" else _rows_mc()
    if opt == "sgd":
        u, v, th = _sgd_rows(u0, v0, act, T_STEPS, ETA_T, w=w)
    else:
        u, v, th, _ = _adam_rows(u0, v0, act, T_STEPS, ETA_T, EPS0, BETAS, w=w)
    lim_f = float((w * v * PHI[act](_hu(u, XI_BAR))).sum())
    lim_feat = float((w * (_hu(u, XI_BAR) - _hu(u0, XI_BAR)) ** 2).sum())
    assert lim_feat > 0.02 and max(abs(a - b) for a, b in zip(th[-1], th[0])) > 0.02
    errs = {"chi": [], "f": [], "feat": []}
    for n in WIDTHS:
        runs = []
        for s in range(30):
            U, vv = _draw(n, 9000 * n + s)
            r = _train_batch(U, vv, act, T_STEPS, opt)
            r["feat"] = float(((r["hb"] - torch_ops.linear(XI_BAR, U, 1, 1, factor=1 / math.sqrt(D_IN))) ** 2).mean())
            runs.append(r)
        errs["chi"].append(math.sqrt(np.mean([max(abs(a - b) for ca, cb in zip(r["chis"], th)
                                                  for a, b in zip(ca, cb)) ** 2 for r in runs])))
        errs["f"].append(math.sqrt(np.mean([(r["f_bar"] - lim_f) ** 2 for r in runs])))
        errs["feat"].append(math.sqrt(np.mean([(r["feat"] - lim_feat) ** 2 for r in runs])))
    ns = np.array(WIDTHS, dtype=float)
    tol = 5.0 if act == "tanh" else 8.0
    for k, err in errs.items():
        assert err[-1] < tol / math.sqrt(WIDTHS[-1]), (k, err)
        assert -0.85 < _slope(ns, err) < -0.25, (k, err, _slope(ns, err))


def test_adam_moment_bound():
    """`rsA_moment_bound`: |m| ≤ K_t N with K_0 = 0, K_(t+1) = β₁ K_t/√β₂ + (1-β₁)/√(1-β₂)."""
    u0, v0, w = _rows_mc(200_000, 3)
    b1, b2 = BETAS
    K = 0.0
    for t in range(1, 6):
        _, _, _, (m, N) = _adam_rows(u0, v0, "tanh", t, ETA_T, EPS0, BETAS, w=w)
        K = b1 * K / math.sqrt(b2) + (1 - b1) / math.sqrt(1 - b2)
        assert bool((m.abs() <= K * N + 1e-12).all())


MOVE_THETAS = [(1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (1.0, -1.0, 0.0, 0.0)]
MOVE_FLOOR = 1e-12      # float64 rounding of an O(1) recompute is ~1e-16; real moves are O(η)


def _theta_features(U, v, act, thetas, betas):
    """The row `rsA` at a prescribed θ (not `trajA`): batch 1, the input XI repeated, time-varying loss
    L_s(f) = θ_s f (∂L/∂f = θ_s) through the shipped `EngineOptimizer` Adam (lr η, eps ε/n): φ(h^s(XI)) for s = 0..T."""
    n = v.shape[0]
    U = U.clone().requires_grad_(True)
    v = v.clone().requires_grad_(True)
    optim = EngineOptimizer([{"optimizer": ADAM, "betas": betas, "params": [U], "lr": ETA_T, "eps": EPS0 / n, "direction": "adam"},
                             {"optimizer": ADAM, "betas": betas, "params": [v], "lr": ETA_T, "eps": EPS0 / n, "direction": "adam"}])
    feats = []
    for theta in thetas:
        h, f = _forward(U, v, act, 1 / n, XI)
        feats.append(torch_ops.act(h.detach(), act))
        optim.zero_grad()
        (theta * f).backward()
        optim.step()
    with torch.no_grad():
        feats.append(torch_ops.act(_forward(U, v, act, 1 / n, XI)[0], act))
    return feats


LIVE_REGION = {"relu": (0.0, math.inf), "relu6": (0.0, 6.0), "hardsigmoid": (-3.0, 3.0)}   # φ' ≠ 0 there; else on R


def _live_fraction(act):
    """Width-limit fraction of units a step can move: h ~ N(0, |ξ|²/d) at init, a unit is live iff φ'(h) ≠ 0."""
    lo, hi = LIVE_REGION.get(act, (-math.inf, math.inf))
    scale = math.sqrt(2 * float(XI @ XI) / D_IN)
    return 0.5 * (math.erf(hi / scale) - math.erf(lo / scale))


def _assert_moving_dichotomy(before, after, predicted, act, what):
    """Null side exact (every unit bitwise unchanged); moving side: at least half the live fraction of the units
    moves (the other half allows rows that cross a kink within the t steps)."""
    if predicted:
        assert float(((after - before).abs() > MOVE_FLOOR).double().mean()) >= _live_fraction(act) / 2, what
    else:
        assert torch.equal(after, before), what


@pytest.mark.parametrize("act, betas", [
    *[(a, b) for a in ("relu", "silu", "gelu") for b in [(0.0, 0.999), (0.9, 0.999), (0.0, 0.0)]],
    *[(a, b) for a in ("tanh", "sigmoid", "relu6", "hardsigmoid")
      for b in [(0.0, 0.999), (0.9, 0.999), (0.0, 0.0), (0.9, 0.0)]]])
@pytest.mark.torch_threads(2)
def test_adam_moving_event_dichotomy_on_shipped_optimizer(act, betas):
    """`adam_moving_event_iff` (`_slow` for tanh/sigmoid): step t+1 moves φ(h) iff θ_t ≠ 0 or (β₁ > 0 and an earlier
    θ_q ≠ 0); `adam_cumulative_moving_event_iff` (`_exp`, `_flat`, `_flat_left`): φ(h^t) ≠ φ(h^0) iff some θ_q ≠ 0,
    q < t. Executed at width n: the false side is exactly zero on every unit (zero first moments); the true side (a
    positive-measure row set in the limit) must move half the live fraction of units. Each check runs only where
    it is proved: per step not for relu6/hardsigmoid (it can fail, `relu6_adam_moving_event_counterexample`); cumulative
    for any β₂ except silu/gelu, which need β₂ > 0."""
    b1, b2 = betas
    per_step = act not in ("relu6", "hardsigmoid")
    cumulative = b2 > 0 or act not in ("silu", "gelu")
    for seed in (0, 1, 2):
        U, v = _draw(512, 900 + seed)
        for thetas in MOVE_THETAS:
            feats = _theta_features(U, v, act, thetas, betas)
            for t in range(len(thetas)):
                if per_step:
                    step = thetas[t] != 0 or (b1 > 0 and any(q != 0 for q in thetas[:t]))
                    _assert_moving_dichotomy(feats[t], feats[t + 1], step, act, ("step", seed, thetas, t + 1))
                if cumulative:
                    _assert_moving_dichotomy(feats[0], feats[t + 1], any(q != 0 for q in thetas[:t + 1]),
                                             act, ("cumulative", seed, thetas, t + 1))


def test_engine_adam_rules_run_the_same_multistep_run():
    """The engine's Adam rules (rendered as in `test_engine_adam_rules_run_the_same_step`) for 3 batch steps."""
    d = derive_for(mlp(depth=1, act="tanh", biases=False), ADAM)
    rules = parameterize(d, ADAM)
    n = 1024
    U, v = _draw(n, 61)
    ref = _train_batch(U, v, "tanh", T_STEPS, "adam")
    val = lambda mono: mono.value({"width": float(n)})
    w_in = (U / math.sqrt(D_IN) * val(rules["W_in"].init_std)).requires_grad_(True)
    w_out = (v * val(rules["W_out"].init_std)).reshape(1, n).requires_grad_(True)
    opt = EngineOptimizer([
        {"optimizer": ADAM, "betas": BETAS, "params": [w_in], "lr": ETA_T / math.sqrt(D_IN) * val(rules["W_in"].lr),
         "eps": math.sqrt(D_IN) * EPS0 * val(rules["W_in"].eps), "direction": "adam"},
        {"optimizer": ADAM, "betas": BETAS, "params": [w_out], "lr": ETA_T * val(rules["W_out"].lr), "eps": EPS0 * val(rules["W_out"].eps),
         "direction": "adam"}])
    for _ in range(T_STEPS):
        fs = [torch_ops.linear(torch.tanh(torch_ops.linear(xi, w_in, 1, 1)), w_out, 1, 1)[0] for xi in XIS]
        loss = sum(0.5 * (f - y) ** 2 for f, y in zip(fs, YS)) / len(XIS)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        hb = torch_ops.linear(XI_BAR, w_in, 1, 1)
        f_bar = torch_ops.linear(torch.tanh(hb), w_out, 1, 1)[0]
    assert torch.allclose(hb, ref["hb"], rtol=1e-8, atol=1e-10)
    assert abs(float(f_bar) - ref["f_bar"]) < 1e-9


@pytest.mark.parametrize("opt", ["sgd", "adam"])
def test_relu_limit_preactivation_has_no_atom(opt):
    """The NO-ATOM hypothesis of the relu branch, measured: for the limit recursion (relu, Monte Carlo rows)
    P(|h_b^s| < δ) / (2δ) stays bounded as δ shrinks at steps s = 1, 2 (a bounded density near 0, so no atom),
    and P(|h_b^s| < δ) → 0."""
    u0, v0, w = _rows_mc(4_000_000, 99)
    for s in (1, 2):
        if opt == "sgd":
            u, _, _ = _sgd_rows(u0, v0, "relu", s, ETA_T, w=w)
        else:
            u, _, _, _ = _adam_rows(u0, v0, "relu", s, ETA_T, EPS0, BETAS, w=w)
        for xi in XIS:
            h = _hu(u, xi)
            ratios = []
            for delta in (0.1, 0.03, 0.01, 0.003):
                p = float((h.abs() < delta).double().mean())
                ratios.append(p / (2 * delta))
            assert max(ratios) < 3.0, ratios                     # density near 0 bounded (N(0,1) has 0.4)
            assert ratios[-1] < 2 * ratios[0] + 0.1, ratios      # no growth as δ → 0: no atom
            assert ratios[-1] > 0.0                               # non-degenerate (mass near 0 exists)
