"""Area StepConstants (tensor_engine/claims/step_constants.py): the step-1 limit coefficients.

The Lean theorems are exact for the Gaussian models; these tests check, in float64 on CPU with the executed ops
(`torch_optim.orthogonalise`, `causal_softmax`, `calculus.Elementwise.execute`):
  * each claim's constants are the single objects the engine reads (patching a claim changes `step_constants`);
  * the exact gains and step sizes of SGD / sign / Muon for a rank-one gradient;
  * the expected gains of Gaussian backward signals, the function-space step of a sign update and the norm mean, by Monte
    Carlo against the closed forms;
  * the softmax backward map's second moment against torch autograd.
"""
from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.primitives.softmax import build_score_rows, mean_sum_p2, softmax_draws

import math
from fractions import Fraction

import numpy as np
import pytest
import mpmath as mp
import torch

from tensor_engine import step_constants as sc
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.claims import (SOFTMAX_BACKWARD_SECOND_MOMENT, STEP_FIRST_ORDER_GAIN, STEP_FUNCTION_SPACE_SIGN,
                                  STEP_GAIN_GAUSSIAN, STEP_GAUSSIAN_ATOMS, STEP_NORM_MEAN)
from tensor_engine.claims.step_constants import CLAIMS, SIGN_MEAN, ConstClaim, Exact
from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, orthogonalise
from tensor_engine.calculus import Elementwise
from tests import bands
from tests.patching import patch_claim
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import _ratios_of

BETAS = (0.9, 0.99)    # a param group's (no first step these tests take reads them)

MLP_BASE = {"in": 8, "hidden": 16, "out": 8}

D = torch.float64


# ----- the constants are single objects ---------------------------------------------------------------------------------

def test_the_sign_constant_is_the_gaussian_absolute_mean():
    with mp.workdps(30):
        assert abs(SIGN_MEAN.value - float(mp.sqrt(2 / mp.pi))) < 1e-15
    assert SIGN_MEAN.lean == "Real.sqrt (2 / Real.pi)"
    for claim in (STEP_GAUSSIAN_ATOMS, STEP_GAIN_GAUSSIAN, STEP_FUNCTION_SPACE_SIGN, STEP_NORM_MEAN):
        assert claim.value("sign_mean") == SIGN_MEAN.value
        assert "{k_sign_mean}" in claim.lean_identity and "Real.sqrt (2 / Real.pi)" in claim.lean()


def test_every_claim_is_a_const_claim_with_lean_text_for_each_constant():
    for claim in CLAIMS:
        assert isinstance(claim, ConstClaim)
        for name, _ in claim.exact:
            assert "{k_" + name + "}" in claim.lean_identity, (claim.name, name)
        assert "{k_" not in claim.lean(), claim.name            # every placeholder is filled


def test_the_quintic_is_the_executed_one_and_its_five_step_value_is_enclosed():
    a, b, c = (STEP_FIRST_ORDER_GAIN.value(n) for n in ("ns_a", "ns_b", "ns_c"))
    assert (float(a), float(b), float(c)) == tuple(NEWTON_SCHULZ)
    for name, decimal in (("ns_a", "3.4445"), ("ns_b", "-4.7750"), ("ns_c", "2.0315")):
        assert decimal in STEP_FIRST_ORDER_GAIN.lean_identity
    t = Fraction(1)
    for _ in range(NEWTON_SCHULZ_STEPS):
        t = a * t + b * t ** 3 + c * t ** 5
    assert STEP_FIRST_ORDER_GAIN.value("ns_lo") <= t <= STEP_FIRST_ORDER_GAIN.value("ns_hi")
    assert abs(sc.ns_iterate(NEWTON_SCHULZ_STEPS, 1.0) - float(t)) < 1e-12


def test_rules_compute_from_their_claims(monkeypatch):
    """Changing a claim's constant changes what the engine computes from it: the sign step's constant doubles the sign
    step's gain, a different quintic coefficient changes Muon's step."""
    column = sc.Column(4, 1.0, 1.0)
    law = sc.GradientLaw(3, (column,), 1.0, sc.Stat(1.0), 5.0, True, sc.Stat(1.0))
    from tensor_engine.calculus import Elementwise
    base = Elementwise().first_step(law, BETAS).gain
    twice = ConstClaim(**{**STEP_GAIN_GAUSSIAN.__dict__, "exact": (("sign_mean", Exact("2 * x", 2 * SIGN_MEAN.value)),)})
    patch_claim(monkeypatch, sc, "STEP_GAIN_GAUSSIAN", twice)
    assert Elementwise().first_step(law, BETAS).gain == pytest.approx(2 * base, rel=1e-12)
    changed = ConstClaim(**{**STEP_FIRST_ORDER_GAIN.__dict__, "constants": (
        ("ns_a", Fraction(3)), ("ns_b", STEP_FIRST_ORDER_GAIN.value("ns_b")), ("ns_c", STEP_FIRST_ORDER_GAIN.value("ns_c")),
        ("ns_lo", Fraction(0)), ("ns_hi", Fraction(0)))})
    before = sc.ns_iterate(5, 1.0)
    patch_claim(monkeypatch, sc, "STEP_FIRST_ORDER_GAIN", changed)
    assert sc.ns_iterate(5, 1.0) != before


def test_the_engine_functions_read_the_claims_they_apply():
    from tensor_engine.claim_readers import readers
    found = readers()
    assert "step_constants.sign_mean" in found["step_gaussian_atoms"]
    assert "step_constants.ns_iterate" in found["step_first_order_gain"]
    assert "step_constants.expected_l1" in found["step_gain_gaussian"]
    assert "step_constants.sign_function_space" in found["step_function_space_sign"]
    assert "step_constants.chi_mean" in found["step_norm_mean"]
    assert any(label.startswith("primitives.softmax") for label in found["softmax_backward_second_moment"])
    assert "step_constants.muon_rank_cap_range" in found["muon_rank_cap"]
    assert "step_constants.shared_factor" in found["step_function_space_coherent"]


# ----- step_gaussian_atoms ------------------------------------------------------------------------------------------------

def test_gaussian_atoms_by_quadrature():
    from tensor_engine.constants import gaussian_mean
    assert gaussian_mean(np.abs) == pytest.approx(SIGN_MEAN.value, rel=1e-13)
    assert gaussian_mean(lambda z: z ** 2) == pytest.approx(1.0, rel=1e-13)
    assert gaussian_mean(lambda z: z * np.sign(z)) == pytest.approx(SIGN_MEAN.value, rel=1e-13)
    assert gaussian_mean(lambda z: np.sign(z) ** 2) == pytest.approx(1.0, rel=1e-13)


# ----- step_first_order_gain: exact, executed -----------------------------------------------------------------------------

@pytest.mark.parametrize("k", [0.7, -1.3])
def test_rank_one_gains_and_step_sizes_of_the_executed_steps(k):
    g = torch.Generator().manual_seed(0)
    delta, x = torch.randn(7, generator=g, dtype=D), torch.randn(5, generator=g, dtype=D)
    G = k * torch.outer(delta, x)
    # SGD
    assert float((G * G).sum()) == pytest.approx(k ** 2 * float(delta.pow(2).sum() * x.pow(2).sum()), rel=1e-12)
    # sign (Adam at eps ~ 0, first step): gain ||G||_1 = |k| ||delta||_1 ||x||_1, step size sqrt(#nonzero)
    u = Elementwise().execute(G, {}, 1, (0.9, 0.99), 1e-30)
    assert float((G * u).sum()) == pytest.approx(abs(k) * float(delta.abs().sum() * x.abs().sum()), rel=1e-10)
    assert float(u.pow(2).sum()) == pytest.approx(7 * 5, rel=1e-10)
    # Muon: the executed Newton-Schulz at eps ~ 0: gain s p^5(1), step size p^5(1), s = |k| ||delta|| ||x||
    out = orthogonalise(G, eps=1e-30)
    s = abs(k) * float(delta.norm() * x.norm())
    p5 = sc.ns_iterate(NEWTON_SCHULZ_STEPS, 1.0)
    assert float((G * out).sum()) == pytest.approx(s * p5, rel=1e-9)
    assert float(out.norm()) == pytest.approx(p5, rel=1e-9)
    assert 0.69643 <= p5 <= 0.69644
    # the damping eps: t = s / (s + eps)
    eps = 0.3 * s
    out = orthogonalise(G, eps=eps)
    t = s / (s + eps)
    assert float((G * out).sum()) == pytest.approx(s * sc.ns_iterate(NEWTON_SCHULZ_STEPS, t), rel=1e-9)


# ----- step_gain_gaussian, step_function_space_sign, step_norm_mean by Monte Carlo ---------------------------------------

def test_expected_gains_of_gaussian_backward_signals():
    m, K, n, k, sigma, N = 3, 4, 5, 0.8, 1.7, 400_000
    g = torch.Generator().manual_seed(1)
    x = torch.randn(K, n, generator=g, dtype=D)
    Z = torch.randn(N, m, K, generator=g, dtype=D)
    G = k * torch.einsum("amu,un->amn", sigma * Z, x)
    energy = x.pow(2).sum(0)
    l1_draws, f2_draws = G.abs().sum((1, 2)).numpy(), G.pow(2).sum((1, 2)).numpy()      # one per independent draw
    l1, f2 = float(l1_draws.mean()), float(f2_draws.mean())
    want_l1 = m * abs(k) * sigma * SIGN_MEAN.value * float(energy.sqrt().sum())
    want_f2 = m * k ** 2 * sigma ** 2 * float(energy.sum())
    assert l1 == pytest.approx(want_l1, rel=bands.mean_rel(l1_draws, want_l1, tests=4))
    assert f2 == pytest.approx(want_f2, rel=bands.mean_rel(f2_draws, want_f2, tests=4))
    # the law's own expectation with deterministic lookup columns
    columns = sc.lookup_columns(energy.tolist(), sc.Stat(sigma))      # (one-use roots would differ: the columns here are counts)
    law = sc.GradientLaw(m, tuple(sc.Column(1, c.energy, math.sqrt(c.energy)) for c in columns), k, sc.Stat(sigma), K, True, None)
    want_l1, want_f2 = sc.expected_l1(law), sc.expected_f2(law)
    assert l1 == pytest.approx(want_l1, rel=bands.mean_rel(l1_draws, want_l1, tests=4))
    assert f2 == pytest.approx(want_f2, rel=bands.mean_rel(f2_draws, want_f2, tests=4))


def test_the_function_space_step_of_a_sign_update():
    m, V, sigma, N = 6, 4, 0.9, 400_000
    ell = [0.5, -1.2, 0.3, 0.8]
    g = torch.Generator().manual_seed(2)
    Z = torch.randn(N, m, V, generator=g, dtype=D)
    J = sigma * Z                                              # J[a, i, w]: logit w's weight on output i
    delta = torch.einsum("aiw,w->ai", J, torch.tensor(ell, dtype=D))
    tests = 2 * V + 1
    for v in range(V):
        d_v = (J[:, :, v] * torch.sign(delta)).sum(1).numpy()
        mean, second = sc.sign_function_space(m, sigma, ell, v)
        assert float(d_v.mean()) == pytest.approx(mean, abs=bands.mean(d_v, tests=tests))
        assert float((d_v ** 2).mean()) == pytest.approx(second, rel=bands.mean_rel(d_v ** 2, second, tests=tests))
    # the aligned parts' total is the first-order gain: sum_v l_v E D_v = E ||delta||_1
    total = sum(ell[v] * sc.sign_function_space(m, sigma, ell, v)[0] for v in range(V))
    gain = delta.abs().sum(1).numpy()
    assert float(gain.mean()) == pytest.approx(total, rel=bands.mean_rel(gain, total, tests=tests))


def test_the_norm_mean():
    assert sc.chi_mean(1) == SIGN_MEAN.value
    assert 1 / math.sqrt(3) <= sc.chi_mean(1) <= 1
    for K in (2, 3, 8, 50, 1000):
        assert K / math.sqrt(K + 2) <= sc.chi_mean(K) <= math.sqrt(K)               # the proved bracket
        exact = math.sqrt(2) * math.exp(math.lgamma((K + 1) / 2) - math.lgamma(K / 2))        # the chi mean
        assert sc.chi_mean(K) == pytest.approx(exact, rel=1e-9)
    g = torch.Generator().manual_seed(3)
    ks = (2, 5, 20)
    for K in ks:
        norms = torch.randn(400_000, K, generator=g, dtype=D).norm(dim=1).numpy()
        assert float(norms.mean()) == pytest.approx(sc.chi_mean(K), rel=bands.mean_rel(norms, sc.chi_mean(K), tests=len(ks)))


def test_the_gamma_matched_root_mean():
    """E sqrt(sum of K i.i.d. energies) for a heavy-tailed entry (a gelu output, kurtosis 7), within 1% of Monte Carlo; the
    Gaussian case is the chi mean."""
    from tensor_engine import constants
    r = 1.0
    ms = constants.act_rms("gelu", r) ** 2
    kurt = constants.act_kurtosis("gelu", r)
    g = torch.Generator().manual_seed(4)
    z = torch.randn(400_000, 8, generator=g, dtype=D)
    x = torch.as_tensor(constants.ACTIVATIONS["gelu"](z.numpy()))
    assert float(x.pow(2).sum(1).sqrt().mean()) == pytest.approx(sc.gamma_root(8, math.sqrt(ms), kurt), rel=0.01)
    assert sc.gamma_root(8, 1.0, 3.0) == pytest.approx(sc.chi_mean(8), rel=1e-12)
    assert sc.gamma_root_var(7, 0.0) == pytest.approx(math.sqrt(7), rel=1e-12)


# ----- softmax_backward_second_moment against autograd -------------------------------------------------------------------

def test_softmax_backward_second_moment_against_autograd():
    T, sigma, N = 6, 0.7, 40_000
    g = torch.Generator().manual_seed(5)
    scores = torch.randn(1, T, T, generator=g, dtype=D)                       # one head, fixed scores
    s = scores.expand(N, T, T).clone().requires_grad_(True)
    p = causal_softmax(s)
    dP = sigma * torch.randn(N, T, T, generator=g, dtype=D)                     # uncorrelated weight gradients
    p.backward(dP)
    dS = s.grad
    P = causal_softmax(scores)[0]
    queries = (0, 2, T - 1)
    rel = bands.second_moment_rel(N, 3, tests=sum(q + 1 for q in queries))        # dS is Gaussian given the fixed scores
    roundoff = (T * torch.finfo(D).eps * float(dP.abs().max())) ** 2             # P = 1 (q = 0): dS = dP - dP, predicted 0
    for q in queries:
        energy = (P[q] ** 2).sum()
        for k in range(q + 1):
            predicted = sigma ** 2 * P[q, k] ** 2 * (1 - 2 * P[q, k] + energy)
            assert float(dS[:, q, k].pow(2).mean()) == pytest.approx(float(predicted), rel=rel, abs=roundoff)
        if q < T - 1:
            assert float(dS[:, q, q + 1:].abs().max()) == 0.0           # masked scores get no gradient


def test_the_softmax_backward_energy_reads_the_claims_formula(monkeypatch):
    formula = SOFTMAX_BACKWARD_SECOND_MOMENT.formula
    # exact cases: one key, uniform weights (sigma^2 (K - 1) / K^2, matching softmax_derivative in expectation)
    assert build_score_rows(np.ones((1, 1), dtype=bool), 0.7, formula) is None     # one key: no score gradient
    assert float(formula(np.full(8, 1 / 8))) == pytest.approx(7 / 64)
    assert build_score_rows(np.ones((8, 8), dtype=bool), 0.0, formula).energy == pytest.approx(7 / 64)
    # averaged over Gaussian scores: against an independent draw (both are means of independent per-row draws: the
    # engine's are its fixed-seed `softmax_draws`)
    rng = np.random.default_rng(7)
    s = rng.standard_normal((200_000, 8))
    p = np.exp(s) / np.exp(s).sum(1, keepdims=True)
    engine_p = softmax_draws(8, 1.0)
    for engine, rows, engine_rows in (
            (build_score_rows(np.ones((8, 8), dtype=bool), 1.0, formula).energy,
             (p ** 2 * (1 - 2 * p + (p ** 2).sum(1, keepdims=True))).sum(1), formula(engine_p)),
            (mean_sum_p2(8, 1.0), (p ** 2).sum(1), (engine_p ** 2).sum(1))):
        band = math.hypot(bands.mean(rows, tests=2), bands.mean(engine_rows, tests=2))
        assert engine == pytest.approx(float(rows.mean()), abs=band)
    assert mean_sum_p2(1, 0.7) == 1.0
    # the primitive reads the claim: a changed formula changes its backward rule
    from tensor_engine import claims as claims_package
    from tensor_engine.primitives import softmax as softmax_module
    from types import SimpleNamespace

    from tensor_engine.primitives.keymask import Visibility
    from tensor_engine.step_constants import Stat, StepContext

    # the op has no key count: the 8 query positions
    context = StepContext(SimpleNamespace(notes={"out": (1.0, Visibility("causal"))}, position_count=lambda expr: 8), 1, 8, tracked=frozenset())
    op = type("Op", (), {"output": "out", "attrs": {}, "inputs": (SimpleNamespace(name="scores"),)})()
    before = softmax_module.Softmax().first_step(op, [Stat(1.0)], None, context).backward(Stat(1.0))[0].rms
    doubled = ConstClaim(**{**SOFTMAX_BACKWARD_SECOND_MOMENT.__dict__, "formula": lambda p: 4 * SOFTMAX_BACKWARD_SECOND_MOMENT.formula(p)})
    patch_claim(monkeypatch, claims_package, "SOFTMAX_BACKWARD_SECOND_MOMENT", doubled)
    after = softmax_module.Softmax().first_step(op, [Stat(1.0)], None, context).backward(Stat(1.0))[0].rms
    assert after == pytest.approx(2 * before, rel=1e-9)


# ----- step_function_space_coherent: the use-correlation algebra --------------------------------------------------------------

def _full(u, batch):
    """The K x K correlation matrix of the uses of ``u`` (batch sequences of T positions) written out."""
    t = u.seq
    ones = np.ones((t, t))
    return np.kron(np.eye(batch), u.within - u.across * ones) + np.kron(np.ones((batch, batch)), u.across * ones)


def test_the_block_algebra_of_the_uses_equals_the_explicit_matrices():
    """`use_kernels.coherence` computes with T x T blocks what the K x K matrices S (inputs), Gamma (signals), M (Jacobian Gram)
    give: tr(Gamma S), tr(M S Gamma S) / (K tr(Gamma S)) and K tr((S M)^2) / tr(S M)^2 (no spread: deterministic correlations)."""
    from tensor_engine.use_kernels import Uses, coherence, equicorrelated
    rng = np.random.default_rng(3)
    batch, t = 3, 4

    def uses():
        a = rng.standard_normal((t, t))
        within = a @ a.T
        d = np.sqrt(np.diag(within))
        within = 0.8 * within / d[:, None] / d[None, :] + 0.2 * equicorrelated(t, float(rng.uniform(0.0, 0.3)))
        return Uses(within, float(rng.uniform(0.0, 0.2)))        # unit diagonal; the algebra holds for any such pair
    s, g, m = uses(), uses(), uses()
    k = batch * t
    S, G, M = _full(s, batch), _full(g, batch), _full(m, batch)
    coh = coherence(s, g, batch, mixing=m)
    effective = float((G * S).sum())
    assert coh.effective_uses == pytest.approx(effective, rel=1e-10)
    assert coh.sign_action == pytest.approx(float(np.trace(M @ S @ G @ S)) / (k * effective), rel=1e-10)
    sm = S @ M
    assert coh.shared == pytest.approx(max(k * float(np.trace(sm @ sm)) / float(np.trace(sm)) ** 2, 1.0), rel=1e-10)


def test_composed_loss_jacobian_kernel_uses_the_source_axis():
    """A transported signal kernel G is composed with the source-input kernel S and iid Jacobian kernel M directly."""
    from tensor_engine.use_kernels import Uses, coherence, equicorrelated
    batch, t = 2, 3
    s = Uses(equicorrelated(t, 0.2), 0.1)
    g = Uses(equicorrelated(t, 0.45), 0.15)
    m = Uses(equicorrelated(t, 0.1), 0.05)
    S, G, M = _full(s, batch), _full(g, batch), _full(m, batch)
    result = coherence(s, g, batch, mixing=m, gamma=g)
    k = batch * t
    expected = k * np.trace(S @ G @ S @ M) / np.trace(S @ G) ** 2
    assert result.shared == pytest.approx(max(float(expected), 1.0), rel=1e-10)


def test_uncorrelated_uses_have_no_coherence():
    from tensor_engine.use_kernels import Uses, coherence, equicorrelated
    u = Uses(equicorrelated(4, 0.0), 0.0)
    coh = coherence(u, u, 2)
    assert coh.effective_uses == pytest.approx(8.0)
    assert coh.shared == pytest.approx(1.0)
    assert coh.sign_action == pytest.approx(1.0 / 8.0)


def test_the_sign_action_holds_the_uses_own_spread_and_not_the_widths():
    """`Coherence.sign_action` adds a spread the uses carry, Sum_{a != b} Var(S_ab) (1 + M_ab Gamma_ab) over
    K tr(Gamma S), and nothing of `finite_width`'s, which the coherent energy reads."""
    from tensor_engine.use_kernels import Uses, coherence, equicorrelated
    s, g = Uses(equicorrelated(3, 0.4), 0.2), Uses(equicorrelated(3, 0.3), 0.1)
    random = Uses(s.within, s.across, 0.05 * (1 - np.eye(3)), 0.02)
    flat, own, wide = coherence(s, g, 2), coherence(random, g, 2), coherence(random, g, 2, inputs=16)
    pairs = 2 * 6 * 0.05 * (1 + 0.3 ** 2) + 2 * 9 * 0.02 * (1 + 0.1 ** 2)       # within two sequences, across both orders
    assert own.sign_action == pytest.approx(flat.sign_action + pairs / (6 * flat.effective_uses))
    assert wide.sign_action == own.sign_action and wide.shared > own.shared


def test_the_coherent_energy_factor_reads_its_claim(monkeypatch):
    from tensor_engine.claims.step_constants import STEP_FUNCTION_SPACE_COHERENT
    from tensor_engine.use_kernels import Coherence
    coh = Coherence(effective_uses=4.0, sign_action=0.1, shared=3.0)
    assert sc.shared_factor(coh, 0.5) == pytest.approx(1 + 0.25 * (3.0 - 1.0))
    assert sc.shared_factor(coh, 0.0) == 1.0 and sc.shared_factor(None, 1.0) == 1.0
    changed = ConstClaim(**{**STEP_FUNCTION_SPACE_COHERENT.__dict__, "formula": lambda shared, share: 2 * shared})
    patch_claim(monkeypatch, sc, "STEP_FUNCTION_SPACE_COHERENT", changed)
    assert sc.shared_factor(coh, 0.5) == pytest.approx(6.0)


def test_the_data_law_is_an_explicit_structural_input():
    from tensor_engine.assumptions import DataLaw
    law = DataLaw.from_counts([4, 3, 2, 1])
    assert law.tokens == pytest.approx((0.4, 0.3, 0.2, 0.1)) and law.targets == law.tokens
    statement, independence = law.statements()
    assert "collision probability 0.3" in statement.statement and not statement.irreducible     # targets filled in
    assert DataLaw.from_counts([4, 3, 2, 1], [4, 3, 2, 1]).statements()[0].irreducible
    assert independence.name == "independent tokens and targets" and not independence.irreducible
    assert "uniform" in DataLaw().statements()[0].statement and not DataLaw().statements()[0].irreducible
    assert DataLaw.from_counts([1, 1], [3, 1]).targets == pytest.approx((0.75, 0.25))


def test_the_readout_coherence_moments_by_monte_carlo():
    """`readout_coherence`: E tr(W^T A W) = n tr A and E tr((W^T A W)^2) = n (n + 1) tr(A^2) + n tr(A)^2 for a Gaussian W
    (p x n) and a fixed symmetric A; the engine's recursion is the ratio of these expectations."""
    from tensor_engine.claims.step_constants import READOUT_COHERENCE
    rng = np.random.default_rng(0)
    p, n, draws = 7, 5, 40000
    a = rng.standard_normal((p, p))
    a = a + a.T
    w = rng.standard_normal((draws, p, n))
    b = np.einsum("dia,ij,djb->dab", w, a, w)
    tr_b = np.trace(b, axis1=1, axis2=2)
    tr_b2 = np.einsum("dab,dba->d", b, b)
    assert tr_b.mean() == pytest.approx(n * np.trace(a), abs=bands.mean(tr_b, tests=2))
    expected = n * (n + 1) * float(np.sum(a * a)) + n * float(np.trace(a)) ** 2
    assert tr_b2.mean() == pytest.approx(expected, rel=bands.mean(tr_b2, tests=2) / expected)
    # the recursion: from the logits (w = 0) one map of fan-in d gives 1 + (V + 1) / d
    v, d = 256, 64
    w1 = READOUT_COHERENCE.formula(0.0, d)
    assert 1 + (v + 1) * w1 == pytest.approx(1 + (v + 1) / d)
    # and it is the ratio of the expectations for A = J^T J with J the identity on V logits (A = I_V, p = V)
    ratio = v * (d * (d + 1) * v + d * v ** 2) / (d * v) ** 2
    assert ratio == pytest.approx(1 + (v + 1) * w1)


def test_the_logit_moment_of_a_readout_reads_its_claim(monkeypatch):
    """A parameter just below a readout of fan-in d has the moment 1 + (V + 1) / d (the readout's Wishart anisotropy), read from
    claim `readout_coherence`; patching the claim changes it."""
    from tensor_engine.claims.step_constants import READOUT_COHERENCE
    from tensor_engine.model_zoo.models import mlp
    g = mlp(depth=2)
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    model = GraphModel(g, d, rules, Shape(MLP_BASE, _ratios_of({"width": 1.0}), {}))
    out = sc.step_constants(model, ADAM, batch=4, betas=DEFAULT_BETAS)
    hidden = MLP_BASE["hidden"]
    moments = {key[0]: p.logit_moment for key, p in out.params.items()}
    assert moments["W_out"] == 1.0                              # the readout itself: identity Jacobian
    assert moments["b_h1"] == pytest.approx(1 + (MLP_BASE["out"] + 1) / hidden)
    changed = ConstClaim(**{**READOUT_COHERENCE.__dict__, "formula": lambda w, n: 2.0 / n})
    patch_claim(monkeypatch, sc, "READOUT_COHERENCE", changed)
    out = sc.step_constants(model, ADAM, batch=4, betas=DEFAULT_BETAS)
    assert {key[0]: p.logit_moment for key, p in out.params.items()}["b_h1"] == pytest.approx(
        1 + (MLP_BASE["out"] + 1) * 2.0 / hidden)


def test_coherence_ratios_are_stated_only_when_a_factor_reads_them():
    """A readout-only model has trivial coherence factors and does not state the ratio closure; an MLP's hidden
    parameters (Wishart anisotropy, shared Jacobian) do, under Adam and under Muon."""
    from tensor_engine import MUON
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.assumptions import FIRST_STEP_COHERENCE_RATIOS

    def constants(graph, optimizer):
        d = derive_for(graph, optimizer)
        model = GraphModel(graph, d, parameterize(d, optimizer), Shape(MLP_BASE, _ratios_of({"width": 1.0}), {}))
        return sc.step_constants(model, optimizer, batch=16, betas=DEFAULT_BETAS)

    def stated(graph, optimizer):
        return {s.name for s in constants(graph, optimizer).stated}
    for optimizer in (ADAM, MUON):
        assert FIRST_STEP_COHERENCE_RATIOS.name in stated(mlp(depth=2), optimizer)
    assert FIRST_STEP_COHERENCE_RATIOS.name not in stated(mlp(depth=0, biases=False), ADAM)
    readout = next(p for key, p in constants(mlp(depth=1, biases=False), MUON).params.items() if key[0] == "W_out")
    assert readout.spectral and not readout.mixed and readout.ratio_closure


def test_the_reported_betas_are_the_users_not_a_groups_rendered_ones():
    """Off the base the groups' betas are rendered from the user's by their clock rules: the first steps read each
    group's, the report and the probe's theory the user's."""
    from tensor_engine import MultiplierFree
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.torch_model import param_groups
    from tests.derivation_grid import TRAINING_SCALES
    g = mlp(depth=2)
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM, MultiplierFree(), TRAINING_SCALES[1]),
                       Shape(MLP_BASE, _ratios_of({"tokens": 4.0, "batch": 2.0}), {}))
    betas = (0.9, 0.99)
    rendered = {tuple(group["betas"]) for group in param_groups(model, 1.0, 1e-8, optimizer=ADAM, base_betas=betas)}
    assert betas not in rendered
    assert sc.step_constants(model, ADAM, batch=4, betas=betas).betas == betas
