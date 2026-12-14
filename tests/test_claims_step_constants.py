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
from tensor_engine.primitives.softmax import build_score_rows, mean_sum_p2

import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import mpmath as mp
import torch
from sympy import Float, Rational

from tensor_engine import step_constants as sc
from tensor_engine.constants import ActivationLaw
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.claims import (SOFTMAX_BACKWARD_SECOND_MOMENT, STEP_FIRST_ORDER_GAIN, STEP_FUNCTION_SPACE_SIGN,
                                  STEP_GAIN_GAUSSIAN, STEP_GAUSSIAN_ATOMS, STEP_NORM_MEAN)
from tensor_engine.claims.core import claims_computed
from tensor_engine.claims.step_constants import CLAIMS, QUINTIC_DIVIDED_DIFFERENCE, SIGN_MEAN, ConstClaim, Exact
from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, orthogonalise
from tensor_engine.calculus import Elementwise
from tests import bands
from tests.patching import patch_claim, with_constants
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
        assert "{k_" + name + "}" in QUINTIC_DIVIDED_DIFFERENCE.lean_identity
        assert QUINTIC_DIVIDED_DIFFERENCE.value(name) == Fraction(decimal)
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
    twice = replace(STEP_GAIN_GAUSSIAN, exact=(("sign_mean", Exact("2 * x", 2 * SIGN_MEAN.value)),))
    patch_claim(monkeypatch, sc, "STEP_GAIN_GAUSSIAN", twice)
    assert Elementwise().first_step(law, BETAS).gain == pytest.approx(2 * base, rel=1e-12)
    changed = replace(STEP_FIRST_ORDER_GAIN, constants=(
        ("ns_a", Fraction(3)), ("ns_b", STEP_FIRST_ORDER_GAIN.value("ns_b")), ("ns_c", STEP_FIRST_ORDER_GAIN.value("ns_c")),
        ("ns_lo", Fraction(0)), ("ns_hi", Fraction(0))))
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
    # Given j positive inputs a ReLU norm is chi_j; matching only the first two energy moments misses it.
    for k in (2, 8, 128):
        ref = sum(math.comb(k, j) * sc.chi_mean(j) for j in range(1, k + 1)) / 2 ** k
        relu = sc.Stat(1 / math.sqrt(2), kurt=6.0, activation=ActivationLaw("relu", 1.0))
        columns = sc.dense_columns(1, k, relu)
        assert columns[0].root == pytest.approx(ref, rel=1e-13)
        law = sc.GradientLaw(1, columns, 1.0, sc.Stat(1.0), k, x=relu)
        assert sc.expected_l1(law) == pytest.approx(SIGN_MEAN.value * ref, rel=1e-13)
        assert sc.dense_columns(1, k, replace(relu, activation=None))[0].root != pytest.approx(ref)
    assert sc.gamma_root(8, 1.0, 3.0) == pytest.approx(sc.chi_mean(8), rel=1e-12)
    assert sc.gamma_root_var(7, 0.0) == pytest.approx(math.sqrt(7), rel=1e-12)


def test_log_normal_norm_and_fractional_continuation():
    """Two exp entries: rotate to independent sum and difference, integrating the common factor exactly."""
    from tensor_engine.constants import activation_norm

    with mp.workdps(40):
        for r in (1, 9, 9.4):
            def integrand(z):
                return mp.sqrt(2 * mp.cosh(mp.sqrt(2) * r * z)) * mp.npdf(z)
            ref = 2 * mp.exp(mp.mpf(r ** 2) / 4) * mp.quad(integrand, [0, r / mp.sqrt(2), mp.inf])
            assert activation_norm("exp", r, 2) == pytest.approx(float(ref), rel=1e-13)
    assert activation_norm("relu", 1e18, 2) == pytest.approx(
        1e18 * (2 * sc.chi_mean(1) + sc.chi_mean(2)) / 4, rel=1e-13)
    for k in (0.5, 2.75, 12.5):
        assert activation_norm("identity", 1, k) == pytest.approx(sc.chi_mean(k), rel=1e-13)


@pytest.mark.parametrize("r", [2.5, 3.0, 5.0])
def test_exp_after_a_scale_or_activation_keeps_the_fourth_moment_peak(r):
    """The lognormal moment tilts the density by p r. ReLU replaces the negative half with a constant."""
    from tensor_engine.primitives.act import _mapped_moments

    for source in (sc.Stat(r, row=sc.SCALED_ROWS),
                   sc.Stat(r / math.sqrt(2), activation=ActivationLaw("relu", r))):
        mean, moments = _mapped_moments("exp", source)
        with mp.workdps(40):
            def reference(p):
                tilted = mp.exp(mp.mpf(p * r) ** 2 / 2)
                return tilted if not source.activation else mp.mpf("0.5") + tilted * mp.ncdf(p * r)
            first, second, fourth = map(reference, (1, 2, 4))
            expected = (first / mp.sqrt(second), first, mp.sqrt(second), fourth / second ** 2)
        assert (mean, moments["abs_mean"], moments["rms"], moments["kurt"]) == pytest.approx(
            tuple(map(float, expected)), rel=1e-12)


def test_composed_moments_refine_and_recognize_dead_ranges():
    from tensor_engine.constants import mapped_moments

    with mp.workdps(32):
        # All three outer maps obey f(x) - f(-x) = x on [-0.3, 0.3] and have the sign of x.
        ref = mp.quad(lambda z: 0.3 * mp.tanh(4 * z) * mp.npdf(z), [0, mp.inf])
        for fn in ("gelu", "silu", "hardswish"):
            assert mapped_moments(fn, 0., 0.3, "tanh", 4.)[1] == pytest.approx(float(ref), rel=1e-12)
        ref = mp.quad(lambda z: mp.tanh(-12 * z) * mp.npdf(z), [0, mp.inf])
        assert mapped_moments("tanh", 0., -3., "relu", 4.)[0] == pytest.approx(float(ref), rel=1e-12)
    assert mapped_moments("relu", 0., -1., "relu", 1.) == (0.,) * 4


def test_gaussian_read_compares_zero_row_perturbation_not_atom_presence():
    def signal(n):
        return sc.Stat(1., gaussian_source=True, row_atom=sc.PointMass(0.5 ** n, zero=True))
    assert signal(64).gaussian_entry
    assert not signal(4).gaussian_entry
    assert not replace(signal(64), atom=sc.PointMass(0.5, zero=True)).gaussian_entry


def test_activation_energy_is_read_at_the_effective_count():
    from types import SimpleNamespace

    x = sc.Stat(1 / math.sqrt(2), kurt=6.0, activation=ActivationLaw("relu", 1.0))
    for count in (2, 3):
        k = math.nextafter(float(count), 0.0)
        ref = sum(math.comb(count, j) * sc.chi_mean(j) for j in range(1, count + 1)) / 2 ** count
        context = sc.StepContext(None, 1, 1, frozenset())
        coh = SimpleNamespace(effective_uses=k, batch=0)
        law = sc.GradientLaw(1, sc.dense_columns(1, count, x), 1.0, sc.Stat(1.0), count, x=x,
                             context=context, coherence=coh)
        assert law.grad_l1() == pytest.approx(SIGN_MEAN.value * ref, rel=1e-13)
        assert set(context.stated) == {sc.LAPLACE_ENERGY}
        context.stated.clear()
        moments = replace(x, activation=None)
        unknown = replace(law, x=moments, columns=sc.dense_columns(1, count, moments))
        assert unknown.grad_l1() == pytest.approx(SIGN_MEAN.value * sc.gamma_root(k, x.rms, x.kurt), rel=1e-13)
        assert set(context.stated) == {sc.MATCHED_ENERGY}


def test_energy_assumptions_follow_the_transform_and_count():
    from tensor_engine import SGD
    from tensor_engine.model_zoo.models import mlp

    def readings(optimizer, batch):
        graph = mlp(depth=1, biases=False)
        d = derive_for(graph, optimizer)
        model = GraphModel(graph, d, parameterize(d, optimizer), Shape(MLP_BASE, _ratios_of({"width": 1.0}), {}))
        steps = sc.step_constants(model, optimizer, batch=batch, betas=DEFAULT_BETAS)
        readout = next(p for key, p in steps.params.items() if key[0] == "W_out")
        assert readout.law.x.activation.fn == "relu"
        return {sc.MATCHED_ENERGY, sc.LAPLACE_ENERGY}.intersection(steps.stated)

    assert readings(ADAM, 4) == {sc.MATCHED_ENERGY}
    assert not readings(SGD, 4)
    assert not readings(ADAM, 1)


def test_shortconv_sign_gain_uses_each_taps_count():
    from types import SimpleNamespace
    from tensor_engine import Graph
    from tensor_engine.primitives import PRIMITIVES

    graph = Graph()
    a = graph.input("a", graph.dim("w", width=1), encoding="dense")
    relu = graph.act(a, "relu")
    conv = graph.shortconv(relu, graph.dim("kernel"), "taps")
    ctx = SimpleNamespace(size=lambda dim: 2, numel=lambda dims: 1, init_scale=lambda op: 1.,
                          multiplier=lambda op: 1., init_op=None, base_std={}, unit=True)
    context = sc.StepContext(ctx, 1, 2, frozenset())
    _, x = sc._rule(relu.producer, [sc.Stat(1., positions=2, row=sc.GAUSSIAN_ROWS)], 1., context, ctx, None, 0)
    law = PRIMITIVES["shortconv"].first_step(conv.producer, [x], None, context).gradient(sc.Stat(1.))
    root2 = (2 * sc.chi_mean(1) + sc.chi_mean(2)) / 4
    root1 = sc.chi_mean(1) / 2
    assert [col.root for col in law.columns] == pytest.approx([root2, root1], rel=1e-13)
    assert law.grad_l1() == pytest.approx(SIGN_MEAN.value * (root2 + root1), rel=1e-13)
    doubled = replace(law, coherence=SimpleNamespace(effective_uses=4, batch=0))
    root4 = sum(math.comb(4, j) * sc.chi_mean(j) for j in range(1, 5)) / 16
    assert doubled.grad_l1() == pytest.approx(SIGN_MEAN.value * (root4 + root2), rel=1e-13)


def test_only_gaussian_entries_acquire_an_activation_law():
    from types import SimpleNamespace
    from tensor_engine import Graph
    from tensor_engine.primitives.act import NON_GAUSSIAN_ACT

    graph = Graph()
    w = graph.dim("w", width=1)
    a = graph.input("a", w, encoding="dense")
    ctx = SimpleNamespace(numel=lambda dims: 8 ** len(dims), init_scale=lambda op: 2., multiplier=lambda op: 1.,
                          factor=lambda op: 3. if op.kind == "scale" else 1., training=True, notes={},
                          base_std={})
    context = sc.StepContext(ctx, 2, 1, frozenset())

    def apply(t, x):
        return sc._rule(t.producer, [x], 1., context, ctx, None, 0)[1]

    gaussian = sc.Stat(1., row=sc.GAUSSIAN_ROWS)
    relu = graph.act(a, "relu")
    out = apply(relu, gaussian)
    assert out.activation == ActivationLaw("relu", 1.)
    same = apply(graph.act(relu, "identity"), out)
    shifted = apply(graph.offset(relu, "no_shift", value=0.), same)
    assert same.activation == shifted.activation == out.activation
    assert same.atom == shifted.atom == out.atom
    assert shifted.norm(2) == pytest.approx((2 * sc.chi_mean(1) + sc.chi_mean(2)) / 4, rel=1e-13)
    assert NON_GAUSSIAN_ACT not in context.stated
    assert apply(relu, sc.Stat(1.)).activation is None     # moments alone are not a Gaussian source
    dropped = apply(graph.dropout(a, 0.5), gaussian)
    after = apply(relu, dropped)
    assert after.activation is None and NON_GAUSSIAN_ACT in context.stated
    # 2|Z| with probability 1/4, else zero.
    assert (after.rms, after.abs, after.kurt) == pytest.approx((1., SIGN_MEAN.value / 2, 12.))
    assert sc.dense_columns(1, 2, after)[0].root == pytest.approx(sc.gamma_root(2, 1., 12.))
    stacked = apply(graph.act(relu, "tanh"), out)
    assert stacked.activation is None
    with mp.workdps(32):
        m1, m2, m4 = (mp.quad(lambda z: mp.tanh(z) ** p * mp.npdf(z), [0, mp.inf]) for p in (1, 2, 4))
        assert (stacked.abs, stacked.rms, stacked.kurt) == pytest.approx(
            (float(m1), float(mp.sqrt(m2)), float(m4 / m2 ** 2)), rel=1e-12)
    for p in (0., 0.001):
        mask = graph.dropout(relu, p, name=f"mask{p}")
        gain = graph.gain(mask, f"gain{p}", (w,))
        scale = graph.scale(gain, name=f"scale{p}", base_factor=3.)
        norm = graph.norm(scale, f"norm{p}", eps=40.)
        masked = apply(mask, out)
        scaled = apply(scale, apply(gain, masked))
        normalised = apply(norm, scaled)
        assert masked.activation == (None if p else out.activation)
        assert scaled.activation == (None if p else ActivationLaw("relu", 1., 6.))
        assert normalised.activation == (None if p else ActivationLaw("relu", 1., 6 * (2 / math.sqrt(58))))
        assert scaled.abs == pytest.approx(6 * out.abs)
        assert normalised.abs == pytest.approx(12 * out.abs / math.sqrt(40 + 18 / (1 - p)))
        assert normalised.kurt == pytest.approx(6 / (1 - p))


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
    # averaged over Gaussian scores (the engine's exact, `softmax_moments`): against independent draws
    rng = np.random.default_rng(7)
    s = rng.standard_normal((200_000, 8))
    p = np.exp(s) / np.exp(s).sum(1, keepdims=True)
    for engine, rows in ((build_score_rows(np.ones((8, 8), dtype=bool), 1.0, formula).energy,
                          (p ** 2 * (1 - 2 * p + (p ** 2).sum(1, keepdims=True))).sum(1)),
                         (mean_sum_p2(8, 1.0), (p ** 2).sum(1))):
        assert engine == pytest.approx(float(rows.mean()), abs=bands.mean(rows, tests=2))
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
    doubled = replace(SOFTMAX_BACKWARD_SECOND_MOMENT, formula=lambda p: 4 * SOFTMAX_BACKWARD_SECOND_MOMENT.formula(p))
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


def test_the_coherent_energy_factor_reads_its_claim(monkeypatch):
    from tensor_engine.claims.step_constants import STEP_FUNCTION_SPACE_COHERENT
    from tensor_engine.use_kernels import Coherence
    coh = Coherence(effective_uses=4.0, sign_action=0.1, shared=3.0)
    assert sc.shared_factor(coh, 0.5) == pytest.approx(1 + 0.25 * (3.0 - 1.0))
    assert sc.shared_factor(coh, 0.0) == 1.0 and sc.shared_factor(None, 1.0) == 1.0
    changed = replace(STEP_FUNCTION_SPACE_COHERENT, formula=lambda shared, share: 2 * shared)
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
    changed = replace(READOUT_COHERENCE, formula=lambda w, n: 2.0 / n)
    patch_claim(monkeypatch, sc, "READOUT_COHERENCE", changed)
    out = sc.step_constants(model, ADAM, batch=4, betas=DEFAULT_BETAS)
    assert {key[0]: p.logit_moment for key, p in out.params.items()}["b_h1"] == pytest.approx(
        1 + (MLP_BASE["out"] + 1) * 2.0 / hidden)


@pytest.mark.parametrize("shape", [(6, 4), (4, 6), (5, 5)])
def test_the_partial_divergence_of_the_executed_quintic(shape):
    """`spectral_divergence` (Daleckii-Krein) equals autograd's D_jl = Sum_i dF_ij / dG_il of the executed Newton-Schulz map."""
    import torch
    from tensor_engine.newton_schulz import orthogonalise
    rng = np.random.default_rng(1)
    g = rng.standard_normal(shape)
    v, c = sc.spectral_divergence(g, lambda t: np.array([sc.ns_iterate(5, float(x)) for x in t]),
                                  lambda t: np.array([sc.ns_derivative(5, float(x)) for x in t]), normalised=True)
    jac = torch.autograd.functional.jacobian(lambda x: orthogonalise(x, eps=0.0), torch.tensor(g)).numpy()
    m, n = shape
    numeric = np.einsum("ijil->jl", jac)
    assert np.abs(v @ np.diag(c) @ v.T - numeric).max() < 1e-10
    # a power map (Shampoo's s -> s^q), not normalised: against finite differences of U S^q V^T
    q = -0.5

    def power(x):
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        return u @ np.diag(s ** q) @ vt
    v, c = sc.spectral_divergence(g, lambda t: t ** q, lambda t: q * t ** (q - 1), normalised=False)
    eps, numeric = 1e-6, np.zeros((n, n))
    for i in range(m):
        for l in range(n):
            e = np.zeros(shape)
            e[i, l] = eps
            numeric[:, l] += (power(g + e) - power(g - e))[i] / (2 * eps)
    assert np.abs(v @ np.diag(c) @ v.T - numeric).max() < 1e-5


@pytest.mark.parametrize("steps", [0, 1, 3, 5])
@pytest.mark.parametrize("a,b,c,s,t", [
    (3.4445, -4.7750, 2.0315, 0.2, 0.7),
    (1.25, 0.3, -0.08, 0.4, 1.1),
    (3.4445, -4.7750, 2.0315, 0.5, 0.5),
    (-0.7, 0.2, 0.04, 1.3, 1.3),
    (3.4445, -4.7750, 2.0315, 0.0, 0.0),
])
def test_quintic_divided_difference_matches_the_lean_identity_branches(monkeypatch, a, b, c, s, t, steps):
    """The executable recurrence is each branch of the generated Lean identity for the composed quintic."""
    fa, fb, fc, fs, ft = map(Fraction, (a, b, c, s, t))     # the floats' exact values: the closed forms stay exact

    def power(x):
        for _ in range(steps):
            x = fa * x + fb * x ** 3 + fc * x ** 5
        return x

    def derivative(x):
        d = Fraction(1)
        for _ in range(steps):
            d *= fa + 3 * fb * x ** 2 + 5 * fc * x ** 4
            x = fa * x + fb * x ** 3 + fc * x ** 5
        return d

    if fs == ft == 0:
        expected = fa ** steps
    elif fs == ft:
        expected = (power(fs) + fs * derivative(fs)) / (2 * fs)
    else:
        expected = (ft * power(ft) - fs * power(fs)) / (ft ** 2 - fs ** 2)
    claim = with_constants(QUINTIC_DIVIDED_DIFFERENCE, ns_a=a, ns_b=b, ns_c=c)
    monkeypatch.setattr(sc, "QUINTIC_DIVIDED_DIFFERENCE", claim)
    got = sc.ns_divided_difference(steps, s, t)
    assert got == pytest.approx(float(expected), rel=1e-14, abs=1e-14)


def _evaluate_quintic(steps, s, t):
    return QUINTIC_DIVIDED_DIFFERENCE.evaluate(steps=steps, s=s, t=t)


@pytest.fixture(params=[sc.ns_divided_difference, _evaluate_quintic])
def quintic_read(request):
    return request.param


@pytest.mark.parametrize("steps,s,t,reason", [
    (2, 1, -1, "opposite inputs"),
    (2, 2, -2, "opposite inputs"),
    (2, Fraction(1, 10 ** 400), -Fraction(1, 10 ** 400), "opposite inputs"),
    (1, Rational(1, 2), -0.5, "opposite inputs"),
    (-1, 1, 2, "nonnegative integer step count"),
    (1.0, 0.0, 0.0, "nonnegative integer step count"),
    (True, 0.0, 0.0, "nonnegative integer step count"),
    (np.timedelta64(1, "ns"), 0.0, 0.0, "nonnegative integer step count"),
    (0, float("nan"), 0.0, "finite real inputs"),
    (0, 0.0, float("inf"), "finite real inputs"),
    (0, -float("inf"), 0.0, "finite real inputs"),
    (0, 0.0, 1j, "finite real inputs"),
    (0, Float("0.5"), 0.0, "exact ratios for s and t"),
    (0, np.timedelta64(1, "ns"), 0.0, "finite real inputs"),
    (600, 0.0, 0.0, "finite result"),
    (1, 1e100, 0.0, "finite result"),
])
def test_quintic_refuses_invalid_reads_without_recording_them(quintic_read, steps, s, t, reason):
    with claims_computed() as computed:
        with pytest.raises(ValueError, match=reason):
            quintic_read(steps, s, t)
    assert computed == set()


@pytest.mark.parametrize("name,value", [("ns_a", float("nan")), ("ns_b", float("inf")), ("ns_c", 1j)])
def test_quintic_refuses_invalid_coefficients_without_recording_them(name, value):
    constants = dict(QUINTIC_DIVIDED_DIFFERENCE.constants)
    constants[name] = value
    claim = replace(QUINTIC_DIVIDED_DIFFERENCE, constants=tuple(constants.items()))
    with claims_computed() as computed:
        with pytest.raises(ValueError, match="finite real inputs"):
            claim.evaluate(steps=0, s=0.0, t=0.0)
    assert computed == set()


def test_quintic_records_its_successful_zero_spectrum_read(quintic_read):
    with claims_computed() as computed:
        assert quintic_read(np.int64(1), 0.0, 0.0) == NEWTON_SCHULZ[0]
    assert computed == {"quintic_divided_difference"}


def test_ns_divided_difference_uses_nonwrapping_integer_powers():
    s = 2 ** 16
    assert sc.ns_divided_difference(1, np.int64(s), 0) == sc.ns_divided_difference(1, s, 0)


def test_ns_divided_difference_skips_overflowing_unused_iterate():
    a, b, c = NEWTON_SCHULZ
    s = 1e65
    expected = a + b * s ** 2 + c * s ** 4
    assert sc.ns_divided_difference(1, s, 0.0) == pytest.approx(expected)


def test_divergence_has_the_repeated_singular_value_limit():
    """A generic cubic spectral map uses the continuous weight at a nondegenerate repeated spectrum."""
    g = np.diag([2.0, 2.0, 1.0])
    power, derivative = (lambda x: x ** 3), (lambda x: 3 * x ** 2)
    v, c = sc.spectral_divergence(g, power, derivative, normalised=False)
    jac = torch.autograd.functional.jacobian(
        lambda x: x @ (x.T @ x), torch.tensor(g)).numpy()
    assert np.allclose(v @ np.diag(c) @ v.T, np.einsum("ijil->jl", jac), rtol=1e-14, atol=1e-14)


def test_divergence_rejects_a_nonzero_map_at_a_zero_singular_value():
    """A rank-deficient spectral map is differentiable only when its scalar map vanishes at zero."""
    with pytest.raises(ValueError, match=r"spectral_divergence requires f\(0\) = 0"):
        sc.spectral_divergence(np.diag([1.0, 0.0]), lambda x: np.ones_like(x),
                               lambda x: np.zeros_like(x), normalised=False)


def test_executed_quintic_repeated_spectrum_reads_the_claim(monkeypatch):
    """The actual normalized five-step map composes the proved repeated-positive scalar operation."""
    g = np.diag([2.0, 2.0, 2.0])
    f = lambda t: np.array([sc.ns_iterate(5, float(x)) for x in t])
    df = lambda t: np.array([sc.ns_derivative(5, float(x)) for x in t])

    def error():
        v, c = sc.spectral_divergence(g, f, df, normalised=True,
                                      divided_difference=lambda s, t: sc.ns_divided_difference(5, s, t))
        jac = torch.autograd.functional.jacobian(
            lambda x: orthogonalise(x, eps=0.0), torch.tensor(g)).numpy()
        return np.abs(v @ np.diag(c) @ v.T - np.einsum("ijil->jl", jac)).max()

    assert error() < 1e-10
    original = QUINTIC_DIVIDED_DIFFERENCE.evaluator

    def shifted(constants, **inputs):
        return original(constants, **inputs) + (0.25 if inputs["s"] == inputs["t"] else 0.0)

    changed = replace(QUINTIC_DIVIDED_DIFFERENCE, evaluator=shifted)
    patch_claim(monkeypatch, sc, "QUINTIC_DIVIDED_DIFFERENCE", changed)
    assert error() > 1e-3


def test_muon_spectrum_response_reads_the_quintic_in_stein_divergence():
    from tensor_engine.use_kernels import Uses, coherence

    uses = Uses(np.eye(2), 0.0)
    x = sc.Stat(1.0)
    law = sc.GradientLaw(2, sc.dense_columns(2, 2, x), 1.0, x, 2, x=x, coherence=coherence(uses, uses, batch=1))
    with claims_computed() as computed:
        sc.muon_spectrum_response(law)
    assert QUINTIC_DIVIDED_DIFFERENCE.name in computed


def test_coherence_ratios_are_stated_only_when_a_factor_reads_them():
    """A readout-only model has trivial coherence factors and does not state the ratio closure; an MLP's hidden
    parameters (Wishart anisotropy, shared Jacobian) do, under Adam and under Muon."""
    from tensor_engine import MUON
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.assumptions import FIRST_STEP_COHERENCE_RATIOS

    def constants(graph, optimizer):
        d = derive_for(graph, optimizer)
        model = GraphModel(graph, d, parameterize(d, optimizer), Shape(MLP_BASE, _ratios_of({"width": 1.0}), {}))
        return sc.step_constants(model, optimizer, batch=4, betas=DEFAULT_BETAS)

    def stated(graph, optimizer):
        return {s.name for s in constants(graph, optimizer).stated}
    for optimizer in (ADAM, MUON):
        assert FIRST_STEP_COHERENCE_RATIOS.name in stated(mlp(depth=2), optimizer)
    assert FIRST_STEP_COHERENCE_RATIOS.name not in stated(mlp(depth=0, biases=False), ADAM)
    readout = next(p for key, p in constants(mlp(depth=1, biases=False), MUON).params.items() if key[0] == "W_out")
    assert readout.spectral and not readout.mixed and readout.ratio_closure   # the divided-difference branch alone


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


def test_the_rank_cap_range_reads_the_claims_constants(monkeypatch):
    """`muon_rank_cap_range` takes delta, lo, hi and the lower bound's steps from claim `muon_rank_cap`: patched
    constants give the bracket's closed form with the patched values (a delta between two normalised singular values
    drops the smaller ones; more steps than executed keep only the upper bound)."""
    from tensor_engine import MUON
    from tensor_engine.claims import MUON_RANK_CAP
    from tensor_engine.model_zoo.models import mlp
    from tests.step_constants_cases import predict
    graph, base = mlp(depth=2, act="gelu", biases=True), {"in": 32, "hidden": 128, "out": 10}
    law = next(p.law for p in predict(graph, MUON, base, {"width": 1.0}, 8, 1).params.values() if p.law.matrix)
    spectrum = sc.spectral_law(law)
    frob = spectrum.frob
    s = spectrum.t * frob
    rank = int(np.sum(s > 1e-12 * s.max()))
    t = np.sort(s / frob)[::-1][:rank]                      # the nonzero normalised singular values
    assert rank > 1 and t[-1] >= 1 / 500 and sc.muon_rank_cap_range(law) == pytest.approx(
        (17 / 25 * math.sqrt(rank), 121 / 100 * math.sqrt(rank)), rel=1e-12)
    keep = rank // 2
    delta = Fraction((t[keep - 1] + t[keep]) / 2)
    patch_claim(monkeypatch, sc, "MUON_RANK_CAP", with_constants(MUON_RANK_CAP, delta=delta, lo=Fraction(1, 2),
                                                                     hi=Fraction(2)))
    assert sc.muon_rank_cap_range(law) == pytest.approx((math.sqrt(keep) / 2, 2 * math.sqrt(rank)), rel=1e-12)
    patch_claim(monkeypatch, sc, "MUON_RANK_CAP", with_constants(sc.MUON_RANK_CAP, steps=6))
    assert sc.muon_rank_cap_range(law) == pytest.approx((0.0, 2 * math.sqrt(rank)), rel=1e-12)


def test_fixed_trace_spectral_integral_without_a_draw(monkeypatch):
    """For 2 x 2, singular fractions cos a, sin a have density 2 cos(2a), 0 < a < pi/4
    (real SVD Jacobian |s1²-s2²| on the unit circle). Independent integration of the executed polynomial."""
    from scipy.integrate import quad
    from tensor_engine.newton_schulz import newton_schulz_polynomial

    monkeypatch.setattr(np.random, "default_rng", lambda *args: pytest.fail("unexpected Gaussian draw"))
    context = sc.StepContext(None, 1, 1, tracked=frozenset())
    law = sc.GradientLaw(2, (sc.Column(2, 1.0, 1.0),), 0.5, sc.Stat(1.0), 2, context=context)

    def integral(f):
        return quad(lambda a: 2 * math.cos(2 * a) * (f(math.cos(a)) + f(math.sin(a))), 0, math.pi / 4,
                    epsabs=1e-12, epsrel=1e-12)[0]

    response = sc.muon_spectrum_response(law)
    assert response.gain == pytest.approx(integral(lambda t: t * newton_schulz_polynomial(t)), rel=1e-12)
    assert response.fro ** 2 == pytest.approx(integral(lambda t: newton_schulz_polynomial(t) ** 2), rel=1e-12)
    spectrum = sc.spectral_law(law)
    _, dg = spectrum.polynomial(lambda t: t * newton_schulz_polynomial(t), 1563)
    _, de = spectrum.polynomial(lambda t: newton_schulz_polynomial(t) ** 2, 3125)
    assert 0 < de < sc.ENCLOSURE_TOLERANCE * response.fro ** 2
    assert 0 < dg < sc.ENCLOSURE_TOLERANCE * response.gain
    polar = sc.spectral_response(law, 0)
    assert polar.gain == pytest.approx((4 * math.sqrt(2) - 2) / 3)
    assert polar.fro == pytest.approx(math.sqrt(2))
    lower, upper = sc.muon_rank_cap_range(law)
    assert 0 < lower <= response.fro <= upper
    assert sc.GAUSSIAN_STEP in context.stated and sc.DRAWN_STEP not in context.stated


def test_fixed_trace_moments_and_active_block_lengths():
    """The many-use Gaussian model and a padded lookup with the same live rectangle. Stored widths
    include dead coordinates for block RMS, not for the Gram moments or the chi ratios."""
    from scipy.integrate import quad
    from scipy.stats import beta
    from tests.step_constants_cases import _law

    m, n = 8, 4
    padded = sc.GradientLaw(10, (sc.Column(4, 1, 1), sc.Column(12, 0, 0, 0)), 1.0,
                            sc.Stat(1.0, profile=np.array([1.25] * m + [0.0, 0.0])), 4)
    for law in (_law(128, m, n), padded):
        spectrum = sc.spectral_law(law)
        energy = law.grad_f2()
        assert spectrum.rank == n
        assert spectrum.moment(1) == pytest.approx(energy)
        fourth, error = spectrum.polynomial(lambda t: t ** 4, 2)
        assert error == 0
        assert fourth == pytest.approx((m + n + 1) / (m * n + 2))
        assert sc.spectral_response(law, -1).fro ** 2 == pytest.approx(n * (m * n - 2) / (m - n - 1) / energy)
        for moment, count, live, stored in (("rows", m, n, law.cols), ("columns", n, m, law.rows)):
            step = Elementwise(moment=moment).first_step(law, DEFAULT_BETAS)
            fraction = beta(live / 2, (m * n - live) / 2)
            expected = count * quad(lambda u: math.sqrt(stored * energy * u) * fraction.pdf(u), 0, 1)[0]
            assert step.gain == pytest.approx(expected)
            assert step.fro == pytest.approx(math.sqrt(count * stored))


@pytest.mark.parametrize("gap,power", [(0, -0.25), (1, -0.75), (2, -0.5)])
def test_fractional_inverse_at_the_hard_edge(gap, power):
    """Rank two: y = sin(2a) has density (gap+1)y^gap by the real SVD Jacobian."""
    from scipy.integrate import quad
    from tests.step_constants_cases import _law

    law = _law(64, 2, 2 + gap)
    response = sc.spectral_response(law, power)

    def integral(q):
        def density(a):
            radius = math.sqrt(law.grad_f2())
            return (2 * (gap + 1) * math.cos(2 * a) * math.sin(2 * a) ** gap
                    * ((radius * math.sin(a)) ** q + (radius * math.cos(a)) ** q))
        return quad(density, 0, math.pi / 4)[0]

    assert response.gain == pytest.approx(integral(1 + power))
    assert response.fro ** 2 == pytest.approx(integral(2 * power))


def test_lookup_colour_and_population_are_not_iid():
    from tensor_engine.use_kernels import Uses, coherence, equicorrelated
    from tests.step_constants_cases import _law

    u = Uses(np.eye(4), 0)
    signal = Uses(equicorrelated(4, 0.5), 0)
    context = sc.StepContext(None, 1, 1, tracked=frozenset())
    lookup = sc.GradientLaw(8, (sc.Column(4, 1, 1),), 1, sc.Stat(1), 4, context=context)
    for law in (replace(lookup, coherence=coherence(u, signal, 1)),
                replace(lookup, delta=sc.Stat(1, spectrum=np.arange(1, 9))),
                replace(lookup, mean=1)):
        context.stated.clear()
        sc.spectral_response(law, 0)
        assert sc.DRAWN_STEP in context.stated and sc.GAUSSIAN_STEP not in context.stated
    coloured = sc._lookup_colour(replace(lookup, coherence=coherence(u, signal, 1)))
    np.testing.assert_array_equal(coloured, signal.within)
    context.stated.clear()
    sc.spectral_response(replace(_law(256, 8, 4), context=context), 0)
    assert sc.GAUSSIAN_STEP in context.stated and sc.DRAWN_STEP not in context.stated


def test_lookup_active_counts_and_assumption_scope():
    from tensor_engine.errors import FirstStepRefused

    context = sc.StepContext(None, 1, 1, tracked=frozenset())
    d = sc.Stat(1)
    for k in (8, 32):
        law = sc.GradientLaw(32, sc.uniform_token_columns(32, k, d), 1, d, k, context=context)
        explicit = replace(law, columns=sc.token_columns([1 / 32] * 32, k, d))
        sampled = np.random.default_rng(0).multinomial(k, [1 / 32] * 32)
        assert sc.spectral_law(explicit).rank == np.count_nonzero(sampled)
        assert sc.spectral_response(explicit, 0) == sc.spectral_response(law, 0)
    context.stated.clear()
    sc.spectral_response(replace(law, columns=(sc.Column(1, 1, 1),)), 0)
    with pytest.raises(FirstStepRefused, match="negative spectral power"):
        sc.spectral_response(replace(law, columns=(sc.Column(32, 1, 1),)), -0.5)
    assert not context.stated


def test_wide_spectral_integral_refuses_without_stating_the_approximation(monkeypatch):
    """A high cosine just outside the retained range has a tail larger than the integral."""
    from tensor_engine.errors import FirstStepRefused
    from tensor_engine.step_spectrum import ORDER

    def oscillating(steps, t):
        return t * np.cos(2 * ORDER * np.arccos(t))

    monkeypatch.setattr(sc, "ns_iterate", oscillating)
    context = sc.StepContext(None, 1, 1, tracked=frozenset())
    law = sc.GradientLaw(2, (sc.Column(2, 1, 1),), 1, sc.Stat(1), 2, context=context)
    with pytest.raises(FirstStepRefused, match="spectral gain"):
        sc.muon_spectrum_response(law)
    assert not context.stated


def test_zipf_lookup_preserves_live_count_and_energy():
    """Compare the active dimension and Gaussian energy to independent multinomial occupancies.
    The squared polar norm counts occupied columns because there are more rows than tokens."""

    vocab, k = 32, 32
    probs = 1 / np.arange(1, vocab + 1)
    probs /= probs.sum()
    counts = np.random.default_rng(42).multinomial(k, probs, size=2048)
    d = sc.Stat(1)
    law = sc.GradientLaw(64, sc.token_columns(probs, k, d), 1, d, k)
    rng = np.random.default_rng(1)
    gradients = [sc._gradient_draw(law, rng)[0] for _ in counts]
    difference = np.array([g.shape[1] for g in gradients]) - np.count_nonzero(counts, axis=1)
    energy = np.array([(g ** 2).sum() / law.rows for g in gradients])
    assert abs(difference.mean()) <= bands.mean(difference, tests=2)
    assert abs(energy.mean() - k) <= bands.mean(energy, tests=2)
    selected = np.random.default_rng(0).multinomial(k, probs)
    assert sc.spectral_response(law, 0).fro ** 2 == pytest.approx(np.count_nonzero(selected))


@pytest.mark.parametrize("case", ["shared", "graft", "actual", "clip", "tokens", "inverse", "probe", "support"])
def test_spectral_admission_counterexamples(case):
    from tensor_engine.calculus import Grafted, Identity, Kronecker
    from tensor_engine.errors import FirstStepRefused
    from tensor_engine.update_norms import Clipped, UnitRMS
    from tensor_engine.use_kernels import Uses, coherence

    context = sc.StepContext(None, 1, 1, tracked=frozenset())
    d = sc.Stat(1)
    law = sc.GradientLaw(2, (sc.Column(2, 1, 1),), 0.5, d, 2, context=context)
    if case == "shared":
        for n in (5, 9):
            c = coherence(Uses(np.eye(n), 0), Uses(np.ones((n, n)), 0), 1)
            shared = replace(law, rows=16, columns=(sc.Column(n, 1, 1),), uses=n, coherence=c)
            assert sc.spectral_response(shared, 0).fro == pytest.approx(1)
    elif case == "tokens":
        for p in ([0.35, 0.34, 0.31], [0.9, 0.1]):
            sample = replace(law, columns=sc.token_columns(p, 2, d))
            live = np.count_nonzero(np.random.default_rng(0).multinomial(2, p))
            assert sc.spectral_response(sample, 0).fro ** 2 == pytest.approx(live)
        assert sc.DRAWN_STEP in context.stated and sc.GAUSSIAN_STEP not in context.stated
        context.stated.clear()
        one = replace(law, columns=sc.token_columns([0.41, 0.4, 0.19], 1, d), uses=1)
        assert sc.spectral_response(one, 0).fro == pytest.approx(1) and not context.stated
    elif case == "inverse":
        with pytest.raises(FirstStepRefused, match="negative spectral power"):
            sc.spectral_response(replace(law, columns=sc.uniform_token_columns(4, 4, d), uses=4), -0.75)
    elif case == "support":
        # Two independent groups of identical coordinates: eigensolver noise is not extra rank.
        cov = np.kron(np.eye(2), np.ones((5, 5)))
        w = np.maximum(0, np.linalg.eigvalsh(cov)[::-1])
        w[2] = max(w[2], np.finfo(float).eps)  # exercise a positive residual even on exact-zero builds
        signal = sc.Stat(1, spectrum=w)
        wide = replace(law, rows=10, delta=signal, columns=(sc.Column(16, 1, 1),), uses=16)
        assert sc.spectral_response(wide, 0).fro ** 2 == pytest.approx(2)
        with pytest.raises(FirstStepRefused, match="negative spectral power"):
            sc.spectral_response(replace(law, rows=10, delta=signal), -0.75)
    elif case == "probe":
        with pytest.raises(FirstStepRefused, match="eigenvectors"):
            Elementwise(moment="rows").first_step(replace(law, delta=sc.Stat(1, spectrum=[2, 0])), DEFAULT_BETAS)
    else:
        direction = Kronecker("14999/20000", 0, memory_class="fixed")
        transform = {"graft": Grafted(Identity(), direction), "actual": UnitRMS(direction, 0.5, "actual"),
                     "clip": Clipped(direction, 0.5)}[case]
        response = transform.first_step(law, DEFAULT_BETAS)
        s = np.linalg.svd(np.random.default_rng(0).standard_normal((2, 2)), compute_uv=False)
        s /= np.linalg.norm(s)
        step = s ** (-0.4999)
        assert response.gain == pytest.approx(s @ step / math.sqrt(step @ step))
        assert response.fro == pytest.approx(1)
        assert sc.DRAWN_STEP in context.stated and sc.GAUSSIAN_STEP not in context.stated


def test_odd_rank_inverse_moment():
    """For 3 x 4, the fixed-trace density is proportional to the absolute Vandermonde. Integrating out
    y,z (y+z=1−x) gives marginal 5(a²−b|b|), a=(3x−1)², b=a−(1−x)². Integrate 3/sqrt(x) about x=1/2."""

    law = sc.GradientLaw(3, (sc.Column(4, 1, 1),), 1 / math.sqrt(12), sc.Stat(1), 4)
    assert sc.spectral_response(law, -0.5).fro ** 2 == pytest.approx((128 + 64 * math.sqrt(2)) / 21)


def test_many_white_uses_keep_the_joint_stein_reading():
    from tensor_engine.use_kernels import Uses, coherence
    from tests.step_constants_cases import _law

    u = Uses(np.eye(1), 0)
    law = _law(129, 16, 16)
    for response in (sc.muon_spectrum_response, lambda g: sc.spectral_response(g, 0)):
        context = sc.StepContext(None, 1, 1, tracked=frozenset())
        marginal = response(law)
        joint = response(replace(law, context=context, coherence=coherence(u, u, 129, inputs=16)))
        assert (joint.gain, joint.fro) == pytest.approx((marginal.gain, marginal.fro))
        assert joint.shared is not None and joint.template is not None
        assert sc.GAUSSIAN_STEP in context.stated and sc.DRAWN_STEP in context.stated


def test_entry_post_moment_rescales_with_the_same_occupancy():
    """For the identity inner the signs agree exactly. Given the hit counts, each live column's
    absolute Gaussian mean is sqrt(2 hits / pi), and the step norm counts those same live columns."""
    from tensor_engine.calculus import Identity
    from tensor_engine.update_norms import PostSecondMoment, UnitRMS

    d = sc.Stat(1)
    law = sc.GradientLaw(8, sc.uniform_token_columns(200, 64, d), 1, d, 64)
    transform = UnitRMS(PostSecondMoment(Identity(memory_class="fixed"), "entry"), 1, "actual")
    step = transform.first_step(law, DEFAULT_BETAS)
    hits = np.random.default_rng(0).multinomial(64, [1 / 200] * 200)
    gain = law.rows * np.sqrt(2 * hits / math.pi).sum() * math.sqrt(law.cols / np.count_nonzero(hits))
    assert step.gain == pytest.approx(gain)
    assert step.fro == pytest.approx(math.sqrt(law.numel))
