"""First-step latent conditioning, its refusals, and the laws it composes."""
import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scipy.special import gammaln

from tensor_engine import Graph
from tensor_engine import latent as latent_module
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.along import Along
from tensor_engine.errors import FirstStepRefused
from tensor_engine.latent import HALF_WIDTH, LATENT_QUADRATURE, Latent, conditional, mixed_law
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.step_constants import GAUSSIAN_ROWS, GradientLaw, PointMass, Stat, dense_columns
from tensor_engine.torch_ops import act
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.use_kernels import Coherence, Uses
from tests import bands
from tests.first_step_mhc_cases import BATCH, RADIAL, SEQ, THROUGH, _drawn, _misses, _own, _predict, directed


POSITIVE = r"a per-use factor not shown to stay away from 0"
# per-use gates whose op keeps them positive (sigmoid), on four or two streams, a shifted read of tanh copies, a bias
# of nonzero init after the read, a Sinkhorn mixing beside a write: conditioned on the latent, derived
DERIVED_GATED = ("written_whole", "written_two", "shifted_read_tanh", "bias_before_norm", "mixed_biased_written",
                 "gated_experts")
# factors that can vanish or change sign (zero-mean, tanh, relu, shifted Gaussian gates; copies of a fixed-size
# Gaussian value along growing heads), a gate bias drawn at init (shared by every use), and refusals of the rules
# after the latent (a radial share not derived, or lost along a shifted read: `Stat.oblique`; an atom)
REFUSED_GATED = {**{case: POSITIVE for case in ("written_tanh", "written_tanh_two", "written_relu",
                                                "written_relu_scaled", "written_shifted_gaussian", "tanh_read",
                                                "lin_read", "gqa_growing", "parallel_block",
                                                *(f"written_tanh_{op}" for op in THROUGH))},
                 "written_tanh_biased": "a parameter of nonzero init acting on the latent's values",
                 **{case: RADIAL for case in ("written_per_stream", "gelu_read", "nested_sum", "nested_sum_negative",
                                              "shifted_read", "shifted_read_negative")},
                 "relu_read": r"its entries have an atom"}


@pytest.mark.parametrize("case", DERIVED_GATED)
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_statistic_of_positive_per_use_factors_is_derived_from_the_latent(case, name):
    """Gates kept positive by their op weigh the streams or a read of copies: the normalisation's statistic varies per
    use, read conditioned on the gates' latent, every gain within budget of the executed step."""
    predicted = _predict(case, name)
    assert LATENT_QUADRATURE in predicted.stated
    assert all(0 <= step.quadrature_error <= HALF_WIDTH for step in predicted.params.values())
    assert _misses(case, name, predicted) == []


@pytest.mark.parametrize("case", REFUSED_GATED)
def test_a_statistic_of_per_use_factors_outside_the_latent_is_refused(case):
    """Gates that can vanish or change sign let the conditioned statistic reach 0 (its inverse moments are not
    bounded); a bias drawn at init is shared by every use, not part of the per-use latent; elsewhere a rule after the
    latent refuses its own reading."""
    for name in ("sgd", "adam"):
        with pytest.raises(UnsupportedFirstStepError, match=REFUSED_GATED[case]):
            _predict(case, name)


@pytest.mark.parametrize("shared", [False, True])
def test_mixed_law_reads_k_uses_of_independent_or_shared_draws(shared):
    """Draw groups (`latent.GROUP`) of a two-point signal scale (0.5, 1.5), 8 uses of Gaussian signals and inputs: the
    mixed law's E ||G||_F^2 is the draws' mean exactly; its sign gain matches Monte Carlo of the uses' process, the
    scale independent per use (rho = 0: every draw read alike) or shared by every use (rho = 1: one per group)."""
    k, size, group = 8, 4, latent_module.GROUP

    def law(scale):
        x = Stat(1.0)
        return GradientLaw(size, dense_columns(size, k, x), 1.0, Stat(scale), k, True, x)
    def mixed_of(draws):
        weights, _ = _drawn(1.0 if shared else 0.0, len(draws))
        return mixed_law([law(float(scale)) for row in draws for scale in np.broadcast_to(row, group)], weights)
    rng = np.random.default_rng(1)
    draws = np.tile((0.5, 1.5), (128, 1)).reshape(256, 1) if shared else rng.choice((0.5, 1.5), size=(256, group))
    laws = [law(float(scale)) for row in draws for scale in np.broadcast_to(row, group)]
    mixed = mixed_of(draws)
    sampled_scales = rng.choice((0.5, 1.5), size=(400000, 1 if shared else k))
    sampled = np.abs((sampled_scales * rng.standard_normal((400000, k))
                      * rng.standard_normal((400000, k))).sum(1))
    # the independent scale draws are a Monte Carlo too: the mixed law's gain over fresh draws (the shared one's fixed)
    mixed_gains = [mixed.grad_l1() / size ** 2]
    if not shared:
        mixed_gains += [mixed_of(np.random.default_rng(r).choice((0.5, 1.5), size=(256, group))).grad_l1() / size ** 2
                        for r in range(2, 9)]
    half = math.hypot(bands.mean(sampled), bands.mean(mixed_gains) if len(mixed_gains) > 1 else 0.0)
    assert mixed.grad_f2() == pytest.approx(np.mean([law.grad_f2() for law in laws]), rel=1e-12)
    assert abs(np.mean(mixed_gains) - sampled.mean()) < half


SCALE = 2.5         # log-energy spread of the closed-form signals: heavy-tailed, where a group's root is biased
GROUPS, SETS = 512, 16      # common draws per draw set, and independent draw sets (the t-interval's replicas)


def _readings(weights, normals):
    """E_c sqrt(E[e | c]) and E_c E[s | c]^2 of signal amplitudes s = exp(SCALE n / 2) (energies e = s^2) read under
    ``weights``: the root of one use at nu = 0 (`latent._root`: no fourth moment beyond the energy's own, no coherent
    excess) and the amplitude product (`latent._amplitude_square`)."""
    energy = np.exp(SCALE * normals)
    return (latent_module._root(weights, energy, np.zeros_like(energy), np.zeros(len(energy)), 1.0),
            float(np.mean(latent_module._amplitude_square(weights @ np.sqrt(energy), weights @ energy,
                                                          (weights ** 2).sum(1, keepdims=True)))))


@pytest.mark.parametrize("rho", [0.0, 1 / 64, 0.9, 1.0])
def test_the_root_reads_the_closed_form_of_the_conditional_expectation(rho):
    """Energies exp(SCALE n) of source normals n = sqrt(rho) c + sqrt(1 - rho) u: closed forms E_c sqrt(E[e | c]) =
    exp(SCALE^2 (2 - rho) / 8) and E_c E[s | c]^2 = exp(SCALE^2 (1 + rho) / 4). Over `SETS` independent draw sets of
    `GROUPS` common draws each, the conditional readings (`latent.conditional` weights) hold both within their 95%
    t-intervals (`bands.mean`, Bonferroni over the two); rho = 1 reads each group's own draws, exactly. Controls:
    every draw read alike (the common draw ignored) misses rho = 0.9, and each group's own draws alone (the root's
    jackknifed bias left) miss rho = 1/64, each with the closed form outside its own readings' interval."""
    exact = np.array([math.exp(SCALE ** 2 * (2 - rho) / 8), math.exp(SCALE ** 2 * (1 + rho) / 4)])
    drawn = [_drawn(rho, GROUPS, seed=seed) for seed in range(SETS)]
    found = np.array([_readings(*d) for d in drawn])
    half = np.array([bands.mean(found[:, k], tests=2) for k in range(2)])
    assert np.all(np.abs(found.mean(0) - exact) <= half)
    if rho == 1.0:
        assert all(np.array_equal(w, _own(GROUPS)) for w, _ in drawn)
    control = {0.9: lambda w: np.full_like(w, 1 / w.shape[1]), 1 / 64: lambda w: _own(GROUPS)}
    if rho in control:
        missed = np.array([_readings(control[rho](w), n)[0] for w, n in drawn])
        assert abs(missed.mean() - exact[0]) > bands.mean(missed, tests=2)


def test_conditional_weights_are_the_balance_heuristic_of_the_sources_densities():
    """Two sources (2 entries at rho = 0.3, 3 at rho = 1) and a chi^2 scale's normal: `latent.conditional`'s weights are
    p_i(j) / sum_l p_l(j), normalised per group, for the Gaussian densities of each draw's source normals given each
    common draw (rho = 1: equal to it), the scale's normal not read; equal to rounding."""
    rng, groups, group = np.random.default_rng(3), 4, latent_module.GROUP
    rhos = np.array([0.3, 0.3, 1.0, 1.0, 1.0])
    shared = {7: 0.3, 9: 1.0}
    latents = [Latent({7: 0, 9: 2}, 5, {"x": 5}, rng.standard_normal(6), c, shared=shared)
               for c in rng.standard_normal((groups, 5)) for _ in range(group)]
    normals = np.array([np.sqrt(rhos) * d.common + np.sqrt(1 - rhos) * d.normals[:5] for d in latents])
    common = np.array([latents[i * group].common for i in range(groups)])
    part = rhos < 1
    density = np.array([[np.prod(np.exp(-(n[part] - np.sqrt(rhos[part]) * c[part]) ** 2 / (2 * (1 - rhos[part]))))
                         * np.all(n[~part] == c[~part]) for n in normals] for c in common])
    balance = density / density.sum(0)
    assert conditional(latents) == pytest.approx(balance / balance.sum(1, keepdims=True), rel=1e-12, abs=1e-300)


def test_a_source_read_at_two_call_sites_records_a_varying_shared_part(monkeypatch):
    """`Latent.condition` keeps a source's shared part while every call site reads the same to within `ROUNDING`
    (0.3, then 0.3 + ROUNDING / 2) and records None once one differs (0.5). Control: a mutant comparing exactly records
    None for the first."""
    class Dim:
        def __init__(self, growing):
            self.size = SimpleNamespace(powers=growing)
    op = SimpleNamespace(kind="linear", inputs=[SimpleNamespace(dims=(Dim(True),))],
                         output=SimpleNamespace(dims=(Dim(False),)))
    sc = SimpleNamespace(ctx=SimpleNamespace(numel=lambda dims: 1))

    def recorded(*rhos):
        latent = Latent({0: 0}, 1, {}, np.zeros(1), np.zeros(1))
        for rho in rhos:
            latent.condition(0, op, [Stat(1.0, rho=rho, rho_across=rho)],
                             Stat(1.0, along=Along(0.0), row=GAUSSIAN_ROWS), sc, None)
        return latent.shared
    close = (0.3, 0.3 + latent_module.ROUNDING / 2)
    assert recorded(*close) == {0: 0.3}
    assert recorded(0.3, 0.5) == {0: None}
    monkeypatch.setattr(latent_module, "ROUNDING", 0.0)
    assert recorded(*close) == {0: None}


def test_a_source_whose_shared_part_varies_reads_each_group_s_own():
    """A source whose shared part varies with its call site (None in `Latent.shared`) has no derived density given a
    common draw: each group reads its own draws alone, as at rho = 1, whatever another source's; with both sources'
    shared part 0.3 the groups pool."""
    rng = np.random.default_rng(0)
    groups, group = 4, latent_module.GROUP
    commons, normals = rng.standard_normal((groups, 4)), rng.standard_normal((groups * group, 4))

    def latents(second):
        return [Latent({0: 0, 1: 2}, 4, {}, normals[i], commons[i // group], shared={0: 0.3, 1: second})
                for i in range(groups * group)]
    assert np.array_equal(conditional(latents(None)), _own(groups))
    assert (conditional(latents(0.3))[_own(groups) == 0] > 0.0).all()


@pytest.mark.parametrize("rho", [1 / 64, 0.9])
def test_the_root_reads_the_gamma_matched_closed_form_with_a_coherent_excess(rho):
    """K = 4 uses of energies exp(A n) (A = 1.5, so nu = exp(A^2 (1 - rho)) - 1 > 0 and `gamma_ratio` is active) with a
    coherent excess K_eff - K = 2 at every draw: given c the root is sqrt(V) Gamma(s + 1/2) / (Gamma(s) sqrt(s)),
    V = K m_c + 2 E[s | c]^2 and s = V / (m_c nu), m_c = exp(A sqrt(rho) c + A^2 (1 - rho) / 2), E[s | c]^2 =
    exp(A sqrt(rho) c + A^2 (1 - rho) / 4). Its integral over c, by 100-node Gauss-Hermite quadrature (the integrand
    is analytic in c), is held by the weighted reading within the 95% t-interval of the draw sets (`bands.mean`)."""
    a, k, excess = 1.5, 4.0, 2.0
    nodes, weights = np.polynomial.hermite_e.hermegauss(100)
    m = np.exp(a * math.sqrt(rho) * nodes + a ** 2 * (1 - rho) / 2)
    v = k * m + excess * np.exp(a * math.sqrt(rho) * nodes + a ** 2 * (1 - rho) / 4)
    shape = v / m / (math.exp(a ** 2 * (1 - rho)) - 1)
    exact = float(weights @ (np.sqrt(v) * np.exp(gammaln(shape + 0.5) - gammaln(shape)) / np.sqrt(shape))
                  / math.sqrt(2 * math.pi))

    def root(w, n):
        energy = np.exp(a * n)
        return latent_module._root(w, energy, energy ** 2, np.full(len(energy), excess), k)
    found = [root(*_drawn(rho, GROUPS, seed=seed)) for seed in range(SETS)]
    assert abs(np.mean(found) - exact) <= bands.mean(found)


def test_a_reading_of_one_draw_per_common_draw_is_each_draws_own_gamma_match():
    """Weights on one draw each (the sum of squares q = 1: no per-use spread to read, no jackknife): the root is the
    mean over draws of sqrt(V) Gamma(s + 1/2) / (Gamma(s) sqrt(s)) at that draw's energy e, fourth moment 3 e^2
    (nu = 2), V = (K + excess) e and s = V / (2 e), exactly."""
    energy = np.exp(np.random.default_rng(0).standard_normal((16, 1)))
    k, excess = 3.0, 1.5
    v = (k + excess) * energy
    shape = v / (2 * energy)
    exact = float(np.mean(np.sqrt(v) * np.exp(gammaln(shape + 0.5) - gammaln(shape)) / np.sqrt(shape)))
    read = latent_module._root(np.eye(16), energy, 3 * energy ** 2, np.full(16, excess), k)
    assert read == pytest.approx(exact, rel=1e-12)


@pytest.mark.parametrize("stage", ["pilot", "fresh"])
def test_a_quadrature_interval_that_is_not_a_number_is_refused(monkeypatch, stage):
    """A NaN interval (a replica's gain not finite) is not within the half-width: refused, after a finite one, at the
    pilot's scramblings or only at the fresh ones read after it."""
    quadrature, calls = latent_module._quadrature, []

    def last_nan(replicas):
        laws, errors = quadrature(replicas)
        calls.append(stage)
        if stage == "pilot" or len(calls) == 2:
            errors = {**errors, list(errors)[-1]: math.nan}
        return laws, errors
    monkeypatch.setattr(latent_module, "_quadrature", last_nan)
    monkeypatch.setattr(latent_module, "MAX_POINTS", latent_module.POINTS)
    with pytest.raises(FirstStepRefused, match="interval half-width nan"):
        _predict("written_whole", "adam")
    assert len(calls) == (1 if stage == "pilot" else 2)


@pytest.mark.parametrize(("k", "effective", "kurt"), [(2, 0.5, 3.0), (8, 2.0, 3.0), (8, 8.78, 5.0), (128, 405.0, 3.0)])
def test_a_degenerate_latent_reproduces_the_at_mean_rule(k, effective, kurt):
    """Every draw the same law (a latent that changes nothing): the mixed law's sign and SGD gains are the at-mean
    closed form's (`gamma_root_var` at K_eff uses, `_noise_f2`), whatever the uses' coherent excess K_eff - K."""
    x = Stat(1.0, kurt=kurt)
    law = GradientLaw(4, dense_columns(4, k, x), 1.0, Stat(1.0), k, True, x,
                      coherence=Coherence(effective, 1.0, 1.0, batch=2))
    mixed = mixed_law([law] * (8 * latent_module.GROUP), _drawn(1 / 64, 8)[0])
    assert mixed.effective_uses == pytest.approx(law.effective_uses, rel=1e-12)
    assert mixed.grad_l1() == pytest.approx(law.grad_l1(), rel=1e-11)
    assert mixed.grad_f2() == pytest.approx(law.grad_f2(), rel=1e-12)


def test_function_space_readings_average_each_draws_own_over_the_latent():
    """Two parameters whose uses' coherence (shared ratio, sign action, template) and Jacobian sharing differ across the
    latent's draws, at equal gradient energies: the function-space energy is the draws' energy-weighted average of each
    draw's own (its factors are nonlinear: 1 + s^2 (R - 1), template overlaps, s s'), which the reading at the draws'
    weighted coherence misses."""
    from tensor_engine.calculus import Elementwise
    from tensor_engine.step_constants import StepConstants, _Entry
    from tensor_engine.use_kernels import Block, Template
    k, size, t, n = 8, 4, 4, 2 * latent_module.GROUP
    rng = np.random.default_rng(0)
    x = Stat(1.0)
    scales, shares = rng.uniform(0.5, 1.5, n), rng.uniform(0.2, 1.0, (2, n))

    def entry(scale, share):
        a = rng.standard_normal((t, t))
        block = Block(a @ a.T / t + np.eye(t), np.zeros((t, t)), 2)
        coherence = Coherence(k, rng.uniform(0.05, 0.5), rng.uniform(1.0, 5.0), batch=2,
                              template=Template(block, block, block.trace()))
        law = GradientLaw(size, dense_columns(size, k, x), 1.0, Stat(scale), k, True, x, coherence=coherence)
        return _Entry(None, law, Elementwise(), DEFAULT_BETAS, 1.0, False, rng.uniform(0.5, 2.0), True, share, 1.0,
                      False)

    def mixed(draws):
        weights = latent_module._energy_shares([e.law for e in draws])
        law = mixed_law([e.law for e in draws], _drawn(0.0, 2)[0])
        return dataclasses.replace(draws[0], law=law, draws=tuple(zip(weights, draws)))
    entries = {(name, 0): mixed([entry(scale, share) for scale, share in zip(scales, row)])
               for name, row in zip("pq", shares)}
    steps = {key: e.step(key, e.law, None) for key, e in entries.items()}

    def energy(params):
        sc = StepConstants(params, loss_gradient_ms=1e-3, batch=2, seq_len=t, classes=16, loss_seed=1.0,
                           law="cross_entropy", betas=DEFAULT_BETAS, loss_rows=2 * t)
        return sc.function_space()["rms"] ** 2
    weights = [w for w, _ in steps[("p", 0)].drawn]
    per_draw = sum(w * energy({key: step.drawn[d][1] for key, step in steps.items()}) for d, w in enumerate(weights))
    assert energy(steps) == pytest.approx(per_draw, rel=1e-12)
    blended = energy({key: dataclasses.replace(step, drawn=()) for key, step in steps.items()})
    assert abs(blended / per_draw - 1.0) > 0.01


def test_a_near_constant_value_is_checked_to_its_own_rounding():
    """Values executed together whose fluctuations' use correlations differ: refused where the difference exceeds
    `latent.ROUNDING` over each one's fluctuation share 1 - m^2 (also for a near-constant value, 1 - m^2 = 1e-5), read
    alike where it is within; a value whose share leaves its correlation unresolved (1e-9) is read as constant (its raw
    correlation within 2e-9 of 1); tuples of unequal length differ."""
    op = SimpleNamespace(kind="mul", attrs={})

    def value(m2, rho):
        return Stat(1.0, rho=m2 + (1.0 - m2) * rho, along=Along(math.sqrt(m2)))
    assert latent_module._fluctuating(op, [value(0.0, 0.3), value(1.0 - 1e-5, 0.3 + 0.5e-4)]).rho == pytest.approx(0.3)
    with pytest.raises(UnsupportedFirstStepError, match="use correlations differ"):
        latent_module._fluctuating(op, [value(0.0, 0.3), value(1.0 - 1e-5, 0.4)])
    assert latent_module._fluctuating(op, [value(0.0, 0.3), value(1.0 - 1e-9, 0.9)]).rho == pytest.approx(0.3)
    assert latent_module._fluctuating(op, [value(1.0 - 1e-9, 0.3), value(1.0, 0.3)]).rho == 1.0
    assert not latent_module._close((1.0, 2.0), (1.0,), 1.0)


@pytest.mark.parametrize(("case", "kind"), [("written_read", "expand"), ("scaled_copies", "mix"),
                                            ("written_read_copy", "expand"), ("near_copies_0.1", "expand"),
                                            ("near_copies_0.01", "expand")])
def test_a_normalised_read_of_streams_refuses_the_gates_read_of_its_gradient(case, kind):
    """Streams X_j = C_j b + s e read by gates and normalised: g is orthogonal to the read, so C's gradient, read along
    b (its copies' sum), loses (2a - a^2) cos^2(y^, b) of its mean square: all of it at s = 0 (executed gain exactly 0),
    1 - O(s^2) near it (executed W_post 0.98 / 0.10 at s = 0.1 / 0.01, predicted ~4.1 at both when dx was read as
    independent: 4x / 41x), an order-1 fraction at s = 1 (within budget at 64 seeds, not bounded). No share of the
    stream sum bounds it: refused at C's copies (expand), at every s; a one-iteration Sinkhorn of copies at its mix's
    weights."""
    for name in ("adam", "sgd"):
        with pytest.raises(UnsupportedFirstStepError, match=directed(kind)):
            _predict(case, name)


def test_values_of_sources_with_different_use_correlations_are_refused():
    """An op executed on two values whose fluctuations' use correlations differ (one source reads a component every use
    shares, the other per-use draws) refuses; with both per-use (equal correlations, different means) it derives
    within budget of the executed step."""
    with pytest.raises(UnsupportedFirstStepError, match="fluctuations' use correlations differ"):
        _predict("two_sources_shared", "adam")
    predicted = _predict("two_sources", "adam")
    assert LATENT_QUADRATURE in predicted.stated
    assert _misses("two_sources", "adam", predicted) == []


def test_a_fixed_size_output_after_the_gated_statistic_is_no_latent_source(monkeypatch):
    """A scale of the logits after the head: the head's output is fixed-size and consumed, but not upstream of the
    gated norm, so the latent's only source is W_post (the head as a source refused at the scale); every gain within
    budget of the executed step."""
    found, sources = [], latent_module.sources

    def recorded(instances, ctx, gated):
        latent = sources(instances, ctx, gated)
        found.append({instances[i][0].output.name for i in latent.sources})
        return latent
    monkeypatch.setattr(latent_module, "sources", recorded)
    predicted = _predict("capped", "adam")
    assert found and all(names == {"W_post"} for names in found)
    assert _misses("capped", "adam", predicted) == []


def test_a_quadrature_interval_above_its_half_width_is_refused(monkeypatch):
    """The quadrature doubles its points up to `MAX_POINTS`, then refuses a gain whose interval stays wider than
    `HALF_WIDTH` (here one no finite sample meets): refused after one doubling."""
    monkeypatch.setattr(latent_module, "HALF_WIDTH", 1e-9)
    monkeypatch.setattr(latent_module, "MAX_POINTS", 2 * latent_module.POINTS)
    with pytest.raises(FirstStepRefused, match=rf"interval half-width .* at {latent_module.REPLICAS} x "
                                               rf"{2 * latent_module.POINTS} draw groups exceeds 1e-09"):
        _predict("written_whole", "adam")


@pytest.mark.slow
@pytest.mark.parametrize(("case", "batch", "seq"), [("written_whole", BATCH, SEQ), ("written_shared", 8, 16)])
def test_the_quadrature_interval_covers_a_reading_at_the_most_points(monkeypatch, case, batch, seq):
    """Each gain's interval at the shipped points and an independent reference's (other scrambling seeds) at
    `MAX_POINTS` groups per scrambling overlap: every gain differs by at most the sum of their half-widths."""
    predicted = _predict(case, "adam", batch, seq)
    stream = latent_module.normal_stream
    monkeypatch.setattr(latent_module, "normal_stream", lambda size, seed: stream(size, seed + 1000))
    monkeypatch.setattr(latent_module, "POINTS", latent_module.MAX_POINTS)
    reference = _predict(case, "adam", batch, seq)
    for key, step in predicted.params.items():
        far = reference.params[key]
        assert abs(step.gain - far.gain) <= (step.quadrature_error * abs(step.gain)
                                             + far.quadrature_error * abs(far.gain))


def test_an_activation_marks_an_atom_at_its_zero_pieces():
    """relu is 0 on a half-line (`Activation.zero_pieces`): its Gaussian mass 1/2 joins an input atom's; other
    activations move an input atom to f(its value), an atom known to sit at 0 to the floor f(0)^2 (one at an unknown
    constant, e.g. a linear map of a shifted atom, to floor 0); no activation clears per-use factors (`Stat.gated`
    inherited)."""
    g = Graph()
    x = g.input("x", g.dim("d", width=1))
    sc = SimpleNamespace(uses_of=lambda stat: Uses(np.eye(2), 0.0))
    rules = {(fn, atom): PRIMITIVES["act"].first_step(g.act(x, fn, name=f"{fn}{atom}").producer,
                                                      [Stat(1.0, along=Along(0.0), atom=atom)], None, sc)
             for fn in ("relu", "tanh", "gelu", "sigmoid") for atom in (None, PointMass(0.5, zero=True))}
    assert {(fn, atom is None): (r.atom, r.gated) for (fn, atom), r in rules.items()} == {
        ("relu", True): (PointMass(0.5, zero=True), None), ("relu", False): (PointMass(0.75, zero=True), None),
        ("tanh", True): (None, None), ("tanh", False): (PointMass(0.5, zero=True), None), ("gelu", True): (None, None),
        ("gelu", False): (PointMass(0.5, zero=True), None), ("sigmoid", True): (None, None),
        ("sigmoid", False): (PointMass(0.5, 0.25), None)}
    unknown = PRIMITIVES["act"].first_step(g.act(x, "sigmoid", name="at_c").producer,
                                           [Stat(1.0, along=Along(0.0), row_atom=PointMass(0.1))], None, sc)
    assert unknown.row_atom == PointMass(0.1)


@pytest.mark.parametrize("fn", sorted(ACTIVATIONS))
def test_the_zero_pieces_are_where_the_executed_activation_is_zero(fn):
    """On [-5, 5] (no float64 underflow to 0 there) the executed activation is 0 inside its zero pieces and nowhere
    else but at most one point (a root, or a piece's closed end)."""
    x = torch.linspace(-5, 5, 10001, dtype=torch.float64)
    zero = act(x, fn) == 0
    inside = torch.zeros_like(x, dtype=torch.bool)
    for lo, hi in ACTIVATIONS[fn].zero_pieces:
        inside |= (x > lo) & (x < hi)
    assert bool(zero[inside].all()) and int(zero[~inside].sum()) <= 1
