"""First-step latent conditioning, its refusals, and the laws it composes."""
import dataclasses
import importlib
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scipy.special import gammaln

from tensor_engine import ADAM, SGD, Graph
from tensor_engine import latent as latent_module
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.along import Along
from tensor_engine.errors import FirstStepRefused
from tensor_engine.latent import (GROUP, HALF_WIDTH, LATENT_QUADRATURE, LATENT_ROUNDING, PREDICTED_ZERO, Latent,
                                  conditional, mixed_law)
from tensor_engine.lost import Lost
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives import mix as mix_module
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.step_constants import (GAUSSIAN_ROWS, LOST_DIRECTIONS_DROPPED, POPULATION_NEGLIGIBLE_RADIAL, Column,
                                          GradientLaw, PointMass, Stat, StepContext, _Entry, dense_columns,
                                          step_constants)
from tensor_engine.torch_model import loss_fn
from tensor_engine.torch_ops import act
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.use_kernels import Coherence
from tests import bands
from tests.first_step_mhc_cases import (BATCH, LOST_DIRECTIONS, SEQ, THROUGH, _back, _drawn, _drop_mix_moments,
                                        _fixed_model, _latent_rule, _local, _measured, _misses, _own, _predict)

step_constants_module = importlib.import_module("tensor_engine.step_constants")

POSITIVE = r"a per-use factor not shown to stay away from 0"
# per-use gates whose op keeps them positive (sigmoid), on four or two streams, a shifted read of tanh copies, a bias
# of nonzero init after the read, a Sinkhorn mixing beside a write: conditioned on the latent, derived
DERIVED_GATED = ("written_whole", "written_two", "written_per_stream", "shifted_read_tanh", "bias_before_norm",
                 "mixed_biased_written", "gated_experts")
# factors that can vanish or change sign (zero-mean, tanh, relu, shifted Gaussian gates; copies of a fixed-size
# Gaussian value along growing heads), a gate bias drawn at init (shared by every use), and refusals of the rules
# after the latent (a radial share not derived, or lost along a shifted read: `Stat.lost`; an atom)
REFUSED_GATED = {**{case: POSITIVE for case in ("written_tanh", "written_tanh_two", "written_relu",
                                                "written_relu_scaled", "written_shifted_gaussian", "tanh_read",
                                                "lin_read", "gqa_growing", "parallel_block",
                                                *(f"written_tanh_{op}" for op in THROUGH))},
                 "written_tanh_biased": "a random draw shared by every use",
                 **{case: LOST_DIRECTIONS for case in ("nested_sum", "nested_sum_negative")},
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
    bounded); elsewhere a rule after the latent refuses its own reading."""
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
        entries, laws, errors = quadrature(replicas)
        calls.append(stage)
        if stage == "pilot" or len(calls) == 2:
            errors = {**errors, list(errors)[-1]: math.nan}
        return entries, laws, errors
    monkeypatch.setattr(latent_module, "_quadrature", last_nan)
    monkeypatch.setattr(latent_module, "MAX_POINTS", latent_module.POINTS)
    with pytest.raises(FirstStepRefused, match="interval half-width nan"):
        _predict("written_whole", "adam")
    assert len(calls) == (1 if stage == "pilot" else 2)


@pytest.mark.parametrize("meets", [True, False])
def test_a_fresh_interval_above_the_half_width_is_a_new_pilot_read_once(monkeypatch, meets):
    """A fresh reading wider than `HALF_WIDTH` sets the points its errors ask for (twice `PILOT` of `HALF_WIDTH`: 8.2
    times, 16 points from 1) and is read once more on fresh scramblings: kept if it meets it, else refused."""
    quadrature, reads = latent_module._quadrature, []

    def widened(replicas):
        entries, laws, errors = quadrature(replicas)
        reads.append((len(replicas[0]) // latent_module.GROUP, replicas[0][0][0].common))
        wide = len(reads) == 2 or len(reads) == 3 and not meets
        return entries, laws, dict.fromkeys(errors, 2 * latent_module.HALF_WIDTH if wide else 0.0)
    monkeypatch.setattr(latent_module, "_quadrature", widened)
    monkeypatch.setattr(latent_module, "POINTS", 1)
    if meets:
        predicted = _predict("written_whole", "adam")
        assert all(step.quadrature_error == 0.0 for step in predicted.params.values())
    else:
        with pytest.raises(FirstStepRefused, match=rf"at {latent_module.REPLICAS} x 16 draw groups exceeds"):
            _predict("written_whole", "adam")
    assert [points for points, _ in reads] == [1, 1, 16]
    pilot, fresh, again = (common for _, common in reads)
    assert not np.array_equal(fresh, pilot) and not np.array_equal(again, fresh)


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


@pytest.mark.parametrize("case", ["written_read", "written_read_copy", "near_copies_0.1", "near_copies_0.01",
                                  "scaled_copies"])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_normalised_read_of_streams_matches_the_executed_gate_step(monkeypatch, case, name):
    """Gate gains reflect the direction removed by the normalised read, including on exact and near copies."""
    exact_reads = {"written_read": {"read"}, "scaled_copies": {"collapse", "mixed"}}.get(case, set())
    seen = set()
    original = mix_module.mixed_stream

    def checked_mix(sc, op, *args):
        out, backward = original(sc, op, *args)
        if op.output.name not in exact_reads:
            return out, backward

        def back(g):
            dw, dx = backward(g)
            # annihilated up to the composed second moments' rounding (`PREDICTED_ZERO`, against the values' gradient)
            assert dw.rms <= PREDICTED_ZERO * dx.rms, op.output.name
            seen.add(op.output.name)
            return dw, dx

        return out, back

    with monkeypatch.context() as check:
        check.setattr(mix_module, "mixed_stream", checked_mix)
        predicted = _predict(case, name)
    assert seen == exact_reads
    cancellations = {"written_read": ("W_pre", "S_pre", "W_post", "S_post"),
                     "scaled_copies": ("W_res", "S_res", "W_head_pre", "S_head_pre")}
    assert _misses(case, name, predicted, cancellations=tuple((p, 0) for p in cancellations.get(case, ()))) == []
    if case == "scaled_copies":
        _drop_mix_moments(monkeypatch, "lost", lambda op: op.output.name == "mixed")
        kind = "mix"
    else:
        expand = type(PRIMITIVES["expand"])
        first_step = expand.first_step

        def drop_moments(self, op, xs, y, sc):
            rule = first_step(self, op, xs, y, sc)
            if op.output.name == "Cx":
                return dataclasses.replace(rule, backward=lambda g: rule.backward(dataclasses.replace(g, lost=None)))
            return rule

        monkeypatch.setattr(expand, "first_step", drop_moments)
        kind = "expand"
    with pytest.raises(UnsupportedFirstStepError, match=rf"op kind '{kind}'.*{LOST_DIRECTIONS}"):
        _predict(case, name)


@pytest.mark.parametrize("case, gates", [("written_read_eps", ("W_pre", "S_pre", "W_post", "S_post")),
                                         ("scaled_copies_eps", ("W_res", "S_res", "W_head_pre", "S_head_pre"))])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_the_default_norm_eps_leaves_the_cancelled_gates_below_rounding(case, gates, name):
    """At the norms' default eps (1e-12) the normalised read is not exactly scale-free: the gates' gains, predicted and
    executed, stay below the composed moments' resolution (`PREDICTED_ZERO`), every other gain within budget."""
    predicted = _predict(case, name)
    assert _misses(case, name, predicted, cancellations=tuple((p, 0) for p in gates)) == []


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
    sc = StepContext(None, 1, 2, frozenset())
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


@pytest.mark.parametrize(("case", "site"), [("gelu_read", ("act", "post")), ("shifted_read", ("offset", "shift")),
                                            ("shifted_read_negative", ("offset", "shift"))])
def test_an_underived_transport_after_a_conditioned_read_is_stated(case, site):
    result = _predict(case, "adam")
    assert LATENT_QUADRATURE in result.stated
    assert LOST_DIRECTIONS_DROPPED in result.stated
    assert any(site in sites for sites in result.lost_drops.values())


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_constant_init_gate_gain_behind_negligible_eps_matches_execution(name):
    predicted = _predict("written_gained", name)
    assert LATENT_QUADRATURE in predicted.stated
    assert predicted.forward["alpha"][0].rms == pytest.approx(0.25 * predicted.forward["W_post"][0].rms)
    law = predicted.params[("alpha", 0)].law
    assert law.mean == law.mean_sd == 0.0 < law.grad_f2()
    assert POPULATION_NEGLIGIBLE_RADIAL in predicted.stated
    assert _measured("written_gained", name)[("alpha", 0)].mean() > 0.0
    assert _misses("written_gained", name, predicted) == []


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_random_parameter_on_latent_values_is_refused(name):
    with pytest.raises(UnsupportedFirstStepError, match="a random draw shared by every use"):
        _predict("written_random_bias", name)


def test_mixed_law_keeps_the_variance_of_each_repeated_signal_row():
    k, repeats = 8, 3
    variances = np.array([0.5, 1.5])
    x = Stat(1.0, abs_mean=1.0, kurt=1.0)
    delta = Stat(1.0, kurt=3 * np.mean(variances ** 2), along=Along(0.0, np.diag(variances)))
    law = GradientLaw(repeats * len(variances), dense_columns(1, k, x), 1.0, delta, k, x=x, row_repeats=repeats)
    mixed = mixed_law([law] * GROUP, _own(1))
    assert mixed.grad_f2() == pytest.approx(repeats * k * variances.sum(), rel=1e-12)
    assert mixed.grad_l1() == pytest.approx(repeats * np.sqrt(2 * k * variances / math.pi).sum(), rel=1e-12)


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_reading_mix_values_as_independent_misses_near_copies(monkeypatch, name):
    """Reading the values' gradient as independent misses the write gate's small step on near copies."""
    original = mix_module.mixed_stream

    def independent(*args):
        out, backward = original(*args)

        def back(g):
            dw, dx = backward(g)
            return dw, dataclasses.replace(dx, lost=Lost())

        return out, back

    monkeypatch.setattr(mix_module, "mixed_stream", independent)
    case = "near_copies_0.01"
    assert _misses(case, name, _predict(case, name), ("W_post",))


def test_latent_partial_zero_requires_every_live_gain_to_be_unresolved():
    sc = _local({})
    live, partial = ("live", 0), ("partial", 0)
    op = SimpleNamespace(kind="test", attrs={})

    def entry(gain, along=Along(0.0)):
        delta = Stat(math.sqrt(gain / 2), along=along)
        law = GradientLaw(2, (Column(1, 1.0, 1.0),), 1.0, delta, 1.0)
        return _Entry(op, law, SGD.transform, DEFAULT_BETAS, 1.0, False, 1.0, False, 1.0, 1.0, False)

    large, residue = entry(1.0), entry(PREDICTED_ZERO / 2, Along(0.0, np.diag([0.0, 2.0])))
    draws = [SimpleNamespace(entries=entries, sc=sc, refused={})
             for entries in ({live: large}, {live: large, partial: residue})]
    entries = latent_module._entries(draws)
    assert entries[live] == [large, large]
    assert len(entries[partial]) == len(draws)
    for e in entries[partial]:
        step_constants_module._law_entries(e.op, e.law, e.transform.entrywise)
        assert e.step(partial, e.law, sc).gain == e.law.nonzero() == 0.0
    assert LATENT_ROUNDING in sc.stated
    draws.append(SimpleNamespace(entries={live: large, partial: entry(2 * PREDICTED_ZERO)}, sc=sc, refused={}))
    refusal = "^partial: a gradient that vanishes at some of the latent's draws only$"
    with pytest.raises(FirstStepRefused, match=refusal):
        latent_module._entries(draws)










def test_a_private_linear_skip_shares_the_downstream_projector():
    """The skip and private linear adjoints carry one shared radial coefficient."""
    g = Graph()
    s, d, c = g.dim("s", base_size=1), g.dim("d", width=1), g.dim("c")
    dummy = g.input("dummy", s, encoding="dense")
    a = g.offset(g.bias(g.zero(dummy), "gate"), "one", value=1.0)
    v = g.input("values", (s, d), encoding="dense")
    x = g.mix(a, v, s, "read")
    y = g.add(x, g.linear(x, d, "branch"), "sum")
    z = g.norm(y, "normalized", gain=False, eps=2.0)
    g.loss(g.linear(z, c, "head"), CROSS_ENTROPY)
    n = 256
    head_std = 1e-8 / math.sqrt(n)
    m = _fixed_model(g, {"s": 1, "d": n, "c": 2}, SGD, base_std={"head": head_std, "branch": 1 / math.sqrt(n)})
    predicted = step_constants(m, SGD, betas=DEFAULT_BETAS, input_stats={"values": Stat(1.0, along=Along(0.0))})
    assert predicted.forward["one"][0].along.mean == 1.0
    assert not predicted.forward["read"][0].gated
    gate_ms = predicted.params["gate", 0].law.delta.rms ** 2
    # At m=2 the squared radial probe is 2n and its variance is scaled by (1 - 1/2)^2 / (2 + 2).
    base_ms = predicted.classes * predicted.loss_gradient_ms * head_std ** 2
    assert 4 * gate_ms / (n * base_ms) == pytest.approx(0.5, rel=1e-12, abs=0.0)


def test_two_fixed_rms_normalisations_remove_the_direction_once():
    """An epsilon-free RMSNorm is idempotent, including its derivative."""
    def energy(count):
        g = Graph()
        ids, f, v = g.dim("ids"), g.dim("f", base_size=4), g.dim("v")
        x = g.linear(g.input("tokens", ids), f, "W")
        for i in range(count):
            x = g.norm(x, f"n{i}", gain=False, eps=0.0)
        g.loss(g.linear(x, v, "head"), CROSS_ENTROPY)
        m = _fixed_model(g, {"ids": 8, "f": 4, "v": 8}, SGD)
        return step_constants(m, SGD, betas=DEFAULT_BETAS).params["W", 0].law.grad_f2()

    assert energy(2) / energy(1) == pytest.approx(1.0, rel=1e-12)


def test_a_zero_summand_cannot_supply_the_copy_probe():
    """Normalising a constant offset of zero copies annihilates their scalar adjoint: the zero summand's probe
    component is zero, the norm's removed mean square kept, and the copy sum, which has no direction to read the
    constant probe along, refuses."""
    g = Graph()
    one, d = g.dim("one", base_size=1), g.dim("d", width=1)
    s = g.linear(g.input("id", one), one, "s", zero_init=True)
    copies = g.expand(s, (d,), "copies", new=())
    shift = g.offset(copies, "shift", value=1.0)
    y = g.norm(shift, "norm", gain=False, eps=0.0)
    sc = _local({one: 1, d: 64})
    zero = Stat(0.0, along=Along(0.0))
    ones = Stat(1.0, abs_mean=1.0, kurt=1.0, along=Along(1.0))
    normal = Stat(1.0, along=Along(0.0))
    (ds,) = _back(shift, [zero], normal, sc)
    assert ds.lost.empty
    assert _back(copies, [zero], ds, sc)[0].rms ** 2 == 64.0

    (dn,) = _back(y, [ones], normal, sc)
    (ds,) = _back(shift, [zero], dn, sc)
    assert not np.any(ds.lost.psi) and ds.lost.removed_ms == dn.lost.removed_ms > 0
    with pytest.raises(UnsupportedFirstStepError, match="a zero-valued copy has no direction for the constant probe"):
        _back(copies, [zero], ds, sc)


@pytest.mark.parametrize("conditioned", [False, True])
@pytest.mark.parametrize("value", [None, -0.5])     # None: no traced value, the default constant 1
def test_a_constant_lerp_refuses_the_random_weight_law(conditioned, value):
    g = Graph()
    d = g.dim("d", base_size=4) if conditioned else g.dim("d", width=1)
    a, b = (g.input(name, d, encoding="dense") for name in ("a", "b"))
    g.init_laws["w"] = "const"
    y = g.lerp(a, b, "interpolate", "w", dims=() if conditioned else (d,))
    if value is not None:
        g.init_constants["w"] = value
    sc = _local({d: 4} if conditioned else {d: 8}, init=0.5, multiplier=2.0)
    normal = Stat(1.0, along=Along(0.0))
    with pytest.raises(FirstStepRefused, match="a nonzero constant init where the rule reads a zero-mean draw"):
        if conditioned:
            _latent_rule(y, [[1, -1, 1, -1], [1, 1, -1, -1]], sc)
        else:
            _back(y, [normal, normal], normal, sc)


def test_a_mixed_gain_keeps_the_variance_of_its_conditional_mean():
    """One use mixes gradient energies. Repeated uses average only the per-use part of their means."""
    g = Graph()
    f = g.dim("f", base_size=1)
    y = g.gain(g.input("x", f, encoding="dense"), "gain", dims=())
    sc = _local({f: 1})
    sc.population = step_constants_module.PopulationPath(1.0, 2)
    normal = Stat(1.0, along=Along(0.0), loss_kernel=sc.constant_uses())
    a, b = (_latent_rule(y, [[value]], sc).gradient(normal) for value in (1, 3))
    assert mixed_law([a, b] * (GROUP // 2), _own(1)).grad_f2() == pytest.approx(46.0)

    k = 4
    a, b = (dataclasses.replace(law, uses=k, coherence=None, mean=k * law.mean) for law in (a, b))
    assert mixed_law([a, b] * (GROUP // 2), _own(1)).mean_sd ** 2 == pytest.approx(16 * k)
    assert mixed_law([a] * GROUP + [b] * GROUP, _own(2)).mean_sd ** 2 == pytest.approx(16 * k ** 2)


@pytest.mark.parametrize("learned_norm", [False, True])
def test_a_later_rms_normalisation_annihilates_the_population_gain(learned_norm):
    """A common rescale of the gains has zero derivative on each sample."""
    g = Graph()
    d, v = g.dim("d", width=1), g.dim("v")
    x = g.input("x", d, encoding="dense")
    a = g.norm(x, "a", eps=0.0) if learned_norm else g.gain(x, "a", dims=(d,))
    g.loss(g.linear(g.norm(a, "n", gain=False, eps=0.0), v, "head"), CROSS_ENTROPY)
    m = _fixed_model(g, {"d": 32, "v": 8}, SGD).double()
    p = step_constants(m, SGD, betas=DEFAULT_BETAS)
    logits, _ = m(None, inputs={"x": torch.linspace(-1.0, 1.0, 32, dtype=torch.float64).reshape(1, 1, -1)})
    loss_fn(logits, torch.zeros(1, 1, dtype=torch.long)).backward()
    assert m.params["a__0"].grad.mean().item() == pytest.approx(0.0, abs=1e-14)
    assert p.params["a", 0].law.mean == 0.0


def test_a_binary_readout_with_repeated_inputs_uses_the_previous_closure():
    """The two uses share their embedding, even though the two target signs are independent."""
    g = Graph()
    v, d, c = g.dim("v", base_size=1), g.dim("d", width=1), g.dim("c")
    x = g.linear(g.input("tokens", v), d, "embed")
    g.loss(g.linear(x, c, "head", zero_init=True), CROSS_ENTROPY)
    m = _fixed_model(g, {"v": 1, "d": 32, "c": 2}, ADAM)
    law = step_constants(m, ADAM, batch=2, betas=DEFAULT_BETAS).params["head", 0].law
    assert law.corr == 1.0
    assert law.loss_hits == (2, None)
    assert law.grad_l1() == dataclasses.replace(law, loss_hits=None).grad_l1()


@pytest.mark.parametrize("along", [None, Along()])
def test_a_loss_hit_law_with_an_underived_input_mean_uses_the_previous_closure(along):
    x = Stat(1.0, along=along)
    law = GradientLaw(3, dense_columns(1, 3, x), 1.0, Stat(1.0, kurt=1.5), 3, x=x, loss_hits=(3, None))
    assert law.grad_l1() == dataclasses.replace(law, loss_hits=None).grad_l1()


def test_loss_hits_for_nearly_unit_mean_mix_neighbouring_integer_counts():
    x = Stat(1.0, kurt=1.0, along=Along(math.nextafter(1.0, 0.0)))
    n = 2.5
    law = GradientLaw(2, dense_columns(1, n, x), 1.0, Stat(1.0, kurt=1.0), n, x=x, loss_hits=(2, None))
    # Two fair target hits give E|H - 1| = 1/2; three give E|H - 3/2| = 3/4 before normalising by the signal RMS.
    assert law.grad_l1() / law.numel == pytest.approx((1 / 2 + 3 / 4) / 2 / 0.5)


@pytest.mark.parametrize(("kurt", "mean"), [(1.0, 0.0), (2.0, 0.0), (2.0, 0.4)])
def test_loss_hits_on_a_lighter_tailed_input_read_a_coin_plus_gaussian_matched_to_its_kurtosis(kurt, mean):
    """A loss-hit sum over 32 uses of 16 classes on inputs mean + a fair coin + a Gaussian of central kurtosis 3 - 2 f^2
    (f the coin's variance share; kurtosis 1: the input is exactly two-point) matches its Monte Carlo E|sum|; the
    Gaussian reading it replaces is outside the band."""
    classes, uses, draws = 16, 32, 64
    variance = 1 - mean * mean
    x = Stat(1.0, kurt=mean ** 4 + 6 * mean * mean * variance + kurt * variance ** 2, along=Along(mean))
    law = GradientLaw(1, dense_columns(1, uses, x), 1.0, Stat(1.0), uses, x=x, loss_hits=(classes, None))
    miss = 1 / classes
    coin = math.sqrt((3 - kurt) / 2)
    rng = np.random.default_rng(0)
    blocks = []
    for _ in range(draws):
        atoms = miss - (rng.integers(0, classes, (8192, uses)) == 0)
        inputs = mean + math.sqrt(variance) * (math.sqrt(coin) * rng.choice([-1.0, 1.0], (8192, uses))
                                               + math.sqrt(1 - coin) * rng.standard_normal((8192, uses)))
        blocks.append(np.abs((atoms * inputs).sum(axis=1)).mean() / math.sqrt(miss * (1 - miss)))
    band = bands.mean(blocks, tests=3)
    assert abs(law.grad_l1() - np.mean(blocks)) <= band
    if mean == 0.0:
        gaussian = dataclasses.replace(law, x=dataclasses.replace(x, kurt=3.0))
        assert abs(gaussian.grad_l1() - np.mean(blocks)) > band


def _two_point_l1(uses, monkeypatch) -> tuple[float, int]:
    """E|S| of the loss-hit closure on +-1 inputs over ``uses`` uses of two classes, and its integrand evaluations."""
    calls, quad = [0], step_constants_module.integrate.quad

    def counted(f, *args, **kwargs):
        def g(t):
            calls[0] += 1
            return f(t)
        return quad(g, *args, **kwargs)
    x = Stat(1.0, kurt=1.0, along=Along(0.0))
    law = GradientLaw(1, dense_columns(1, uses, x), 1.0, Stat(1.0), uses, x=x, loss_hits=(2, None))
    with monkeypatch.context() as patch:
        patch.setattr(step_constants_module.integrate, "quad", counted)
        return law.grad_l1(), calls[0]


@pytest.mark.parametrize("uses", [7, 4096, 100_000])
def test_a_two_point_input_over_many_uses_reads_its_exact_loss_hit_sum_in_constant_time(uses, monkeypatch):
    """Two classes: every use's atom is +-1/2, so on +-1 inputs the sum is half a Rademacher walk, E|S_n| exact by the
    binomial law; the folded transform reads it to the closure's tolerance with as many integrand evaluations (each
    O(1) in the count) as at 7 uses, give or take quad's adaptivity (an enumeration over hits and signs took 52 s at
    4096 uses)."""
    steps = np.arange(uses + 1)
    exact = float(np.sum(np.exp(gammaln(uses + 1) - gammaln(steps + 1) - gammaln(uses - steps + 1) - uses * math.log(2))
                         * np.abs(2 * steps - uses)))
    l1, calls = _two_point_l1(uses, monkeypatch)
    assert l1 == pytest.approx(exact, rel=1e-8)
    assert calls <= 2 * _two_point_l1(7, monkeypatch)[1]


@pytest.mark.parametrize("case", ["gated_residual", "gated_residual_loud", "gated_residual_loud_layer"])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_final_norm_over_a_per_token_gated_branch_reads_its_statistic_per_token(monkeypatch, case, name):
    """A sigmoid gate per token times a branch, added to the embedding, then the final norm: its statistic varies per
    token and is read conditioned on the gate's latent; reading it at its mean (1/E[m]) misses the gate and branch."""
    predicted = _predict(case, name)
    assert LATENT_QUADRATURE in predicted.stated
    measured = _measured(case, name)
    assert _misses(case, name, predicted, measured=measured) == []
    if case == "gated_residual":
        return
    norm = type(PRIMITIVES["norm"])
    first_step = norm.first_step
    seen = []

    def recording(self, op, xs, y, sc):
        seen.append(xs[0].rms)
        return first_step(self, op, xs, y, sc)

    with monkeypatch.context() as record:
        record.setattr(norm, "first_step", recording)
        _predict(case, name)
    mean = float(np.mean(seen))

    def at_mean(self, op, xs, y, sc):
        return first_step(self, op, [dataclasses.replace(xs[0], rms=mean), *xs[1:]], y, sc)

    monkeypatch.setattr(norm, "first_step", at_mean)
    missed = {key[0] for key, *_ in _misses(case, name, _predict(case, name), measured=measured)}
    assert {"W_gate", "W_b"} <= missed
