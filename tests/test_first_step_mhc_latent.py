"""First-step latent conditioning, its refusals, and the laws it composes."""
import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensor_engine import Graph
from tensor_engine import latent as latent_module
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.along import Along
from tensor_engine.errors import FirstStepRefused
from tensor_engine.latent import LATENT_QUADRATURE, TOLERANCE, mixed_law
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.step_constants import GradientLaw, PointMass, Stat, dense_columns
from tensor_engine.torch_ops import act
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.use_kernels import Coherence, Uses
from tests import bands
from tests.first_step_mhc_cases import RADIAL, THROUGH, _misses, _predict, directed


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
    assert all(0 <= step.quadrature_error <= TOLERANCE for step in predicted.params.values())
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
    scale independent per use or shared by every use (one per group)."""
    k, size, group = 8, 4, latent_module.GROUP

    def law(scale):
        x = Stat(1.0)
        return GradientLaw(size, dense_columns(size, k, x), 1.0, Stat(scale), k, True, x)
    def mixed_of(draws):
        return mixed_law([law(float(scale)) for row in draws for scale in np.broadcast_to(row, group)])
    rng = np.random.default_rng(1)
    draws = np.tile((0.5, 1.5), (128, 1)).reshape(256, 1) if shared else rng.choice((0.5, 1.5), size=(256, group))
    laws = [law(float(scale)) for row in draws for scale in np.broadcast_to(row, group)]
    mixed = mixed_law(laws)
    sampled_scales = rng.choice((0.5, 1.5), size=(400000, 1 if shared else k))
    sampled = np.abs((sampled_scales * rng.standard_normal((400000, k))
                      * rng.standard_normal((400000, k))).sum(1))
    # the independent scale draws are a Monte Carlo too: the mixed law's gain over fresh draws (the shared case's are fixed)
    mixed_gains = [mixed.grad_l1() / size ** 2]
    if not shared:
        mixed_gains += [mixed_of(np.random.default_rng(r).choice((0.5, 1.5), size=(256, group))).grad_l1() / size ** 2
                        for r in range(2, 9)]
    half = math.hypot(bands.mean(sampled), bands.mean(mixed_gains) if len(mixed_gains) > 1 else 0.0)
    assert mixed.grad_f2() == pytest.approx(np.mean([law.grad_f2() for law in laws]), rel=1e-12)
    assert abs(np.mean(mixed_gains) - sampled.mean()) < half


SCALE = 2.0         # log-energy spread of the closed-form signals: a heavy-tailed energy, where a group's root is biased


def _draws(rho, groups, seed):
    """Signal energies exp(SCALE n) of source normals n = sqrt(rho) c + sqrt(1 - rho) u in `latent.GROUP` per-use draws
    sharing each common draw c (groups x draws x 1)."""
    rng = np.random.default_rng(seed)
    c, u = rng.standard_normal((groups, 1, 1)), rng.standard_normal((groups, latent_module.GROUP, 1))
    return np.exp(SCALE * (math.sqrt(rho) * c + math.sqrt(1.0 - rho) * u))


@pytest.mark.parametrize("rho", [1 / 64])
def test_the_root_reads_the_closed_form_of_the_conditional_expectation(rho):
    """K = 1 uses of energies exp(SCALE n) (a Gamma match of nu = 0: the root is sqrt of the conditional mean energy):
    E_c sqrt(E[e | c]) = exp(SCALE^2 (2 - rho) / 8). Over 16 independent draw sets of 512 groups the root
    (`latent._jackknife`) holds it within the 95% t-interval of its sets."""
    found = [np.mean([latent_module._jackknife(g, np.zeros_like(g), np.zeros(len(g)), 1.0)
                      for g in _draws(rho, 512, seed)]) for seed in range(16)]
    assert abs(np.mean(found) - math.exp(SCALE ** 2 * (2 - rho) / 8)) <= bands.mean(found)


@pytest.mark.parametrize("stage", ["pilot", "fresh"])
def test_a_quadrature_standard_error_that_is_not_a_number_is_refused(monkeypatch, stage):
    """A NaN standard error (a replica's gain not finite) is not within the tolerance: refused, after a finite one, at
    the pilot's scramblings or only at the fresh ones read after it."""
    quadrature, calls = latent_module._quadrature, []

    def last_nan(draws, replicas):
        laws, errors = quadrature(draws, replicas)
        calls.append(stage)
        if stage == "pilot" or len(calls) == 2:
            errors = {**errors, list(errors)[-1]: math.nan}
        return laws, errors
    monkeypatch.setattr(latent_module, "_quadrature", last_nan)
    monkeypatch.setattr(latent_module, "MAX_POINTS", latent_module.POINTS)
    with pytest.raises(FirstStepRefused, match="standard error nan"):
        _predict("written_whole", "adam")
    assert len(calls) == (1 if stage == "pilot" else 2)


@pytest.mark.parametrize(("k", "effective", "kurt"), [(2, 0.5, 3.0), (8, 2.0, 3.0), (8, 8.78, 5.0), (128, 405.0, 3.0)])
def test_a_degenerate_latent_reproduces_the_at_mean_rule(k, effective, kurt):
    """Every draw the same law (a latent that changes nothing): the mixed law's sign and SGD gains are the at-mean
    closed form's (`gamma_root_var` at K_eff uses, `_noise_f2`), whatever the uses' coherent excess K_eff - K."""
    x = Stat(1.0, kurt=kurt)
    law = GradientLaw(4, dense_columns(4, k, x), 1.0, Stat(1.0), k, True, x,
                      coherence=Coherence(effective, 1.0, 1.0, batch=2))
    mixed = mixed_law([law] * (8 * latent_module.GROUP))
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
        weights = latent_module._weights([e.law for e in draws])
        return dataclasses.replace(draws[0], law=mixed_law([e.law for e in draws]), draws=tuple(zip(weights, draws)))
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


def test_a_quadrature_standard_error_above_its_tolerance_is_refused(monkeypatch):
    """The quadrature doubles its points up to `MAX_POINTS`, then refuses a gain whose standard error stays above the
    tolerance (here one no finite sample meets): refused after one doubling."""
    monkeypatch.setattr(latent_module, "TOLERANCE", 1e-9)
    monkeypatch.setattr(latent_module, "MAX_POINTS", 2 * latent_module.POINTS)
    with pytest.raises(FirstStepRefused, match=rf"standard error .* at {latent_module.REPLICAS} x "
                                               rf"{2 * latent_module.POINTS} draw groups exceeds 1e-09"):
        _predict("written_whole", "adam")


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
