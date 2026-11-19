"""Fresh Gaussian readouts: exact contractions and Monte Carlo covariance convergence.

For the two-layer linear witness the CLT coefficient is N^-1/2 sum_i U_i v_i. Its
variance is one and its fourth moment is 3 + 6/N; this finite-particle excess
kurtosis vanishes with N. Polynomial moments use exact-degree quadrature. The
nonlinear shifted-tanh witness checks the claim's covariance against the shipped
calculator's seed-averaged Gram using an analytical concentration bound.
"""
from fractions import Fraction
from functools import partial
from itertools import product
import math

import numpy as np
import pytest
import torch

from tensor_engine import SGD, Graph, derive_for, parameterize
from tensor_engine.claims import (INIT_MLP_READOUT_CLT, LAYERED_ENERGY_CLT, LAYERED_PSEUDOLIPSCHITZ_CLT,
                                  MLP_GRAM_STATISTIC_JOINT_CLT, MLP_GRAM_STATISTIC_JOINT_CLT_SMOOTH, NETSOR_CLT,
                                  READOUT_INIT_SECOND_MOMENT)
from tensor_engine.exponents import Mono
from tensor_engine.init_law import InitLaw
from tensor_engine.primitives.base import weight_std
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.series import Origin, Series
from tests.cached import cache


DTYPE = torch.float64
HALF_ORDER = Fraction(-1, 2)
pytestmark = pytest.mark.usefixtures("one_thread")


def _witness(*, inputs=1, outputs=1, base_width=1, virtual=1, fluctuations=True):
    graph = Graph()
    fixed = graph.dim("input")
    width = graph.dim("width", width=1)
    out = graph.dim("output")
    hidden = graph.linear(graph.input("x", fixed, encoding="dense"), width, "hidden")
    graph.loss(graph.linear(hidden, out, "readout"))
    derivation = derive_for(graph, SGD)
    rules = parameterize(derivation, SGD)
    base = {"input": inputs, "width": base_width, "output": outputs}
    model = LimitModel(graph, derivation, rules, SGD, base, virtual=virtual, fluctuations=fluctuations)
    return model, derivation


def _replace_draw(model, key, draw):
    previous = model.params[key].value
    term = previous.terms[previous.lead]
    model.params[key].value = Series.of(draw, previous.lead, term.parity)


def _gaussian_draw(model, key, standard_normal, monkeypatch):
    op = next(op for op in model.graph.ops if op.param is not None and f"{op.param.name}__0" == key)

    def normal(shape):
        assert tuple(shape) == tuple(standard_normal.shape)
        return standard_normal.clone()

    with monkeypatch.context() as patch:
        patch.setattr(torch, "randn", normal)
        coefficient = model._draw(op, tuple(standard_normal.shape), model.init[op.param.name].coef, seed=0)
    _replace_draw(model, key, coefficient)


def _forward(model, x):
    tokens = torch.zeros(x.shape[:2], dtype=torch.long)
    return model.forward(tokens, inputs={"x": x})


def _coefficient(model, x):
    node = _forward(model, x)[("readout", 0)]
    coefficient = node.value.coef(HALF_ORDER)
    return torch.zeros(node.shape, dtype=DTYPE) if coefficient is None else coefficient


@pytest.mark.parametrize("base_width, virtual", [(1, 1), (1, 4), (4, 1), (4, 3)])
def test_particle_readout_equals_rescaled_executed_network(base_width, virtual):
    """The stored CLT coefficient uses the same draws and normalization as the finite graph."""
    model, derivation = _witness(inputs=4, outputs=2, base_width=base_width, virtual=virtual)
    x = torch.tensor([[[2.0, 0.0, 0.0, 0.0]], [[2.0, 2.0, 0.0, 0.0]]], dtype=DTYPE)
    values = _forward(model, x)
    output = values[("readout", 0)].value
    assert output.lead == HALF_ORDER
    assert output.terms[HALF_ORDER].origin is Origin.CLT
    assert output.terms[HALF_ORDER].parity == {}
    hidden = values[("hidden", 0)].value.coef(0)
    head = model.params["readout__0"].value.coef(-1)
    assert model.layout.vsize(model.graph.dims["width"]) == base_width * virtual
    expected = torch.einsum("bpn,on->bpo", hidden, head) / math.sqrt(virtual)
    torch.testing.assert_close(output.coef(HALF_ORDER), expected, rtol=2e-14, atol=2e-14)

    finite = GraphModel(model.graph, derivation, model.rules,
                        Shape(model.layout.base, {"width": virtual}, {})).to(DTYPE)
    with torch.no_grad():
        for key, parameter in model.params.items():
            series = parameter.value
            finite.params[key].copy_(series.coef(series.lead) * virtual ** float(series.lead))
    logits, _ = finite(None, inputs={"x": x})
    torch.testing.assert_close(output.coef(HALF_ORDER), math.sqrt(virtual) * logits[0],
                               rtol=2e-14, atol=2e-14)
    torch.testing.assert_close(_coefficient(model, x), output.coef(HALF_ORDER), rtol=0, atol=0)


@pytest.mark.parametrize("base_width, virtual", [(1, 4), (4, 1)])
def test_correlated_inputs_keep_the_exact_conditional_readout_covariance(base_width, virtual, monkeypatch):
    """Evaluate the linear response to every readout coordinate, giving its full Gaussian covariance."""
    model, _ = _witness(inputs=4, outputs=2, base_width=base_width, virtual=virtual)
    x = torch.tensor([[[2.0, 0.0, 0.0, 0.0]], [[2.0, 2.0, 0.0, 0.0]]], dtype=DTYPE)
    hidden_draw = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
                                [1.0, 1.0, 0.0, 0.0], [1.0, -1.0, 0.0, 0.0]], dtype=DTYPE)
    _gaussian_draw(model, "hidden__0", hidden_draw, monkeypatch)
    responses = []
    for coordinate in range(8):
        draw = torch.zeros(2, 4, dtype=DTYPE)
        draw.flatten()[coordinate] = 1.0
        _gaussian_draw(model, "readout__0", draw, monkeypatch)
        responses.append(_coefficient(model, x).flatten())
    response = torch.stack(responses, dim=1)
    covariance = response @ response.T
    empirical_gram = torch.tensor([[0.75, 0.75], [0.75, 1.5]], dtype=DTYPE)
    torch.testing.assert_close(covariance, torch.kron(empirical_gram, torch.eye(2, dtype=DTYPE)),
                               rtol=0, atol=0)
    assert torch.linalg.det(empirical_gram) == 0.5625


@pytest.mark.parametrize("particles", [1, 2])
def test_exact_gaussian_quadrature_exposes_finite_particle_non_gaussianity(particles, monkeypatch):
    """Three nodes integrate degree <= 5 per independent normal; readout fourth powers have degree <= 4."""
    model, _ = _witness(virtual=particles)
    x = torch.ones(1, 1, 1, dtype=DTYPE)
    nodes = (-math.sqrt(3), 0.0, math.sqrt(3))
    weights = (Fraction(1, 6), Fraction(2, 3), Fraction(1, 6))
    moments = torch.zeros(4, dtype=DTYPE)
    for indices in product(range(3), repeat=2 * particles):
        draw = torch.tensor([nodes[i] for i in indices], dtype=DTYPE)
        _gaussian_draw(model, "hidden__0", draw[:particles].reshape(particles, 1), monkeypatch)
        _gaussian_draw(model, "readout__0", draw[particles:].reshape(1, particles), monkeypatch)
        coefficient = _coefficient(model, x).item()
        weight = math.prod(weights[i] for i in indices)
        moments += float(weight) * torch.tensor([coefficient ** k for k in range(1, 5)], dtype=DTYPE)
    expected = torch.tensor([0.0, 1.0, 0.0, 3 + 6 / particles], dtype=DTYPE)
    torch.testing.assert_close(moments, expected, rtol=0, atol=2e-13)
    assert moments[3] > 3.0  # A centered Gaussian of variance one has fourth moment three.


def test_exact_joint_moments_keep_correlations_but_do_not_make_the_particle_law_gaussian(monkeypatch):
    model, _ = _witness(inputs=4)
    x = torch.tensor([[[2.0, 0.0, 0.0, 0.0]], [[2.0, 2.0, 0.0, 0.0]]], dtype=DTYPE)
    nodes = (-math.sqrt(3), 0.0, math.sqrt(3))
    weights = (Fraction(1, 6), Fraction(2, 3), Fraction(1, 6))
    covariance = torch.zeros(2, 2, dtype=DTYPE)
    cross_fourth = 0.0
    for i, j, k in product(range(3), repeat=3):
        _gaussian_draw(model, "hidden__0", torch.tensor([[nodes[i], nodes[j], 0.0, 0.0]], dtype=DTYPE),
                       monkeypatch)
        _gaussian_draw(model, "readout__0", torch.tensor([[nodes[k]]], dtype=DTYPE), monkeypatch)
        y = _coefficient(model, x).flatten()
        weight = float(weights[i] * weights[j] * weights[k])
        covariance += weight * torch.outer(y, y)
        cross_fourth += weight * float(y[0].square() * y[1].square())
    target = torch.tensor([[1.0, 1.0], [1.0, 2.0]], dtype=DTYPE)
    torch.testing.assert_close(covariance, target, rtol=0, atol=2e-13)
    assert torch.linalg.det(target) == 1
    assert cross_fourth == pytest.approx(12, rel=0, abs=2e-13)
    assert cross_fourth > target[0, 0] * target[1, 1] + 2 * target[0, 1].square()


def test_disabling_fluctuations_drops_the_readout_but_reports_its_order():
    model, _ = _witness(virtual=4, fluctuations=False)
    values = _forward(model, torch.ones(1, 1, 1, dtype=DTYPE))
    assert values[("readout", 0)].value.is_zero
    order, coefficient = model.fluctuations["readout@0"]
    assert order == HALF_ORDER
    assert coefficient > 0


def _shifted_tanh_witness(*, virtual, seed=0):
    graph = Graph()
    fixed = graph.dim("input")
    width = graph.dim("width", width=1)
    out = graph.dim("output")
    h1 = graph.linear(graph.input("x", fixed, encoding="dense"), width, "input_weight")
    a1 = graph.offset(graph.act(h1, "tanh", "tanh1"), "activation1", value=2)
    h2 = graph.linear(a1, width, "hidden_weight")
    a2 = graph.offset(graph.act(h2, "tanh", "tanh2"), "activation2", value=2)
    graph.loss(graph.linear(a2, out, "readout"))
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                       {"input": 1, "width": 1, "output": 1}, virtual=virtual, seed=seed)
    return model


def test_shifted_tanh_witness_uses_the_proved_covariance_recursion(monkeypatch):
    """CLT.initVariance: q1=E(2+tanh Z)^2, q2=E(2+tanh(sqrt(q1) Z))^2; the engine uses particle means."""
    model = _shifted_tanh_witness(virtual=4)
    raw_input = torch.tensor([-2.0, -0.5, 0.75, 1.5], dtype=DTYPE)
    raw_hidden = torch.tensor([-1.25, -0.25, 0.5, 1.75], dtype=DTYPE)
    raw_head = torch.tensor([1.0, -1.0, 2.0, -2.0], dtype=DTYPE)
    _gaussian_draw(model, "input_weight__0", raw_input[:, None], monkeypatch)
    _gaussian_draw(model, "readout__0", raw_head[None, :], monkeypatch)
    normal = torch.randn
    seen = []

    def hidden_noise(*shape, **kwargs):
        if kwargs.get("generator") is model.stream("param hidden_weight__0"):
            assert shape == (4, 1)
            seen.append(shape)
            return raw_hidden[:, None].clone()
        return normal(*shape, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "randn", hidden_noise)
        values = _forward(model, torch.ones(1, 1, 1, dtype=DTYPE))
    assert seen == [(4, 1)]
    first = 2 + raw_input.tanh()
    q1 = first.square().mean()
    second = 2 + (q1.sqrt() * raw_hidden).tanh()
    torch.testing.assert_close(values[("activation1", 0)].value.coef(0).flatten(), first,
                               rtol=2e-14, atol=2e-14)
    torch.testing.assert_close(values[("activation2", 0)].value.coef(0).flatten(), second,
                               rtol=2e-14, atol=2e-14)
    torch.testing.assert_close(values[("readout", 0)].value.coef(HALF_ORDER).flatten(),
                               (raw_head @ second / 2).reshape(1), rtol=2e-14, atol=2e-14)
    assert first.min() > 1 and second.min() > 1

    responses = []
    for coordinate in range(4):
        draw = torch.zeros(1, 4, dtype=DTYPE)
        draw[0, coordinate] = 1
        _gaussian_draw(model, "readout__0", draw, monkeypatch)
        responses.append(_coefficient(model, torch.ones(1, 1, 1, dtype=DTYPE)).item())
    conditional_variance = torch.tensor(responses, dtype=DTYPE).square().sum()
    torch.testing.assert_close(conditional_variance, second.square().mean(), rtol=2e-14, atol=2e-14)


def test_init_mlp_covariance_evaluator_composes_both_gaussian_moments():
    # For phi(x)=2+x, the first energy is 5 and the second is 4+5.
    assert INIT_MLP_READOUT_CLT.evaluate(activation=lambda z: 2 + z) == pytest.approx(9, rel=0, abs=1e-12)
    assert INIT_MLP_READOUT_CLT.evaluate(activation=lambda z: z * 0) == 0


def _shifted_tanh_gram_tolerance(particles, seeds, alpha):
    """For g(q)=E(2+tanh(sqrt(q)Z))^2, |g'|<=1 and |g''|<=4 by Gaussian integration by parts.

    tanh² has second derivative bounded by 2 and fourth derivative bounded by 16.
    Taylor bounds the finite-particle bias; Hoeffding and bounded differences bound
    the second-layer sampling and first-layer propagation with total failure alpha.
    """
    span = 3 ** 2 - 1 ** 2  # (2+tanh)^2 lies in [1,9].
    bias = 4 * (span ** 2 / 4) / (2 * particles)
    deviations = 2 * span * math.sqrt(math.log(4 / alpha) / (2 * seeds * particles))
    return bias + deviations


def test_shifted_tanh_particle_gram_matches_claim_covariance():
    activation = lambda z: 2 + np.tanh(z)
    target = INIT_MLP_READOUT_CLT.evaluate(activation=activation)
    refined = INIT_MLP_READOUT_CLT.evaluate(activation=activation, feature=0.5)
    assert target == pytest.approx(refined, rel=0, abs=1e-10)
    particles, seeds = 16384, 32
    tolerance = _shifted_tanh_gram_tolerance(particles, seeds, alpha=1e-6) + 1e-10
    grams, scaled_grams = [], []
    for seed in range(seeds):
        model = _shifted_tanh_witness(virtual=particles, seed=seed)
        op = model.graph.tensors["readout"].producer
        head = model.params["readout__0"].value.coef(-1).requires_grad_()
        values = _forward(model, torch.ones(1, 1, 1, dtype=DTYPE))
        output = values[("readout", 0)].value.coef(HALF_ORDER)
        response, = torch.autograd.grad(output.sum(), head)
        gram = response.square().sum() * weight_std(op, model.ctx) ** 2
        feature_gram = values[("activation2", 0)].value.coef(0).square().mean()
        torch.testing.assert_close(gram, feature_gram, rtol=2e-14, atol=2e-14)
        grams.append(float(gram))

        # An incorrect readout multiplier must fail this same population-covariance check.
        op.attrs["base_factor"] = 1.1
        scaled = _coefficient(model, torch.ones(1, 1, 1, dtype=DTYPE))
        scaled_response, = torch.autograd.grad(scaled.sum(), head)
        scaled_grams.append(float(scaled_response.square().sum()) * weight_std(op, model.ctx) ** 2)
    mean_gram = math.fsum(grams) / seeds
    scaled_mean = math.fsum(scaled_grams) / seeds
    assert abs(mean_gram - target) <= tolerance, (mean_gram, target, tolerance)
    assert abs(scaled_mean - target) > tolerance, (scaled_mean, target, tolerance)


@pytest.mark.parametrize("sigma, q0", [(1.0, 1.0), (1.5, 0.5)])
def test_layered_evaluators_match_the_linear_chain(sigma, q0):
    # Linear phi: P_l = q0 sigma^(2l), V_l = 2l P_l^2 (homEnergyVariance with g=1, kappa=2).
    for layer in range(4):
        kernel = q0 * sigma ** (2 * layer)
        energy = LAYERED_ENERGY_CLT.evaluate(activation=lambda z: z, layer=layer, q0=q0, sigma=sigma)
        assert energy["mean"] == pytest.approx(kernel, rel=1e-12)
        assert energy["variance"] == pytest.approx(2 * layer * kernel ** 2, rel=1e-12, abs=1e-12)
        # The square test reads ms(pre_(l+1)) = ms(post_(l+1)), the next layer's energy.
        square = LAYERED_PSEUDOLIPSCHITZ_CLT.evaluate(activation=lambda z: z, test=lambda z: z * z,
                                                      layer=layer, q0=q0, sigma=sigma)
        assert square["mean"] == pytest.approx(kernel * sigma ** 2, rel=1e-12)
        assert square["variance"] == pytest.approx(2 * (layer + 1) * (kernel * sigma ** 2) ** 2, rel=1e-12)


def test_layered_energy_evaluator_matches_he_relu():
    for layer in range(4):  # relu_he_energy_clt: 5l at scale sqrt(2).
        energy = LAYERED_ENERGY_CLT.evaluate(activation=lambda z: np.maximum(z, 0), layer=layer, sigma=math.sqrt(2))
        assert energy["mean"] == pytest.approx(1, rel=1e-12)
        assert energy["variance"] == pytest.approx(5 * layer, rel=1e-12, abs=1e-12)


def _executed_statistics(width, shifted_tanh, *cases):
    """Record `statistics(pre, post)` for each (input, seed count, statistics) case of the 3-layer SGD muP MLP.
    Inputs of the same extent run separately on one shipped initialization per seed. Seed 0 checks the Gaussian law,
    effective weight std 1/sqrt(fan_in), layer multiplication and activation on each input."""
    graph = Graph()
    hidden = graph.input("x", graph.dim("input"), encoding="dense")
    hidden_width = graph.dim("width", width=1)
    for k in (1, 2, 3):
        hidden = graph.linear(hidden, hidden_width, f"pre{k}")
        if shifted_tanh:
            hidden = graph.offset(graph.act(hidden, "tanh", f"tanh{k}"), f"post{k}", value=2)
    graph.loss(graph.linear(hidden, graph.dim("output"), "readout"))
    derivation = derive_for(graph, SGD)
    rules = parameterize(derivation, SGD)
    shape = Shape({"input": cases[0][0].shape[-1], "width": 1, "output": 1}, {"width": width}, {})
    samples = [[] for _ in cases]
    with torch.random.fork_rng(), torch.no_grad():
        for seed in range(max(seeds for _, seeds, _ in cases)):
            torch.manual_seed(seed)
            model = GraphModel(graph, derivation, rules, shape).to(DTYPE)
            for (x, seeds, statistics), sample in zip(cases, samples):
                if seed >= seeds:
                    continue
                _, recorded = model(None, record=True, inputs={"x": x})
                rows = len(x)
                pre = [None] + [recorded[f"pre{k}"][0].reshape(rows, -1) for k in (1, 2, 3)]
                post = [x.reshape(rows, -1)] + [recorded[f"post{k}"][0].reshape(rows, -1) if shifted_tanh else pre[k]
                                                for k in (1, 2, 3)]
                if seed == 0:
                    assert model.init_law is InitLaw.GAUSSIAN
                    for k in (1, 2, 3):
                        op = graph.tensors[f"pre{k}"].producer
                        assert model.weight_std(op) == pytest.approx(1 / math.sqrt(post[k - 1].shape[-1]), rel=1e-15)
                        torch.testing.assert_close(pre[k], post[k - 1] @ model.used_parameter(op, 0).T,
                                                   rtol=1e-14, atol=1e-14)
                        torch.testing.assert_close(post[k], 2 + pre[k].tanh() if shifted_tanh else pre[k],
                                                   rtol=1e-14, atol=1e-14)
                sample.append(statistics(pre, post))
    return samples


def _check_recursion(targets, controls, seeds, sample, covariances=(), alpha=1e-3):
    """Seed second moments of Y = sqrt(n)(statistic - limit mean) against the evaluators' readings (``targets``).

    Y is asymptotically N(0, V), so S mean(Y^2)/V ~ chi^2_S: two-sided quantiles, Bonferroni over all checks at
    total level alpha. ``covariances`` (a, b, c): the joint CLT's Cov(Y_a, Y_b) = c; mean(Y_a Y_b) is
    asymptotically normal with variance (V_a V_b + c^2)/S (Isserlis). ``controls`` (variance = fresh, i.e.
    no propagated term; zero covariance) must fall outside the band the truth passes, as the pre-sampling asserts
    already guarantee. ``sample()`` runs the seeds and is called only after the band and the controls are fixed.
    """
    from scipy.stats import chi2, norm
    tail = alpha / (2 * (len(targets) + len(covariances)))
    low, high = chi2.ppf(tail, seeds) / seeds, chi2.isf(tail, seeds) / seeds
    for key in controls:
        assert targets[key]["variance"] / targets[key]["fresh"] * low > high, (key, targets[key])
    cross = {}
    for a, b, target in covariances:
        va, vb = targets[a]["variance"], targets[b]["variance"]
        spread = norm.isf(tail) * math.sqrt((va * vb + target ** 2) / seeds)
        assert abs(target) > 2 * spread, (a, b, target, spread)
        cross[a, b] = target, spread
    samples = sample()
    second = {key: math.fsum(sample[key] ** 2 for sample in samples) / seeds for key in targets}
    report = {key: (second[key], reading["variance"], reading.get("fresh")) for key, reading in targets.items()}
    report["band"] = (low, high)
    for (a, b), (target, spread) in cross.items():
        measured = math.fsum(sample[a] * sample[b] for sample in samples) / seeds
        report[a, b] = measured, target, spread
        assert abs(measured - target) <= spread, report
        assert abs(measured) > spread, report
    for key, reading in targets.items():
        assert low <= second[key] / reading["variance"] <= high, report
    for key in controls:
        assert not low <= second[key] / targets[key]["fresh"] <= high, report


def test_engine_readout_init_exponent_is_the_claimed_second_moment_exponent():
    """READOUT_INIT_SECOND_MOMENT: E f^2 = E phi^2 / n (m = 1/n, unit-variance iid init); its exponent reading at
    n = width is the engine's readout width exponent."""
    _, derivation = _witness()
    (claimed,) = READOUT_INIT_SECOND_MOMENT.exponent(width=Mono.of(width=1))
    assert derivation.forward["readout"].get("width") == claimed.get("width") == HALF_ORDER


_LAYERED_WIDTH, _SINGLE_INPUT_SEEDS, _GRAM_SEEDS = 512, 10_000, 4_000
_UNIT_INPUT = ((1.0,),)
_ENERGY_TEST_T = 0.25


def _energy_statistics(pre, post):
    energy = {("energy", l): float(post[l].square().mean()) for l in (1, 2, 3)}
    cos = {("cos", l): float(torch.cos(_ENERGY_TEST_T * pre[l + 1]).mean()) for l in (1, 2)}
    return energy | cos


def _centered_statistics(samples, width, targets):
    return [{key: math.sqrt(width) * (value - targets[key]["mean"]) for key, value in sample.items()}
            for sample in samples]


def test_layered_clt_variances_match_the_executed_engine_mlp(scalar_input_cases):
    """Executed 2+tanh MLP against layered_energy_clt (l=1,2,3), layered_pseudolipschitz_clt (cos(t pre), hidden
    layers 2,3) and layered_joint_energy_statistic_clt's cross covariance d V_l (l=1,2). The variance control is on
    cos(t pre) only: the energy's propagated share d_(phi^2)^2 V is ~0.1% of V."""
    width, seeds = _LAYERED_WIDTH, _SINGLE_INPUT_SEEDS
    activation, test = (lambda z: 2 + np.tanh(z)), (lambda z: np.cos(_ENERGY_TEST_T * z))
    targets = {("energy", l): LAYERED_ENERGY_CLT.evaluate(activation=activation, layer=l) for l in (1, 2, 3)}
    targets |= {("cos", l): LAYERED_PSEUDOLIPSCHITZ_CLT.evaluate(activation=activation, test=test, layer=l)
                for l in (1, 2)}

    covariances = [(("energy", l), ("cos", l), targets["cos", l]["slope"] * targets["energy", l]["variance"])
                   for l in (1, 2)]
    _check_recursion(targets, [("cos", 1), ("cos", 2)], seeds,
                     lambda: _centered_statistics(_scalar_input_statistics(scalar_input_cases)[_UNIT_INPUT],
                                                  width, targets), covariances=covariances)


def test_layered_energy_variance_propagates_through_the_executed_linear_chain():
    """Identity activation: V_l = 2l (sigma = q0 = 1), propagation-dominated; the control V'_l = fresh = 2 must fail."""
    width, seeds = 512, 1000
    targets = {l: LAYERED_ENERGY_CLT.evaluate(activation=lambda z: z, layer=l) for l in (2, 3)}

    def statistics(pre, post):
        return {l: math.sqrt(width) * (float(post[l].square().mean()) - targets[l]["mean"]) for l in targets}

    x = torch.ones(1, 1, 1, dtype=DTYPE)
    _check_recursion(targets, list(targets), seeds, lambda: _executed_statistics(width, False, (x, seeds, statistics))[0])


def test_layered_gram_evaluator_matches_the_linear_chain():
    """Identity activation, sigma = 1: K_l = K_0 and V_l = l (K_ac K_bd + K_ad K_bc); u_0 u_1 reads the next Gram."""
    inputs = np.array([[1.0, 0.0], [0.6, 0.8]])
    kernel = inputs @ inputs.T / 2
    fresh = np.array([[kernel[a, c] * kernel[b, d] + kernel[a, d] * kernel[b, c]
                       for c, d in product(range(2), repeat=2)] for a, b in product(range(2), repeat=2)])
    for layer in range(4):
        reading = MLP_GRAM_STATISTIC_JOINT_CLT.evaluate(activation=lambda z: z, inputs=inputs, layer=layer,
                                                        tests=[lambda u: u[..., 0] * u[..., 1]])
        np.testing.assert_allclose(reading["kernel"], kernel, rtol=0, atol=1e-13)
        np.testing.assert_allclose(reading["variance"], layer * fresh, rtol=0, atol=1e-12)
        np.testing.assert_allclose(reading["covariance"][:4, 4], layer * fresh[:, 1], rtol=0, atol=1e-12)
        assert reading["covariance"][4, 4] == pytest.approx((layer + 1) * fresh[1, 1], rel=1e-12)



def test_layered_gram_evaluator_refuses_a_singular_kernel_with_propagated_variance():
    """Identical inputs keep every kernel singular. At the input layer V = 0 and no slope is needed; one layer up
    V != 0, the covariance-formula slope is undefined, and the evaluator must refuse rather than invert."""
    reading = MLP_GRAM_STATISTIC_JOINT_CLT.evaluate(activation=np.tanh, inputs=[[1.0], [1.0]], layer=0,
                                                    tests=[lambda u: u[..., 0]])
    assert not reading["covariance"][:4].any()
    with pytest.raises(ValueError, match="singular kernel"):
        MLP_GRAM_STATISTIC_JOINT_CLT.evaluate(activation=np.tanh, inputs=[[1.0], [1.0]], layer=1,
                                              tests=[lambda u: u[..., 0]])



def test_hessian_slope_evaluator_matches_the_duplicated_input_witness():
    """duplicated_mlp_gram_clt_witness: linear MLP on two identical inputs, Hessian slope; V(01, 01) = 2, then 4."""
    for layer, value in ((1, 2.0), (2, 4.0)):
        reading = MLP_GRAM_STATISTIC_JOINT_CLT_SMOOTH.evaluate(
            activation=lambda z: z, inputs=[[1.0], [1.0]], layer=layer, tests=[lambda u: u[..., 0] * u[..., 1]],
            derivatives=(np.ones_like, np.zeros_like),
            test_hessians=[lambda u: np.broadcast_to(np.array([[0.0, 1.0], [1.0, 0.0]]), u.shape[:-1] + (2, 2))])
        assert reading["variance"][1, 1] == pytest.approx(value, rel=1e-12)
    with pytest.raises(ValueError, match="both"):
        MLP_GRAM_STATISTIC_JOINT_CLT_SMOOTH.evaluate(activation=np.tanh, inputs=[[1.0]], layer=1,
                                                     tests=[lambda u: u[..., 0]], derivatives=_TANH_DERIVATIVES)


def test_netsor_evaluator_matches_the_linear_witness_and_refuses_a_dead_g_var():
    """linear_netsor_clt_witness: g_1 = W_1 g_0, test g_1^2: fresh 2, netsorCov 4; a dead instruction is refused."""
    layers = [lambda u: np.ones(u.shape[:-1]), lambda u: u[..., 0]]
    reading = NETSOR_CLT.evaluate(sigmas=[1.0, 1.0], layers=layers, tests=[lambda u: u[..., 1] ** 2])
    assert reading["fresh"][0, 0] == pytest.approx(2, rel=1e-12)
    assert reading["covariance"][0, 0] == pytest.approx(4, rel=1e-12)
    with pytest.raises(ValueError, match="positive limit variances"):
        NETSOR_CLT.evaluate(sigmas=[1.0, 0.0], layers=layers, tests=[lambda u: u[..., 1]])

_T = 0.5
_GRAM_TESTS = {  # (test, its Hessian) over the two inputs' preactivations
    "diff": (lambda u: np.cos(_T * (u[..., 0] - u[..., 1])),
             lambda u: -_T ** 2 * np.cos(_T * (u[..., 0] - u[..., 1]))[..., None, None] * np.array([[1, -1], [-1, 1]])),
    "sum": (lambda u: np.cos(_T * (u[..., 0] + u[..., 1]) / 2),
            lambda u: -(_T / 2) ** 2 * np.cos(_T * (u[..., 0] + u[..., 1]) / 2)[..., None, None] * np.ones((2, 2))),
}
_TANH_DERIVATIVES = (lambda z: 1 / np.cosh(z) ** 2, lambda z: -2 * np.tanh(z) / np.cosh(z) ** 2)
_GRAM_PAIRS = ((0, 0), (0, 1), (1, 1))


def _gram_statistics(pre, post, width, names):
    values = {}
    for l in (1, 2):
        gram = post[l] @ post[l].T / width
        values |= {("gram", l, a, b): float(gram[a, b]) for a, b in _GRAM_PAIRS}
        u = pre[l + 1].T.numpy()
        values |= {(name, l): float(_GRAM_TESTS[name][0](u).mean()) for name in names}
    return values


@pytest.fixture(scope="module")
def scalar_input_cases(request):
    # Share only cases selected for this run so the fast test does not execute the slow inputs on its own.
    cases = {}
    for item in request.session.items:
        if item.path != request.path:
            continue
        if item.obj is test_layered_clt_variances_match_the_executed_engine_mlp:
            cases[_UNIT_INPUT] = (_SINGLE_INPUT_SEEDS, ())
        elif item.obj is test_layered_gram_clt_matches_the_executed_engine_mlp_on_two_inputs:
            inputs, names = item.callspec.params["inputs"], item.callspec.params["names"]
            if len(inputs[0]) == 1:
                cases[tuple(map(tuple, inputs))] = (_GRAM_SEEDS, names)
    return tuple(cases.items())


@cache
def _scalar_input_statistics(cases):
    runs = []
    for inputs, (seeds, names) in cases:
        x = torch.tensor(inputs, dtype=DTYPE).unsqueeze(1)
        statistics = partial(_gram_statistics, width=_LAYERED_WIDTH, names=names) if names else _energy_statistics
        runs.append((x, seeds, statistics))
    readings = _executed_statistics(_LAYERED_WIDTH, True, *runs)
    return {inputs: reading for (inputs, _), reading in zip(cases, readings)}


@pytest.mark.slow
@pytest.mark.parametrize("claim, inputs, names, controls, cross_layers", [
    (MLP_GRAM_STATISTIC_JOINT_CLT, [[math.sqrt(2), 0.0], [0.6 * math.sqrt(2), 0.8 * math.sqrt(2)]],
     ("diff", "sum"), (("diff", 1), ("diff", 2)), (1, 2)),
    # k > d0: singular input Gram, positive definite kernels above it
    (MLP_GRAM_STATISTIC_JOINT_CLT_SMOOTH, [[1.0], [-1.5]], ("diff", "sum"), (("diff", 1), ("diff", 2)), (2,)),
    # repeated input: every kernel singular, V != 0 from layer 1 (only the Hessian slope is defined)
    (MLP_GRAM_STATISTIC_JOINT_CLT_SMOOTH, [[1.0], [1.0]], ("sum",), (("sum", 2),), (1, 2)),
])
def test_layered_gram_clt_matches_the_executed_engine_mlp_on_two_inputs(claim, inputs, names, controls, cross_layers,
                                                                      scalar_input_cases):
    """Two inputs through the executed 2+tanh MLP against the multi-input Gram CLT (l = 1, 2; the smooth claim with its
    Hessian slope): the Gram entries entering layers 2, 3, tests of the next preactivations whose variance has a large
    propagated share (the fresh-only ``controls`` must fail: cos(t(u_0 - u_1)), or cos(t(u_0 + u_1) / 2) for a repeated
    input, where u_0 = u_1), and the cross covariance (V Jᵀ) of the off-diagonal Gram entry with cos(t(u_0 + u_1) / 2)
    (the zero control must fail; checked where it is not ~0: for collinear inputs it is -0.005 at l = 1). The Gram
    entries have no control: their propagated share J V Jᵀ is ~0.1% for 2+tanh, as for the energy."""
    width, seeds = _LAYERED_WIDTH, _GRAM_SEEDS
    smooth = claim is MLP_GRAM_STATISTIC_JOINT_CLT_SMOOTH
    x = torch.tensor(inputs, dtype=DTYPE).unsqueeze(1)
    tests = [_GRAM_TESTS[name][0] for name in names]
    slopes = {"derivatives": _TANH_DERIVATIVES, "test_hessians": [_GRAM_TESTS[name][1] for name in names]}
    targets, covariances = {}, []
    for l in (1, 2):
        reading = claim.evaluate(activation=lambda z: 2 + np.tanh(z), inputs=inputs, layer=l, tests=tests,
                                 **(slopes if smooth else {}))
        joint = reading["covariance"]
        for a, b in _GRAM_PAIRS:
            targets["gram", l, a, b] = {"mean": reading["kernel"][a, b], "variance": joint[2 * a + b, 2 * a + b]}
        for i, name in enumerate(names):
            targets[name, l] = {"mean": reading["mean"][i], "variance": joint[4 + i, 4 + i],
                                "fresh": reading["fresh"][i, i]}
        if l in cross_layers:
            covariances.append((("gram", l, 0, 1), ("sum", l), joint[1, 4 + names.index("sum")]))

    def sample():
        if x.shape[-1] == 1:
            readings = _scalar_input_statistics(scalar_input_cases)[tuple(map(tuple, inputs))]
        else:
            statistics = partial(_gram_statistics, width=width, names=names)
            readings, = _executed_statistics(width, True, (x, seeds, statistics))
        return _centered_statistics(readings, width, targets)

    _check_recursion(targets, list(controls), seeds, sample, covariances=covariances)


def _executed_residual_statistics(width, seeds, statistics):
    """``statistics(g)`` per seed of the engine's two-block tanh residual stack h_l = h_(l-1) + W_l tanh(h_(l-1)),
    h_0 = g_0 = W_0 x (unit scalar input), as the G-vars g = (g_0, g_1, g_2), each seed its own shipped init. Seed 0
    checks the used-once NETSOR law: Gaussian init, std 1/sqrt(fan_in) (declared and drawn) and the executed
    g_l = W_l tanh(g_0 + ... ). g_0 = W_0 x has iid N(0, 1) coordinates, the law of the program's first G-var
    (sigma_0 = 1 times an n x n Gaussian matrix on the unit vector, scaled by 1/sqrt(n))."""
    graph = Graph()
    stream = graph.linear(graph.input("x", graph.dim("input"), encoding="dense"), graph.dim("width", width=1), "g0")
    hidden = graph.dims["width"]
    for l in (1, 2):
        stream = graph.add(stream, graph.linear(graph.act(stream, "tanh", f"act{l}"), hidden, f"g{l}"), f"h{l}")
    graph.loss(graph.linear(stream, graph.dim("output"), "readout"))
    derivation = derive_for(graph, SGD)
    rules = parameterize(derivation, SGD)
    shape = Shape({"input": 1, "width": 1, "output": 1}, {"width": width}, {})
    x = torch.ones(1, 1, 1, dtype=DTYPE)
    samples = []
    with torch.random.fork_rng(), torch.no_grad():
        for seed in range(seeds):
            torch.manual_seed(seed)
            model = GraphModel(graph, derivation, rules, shape).to(DTYPE)
            _, recorded = model(None, record=True, inputs={"x": x})
            g = torch.stack([recorded[f"g{l}"][0].flatten() for l in (0, 1, 2)], dim=-1)
            if seed == 0:
                assert model.init_law is InitLaw.GAUSSIAN
                for l in (1, 2):
                    op = graph.tensors[f"g{l}"].producer
                    assert model.weight_std(op) == pytest.approx(1 / math.sqrt(width), rel=1e-15)
                    assert float(model.used_parameter(op, 0).std()) * math.sqrt(width) == pytest.approx(1, abs=0.01)
                    torch.testing.assert_close(g[:, l], model.used_parameter(op, 0) @ g[:, :l].sum(-1).tanh(),
                                               rtol=1e-14, atol=1e-14)
                assert model.weight_std(graph.tensors["g0"].producer) == pytest.approx(1.0, rel=1e-15)
            samples.append(statistics(g))
    return samples


@pytest.mark.slow
def test_netsor_clt_matches_the_executed_residual_stack():
    """History statistics: the two-block tanh residual stack is the used-once NETSOR program with layers 1,
    tanh(g_0), tanh(g_0 + g_1). Against netsor_clt: cos(t h_1) and cos(t h_2), h_l = g_0 + ... + g_l, and their cross
    covariance (the zero control must fail). cos(t h_2)'s variance is 3x its top-level fresh part, the history term
    (that fresh-only control must fail); cos(t h_1) does not read g_2, so its top-level fresh part is 0 and it has no
    such control."""
    width, seeds, t = 512, 4000, 0.5
    tests = {"h1": lambda u: np.cos(t * (u[..., 0] + u[..., 1])), "h2": lambda u: np.cos(t * u.sum(-1))}
    reading = NETSOR_CLT.evaluate(sigmas=[1.0, 1.0, 1.0], tests=list(tests.values()),
                                  layers=[lambda u: np.ones(u.shape[:-1]), lambda u: np.tanh(u[..., 0]),
                                          lambda u: np.tanh(u[..., 0] + u[..., 1])])
    targets = {name: {"mean": reading["mean"][i], "variance": reading["covariance"][i, i]}
               for i, name in enumerate(tests)}
    targets["h2"]["fresh"] = reading["fresh"][1, 1]

    def statistics(g):
        return {"h1": math.sqrt(width) * (float(torch.cos(t * g[:, :2].sum(-1)).mean()) - targets["h1"]["mean"]),
                "h2": math.sqrt(width) * (float(torch.cos(t * g.sum(-1)).mean()) - targets["h2"]["mean"])}

    _check_recursion(targets, ["h2"], seeds, lambda: _executed_residual_statistics(width, seeds, statistics),
                     covariances=[("h1", "h2", reading["covariance"][0, 1])])
