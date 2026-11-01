"""Fresh Gaussian readouts: exact contractions and Monte Carlo covariance convergence.

For the two-layer linear witness the CLT coefficient is N^-1/2 sum_i U_i v_i. Its
variance is one and its fourth moment is 3 + 6/N; this finite-particle excess
kurtosis vanishes with N. Polynomial moments use exact-degree quadrature. The
nonlinear shifted-tanh witness checks the claim's covariance against the shipped
calculator's seed-averaged Gram using an analytical concentration bound.
"""
from fractions import Fraction
from itertools import product
import math

import numpy as np
import pytest
import torch

from tensor_engine import SGD, Graph, derive_for, parameterize
from tensor_engine.claims import INIT_MLP_READOUT_CLT
from tensor_engine.primitives.base import weight_std
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.series import Origin, Series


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
        if kwargs.get("generator") is model.gen:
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
