"""Fresh Gaussian readouts: exact contractions, evaluator readings and the executed MLP.

For the two-layer linear witness the CLT coefficient is N^-1/2 sum_i U_i v_i. Its
variance is one and its fourth moment is 3 + 6/N; this finite-particle excess
kurtosis vanishes with N. Polynomial moments use exact-degree quadrature. The layered and Gram CLT claims are
Lean-proved and read by no engine rule, so they have no Monte Carlo test of the executed MLP.
"""
from fractions import Fraction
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
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.series import Origin, Series
from tests.cached import cache


DTYPE = torch.float64
HALF_ORDER = Fraction(-1, 2)
pytestmark = pytest.mark.usefixtures("one_thread")


@cache
def _linear_witness():
    graph = Graph()
    fixed = graph.dim("input")
    width = graph.dim("width", width=1)
    out = graph.dim("output")
    hidden = graph.linear(graph.input("x", fixed, encoding="dense"), width, "hidden")
    graph.loss(graph.linear(hidden, out, "readout"))
    derivation = derive_for(graph, SGD)
    return graph, derivation, parameterize(derivation, SGD)


def _witness(*, inputs=1, outputs=1, base_width=1, virtual=1, fluctuations=True):
    graph, derivation, rules = _linear_witness()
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


def test_engine_readout_init_exponent_is_the_claimed_second_moment_exponent():
    """READOUT_INIT_SECOND_MOMENT: E f^2 = E phi^2 / n (m = 1/n, unit-variance iid init); its exponent reading at
    n = width is the engine's readout width exponent."""
    _, derivation = _witness()
    (claimed,) = READOUT_INIT_SECOND_MOMENT.exponent(width=Mono.of(width=1))
    assert derivation.forward["readout"].get("width") == claimed.get("width") == HALF_ORDER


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

_TANH_DERIVATIVES = (lambda z: 1 / np.cosh(z) ** 2, lambda z: -2 * np.tanh(z) / np.cosh(z) ** 2)
