"""A scalar region's first-step law (`scalar_law.Region`): its correlation maps by the core's Mehler enclosure of its own
program (`gauss_quad.hermite_coefficients` of a `scalar_law.Scalar`), the fusion of entrywise ops of one tensor into
one region (`step_constants._fused`) and the refusal without the core."""
import math

import pytest

from tensor_engine import ADAM, SGD, Graph, core
from tensor_engine.assumptions import DataLaw
from tensor_engine.defn import term
from tensor_engine.errors import FirstStepRefused
from tensor_engine.objectives import MSE
from tensor_engine.scalar_law import TOLERANCE, Region
from tests.step_constants_cases import predict

X = term.Input((), 0)
INDICATOR = term.Co((), "positive", (X,))
RELU = term.Co((), "mul", (X, INDICATOR))


def _indicator(rho):        # E 1[x > 0] 1[y > 0] / E 1[x > 0]
    return 0.5 + math.asin(rho) / math.pi


def _relu(rho):             # the arc-cosine kernel over E relu(x)^2
    return (math.sqrt(1 - rho * rho) + rho * (math.pi - math.acos(rho))) / math.pi


@pytest.mark.parametrize("rho", [-0.5, 0.5])
def test_a_regions_correlation_maps_are_the_closed_forms(rho):
    """A jump (the indicator's value, relu's slope) and a kink (relu's value), their Parseval tails stopping at M_0
    through the jump."""
    relu = Region(RELU, 1.3)
    for got, want in ((Region(INDICATOR, 1.3).corr()(rho), _indicator(rho)), (relu.corr()(rho), _relu(rho)),
                      (relu.corr(derivative=True)(rho), _indicator(rho))):
        assert got == pytest.approx(want, rel=TOLERANCE)


def _gated(g, h):           # h 1[h > 0]
    return g.mul(h, g.step(h, "positive", "gate"), "act")


def _regated(g, h):         # (1[h > 0] h) 1[h > 0]: an absorbed product, the source its second operand
    gate = g.step(h, "positive", "gate")
    return g.mul(g.mul(gate, h, "relu"), gate, "act")


def _mlp(act) -> Graph:
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("width", width=1), "W1")
    g.loss(g.linear(act(g, h), g.dim("classes"), "W2"), MSE)
    return g


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
@pytest.mark.parametrize("act", [_gated, _regated], ids=lambda f: f.__name__)
def test_relu_spelled_through_its_own_step_is_fused_into_one_region(optimizer, act):
    """Ops reading h through correlated operands are fused into one region of h (intermediates absorbed, the gradient
    routed to h): relu's constants to the region's tolerance (without the fusion: refused as correlated operands)."""
    base = {"width": 64, "in": 32, "classes": 8}
    data = DataLaw(gaussian_target_rms=1.0)
    registered = predict(_mlp(lambda g, h: g.act(h, "relu", name="act")), optimizer, base, {},
                         2, 1, data=data)
    fused = predict(_mlp(act), optimizer, base, {}, 2, 1, data=data)
    for key, p in registered.params.items():
        for name in ("gain", "step_fro"):
            assert getattr(fused.params[key], name) == pytest.approx(getattr(p, name), rel=TOLERANCE), (key, name)
    assert fused.function_space()["rms"] == pytest.approx(registered.function_space()["rms"], rel=TOLERANCE)


def test_without_the_core_a_region_is_refused(monkeypatch):
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(FirstStepRefused, match=core.UNAVAILABLE.name):
        Region(RELU, 1.0)


def test_a_step_of_a_computed_value_is_refused():
    """Its threshold may carry an atom (1[relu(x) > 0] is 0 on half the line), which the indicator 1/2 (1 + sign) misreads."""
    with pytest.raises(FirstStepRefused, match="step leaf positive of a computed value"):
        Region(term.Co((), "positive", (RELU,)), 1.0).rms


def test_a_product_with_a_relu_never_reads_its_zero_mass_as_none():
    """relu(h) tanh(h) is 0 on half the line: fused into one region of h, its zero mass is the region's certified
    P(phi = 0); the core's enclosure of a registered relu's zero set is too wide to certify it, so it is refused (not read
    as no zeros, which would count every row active)."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("width", width=1), "W1")
    g.loss(g.linear(g.mul(g.act(h, "relu", name="r"), g.act(h, "tanh", name="t"), "act"), g.dim("classes"), "W2"), MSE)
    with pytest.raises(FirstStepRefused, match="scalar region's moment 4"):
        predict(g, ADAM, {"width": 64, "in": 16, "classes": 8}, {}, 1, 1, data=DataLaw(gaussian_target_rms=1.0))


def test_without_the_core_a_term_that_is_no_region_is_left_to_other_readers(monkeypatch):
    from tensor_engine.defn import laws
    from tensor_engine.defn.linear_step import _region
    monkeypatch.setattr(core, "_LIB", None)
    product = term.Co((), "mul", (X, term.Input((), 1)))
    assert _region(product, {}, None, [None, None], None) is None
    assert laws._region(product, None, None) is None
