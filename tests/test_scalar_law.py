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


def _mlp(fused: bool) -> Graph:
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("width", width=1), "W1")
    g.loss(g.linear(g.mul(h, g.step(h, "positive", "gate"), "act") if fused else g.act(h, "relu", name="act"),
                    g.dim("classes"), "W2"), MSE)
    return g


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
def test_h_times_its_own_step_is_relu_fused_into_one_region(optimizer):
    """h * 1[h > 0] reads both operands from h: fused into one region of h (its gate absorbed), its constants are
    relu's to the region's tolerance (without the fusion: refused as correlated operands)."""
    base = {"width": 64, "in": 32, "classes": 8}
    data = DataLaw(gaussian_target_rms=1.0)
    fused, registered = (predict(_mlp(f), optimizer, base, {}, 2, 1, data=data) for f in (True, False))
    for key, p in registered.params.items():
        for name in ("gain", "step_fro"):
            assert getattr(fused.params[key], name) == pytest.approx(getattr(p, name), rel=TOLERANCE), (key, name)
    assert fused.function_space()["rms"] == pytest.approx(registered.function_space()["rms"], rel=TOLERANCE)


def test_without_the_core_a_region_is_refused(monkeypatch):
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(FirstStepRefused, match=core.UNAVAILABLE.name):
        Region(RELU, 1.0)
