"""A traced constant gain's base value (`primitives.base.declared_base`): the input's times the constant's size, none
at a zero constant, so a norm behind a small constant gain reads its floor-bound branch."""
import pytest

from tensor_engine import Graph
from tensor_engine.primitives.base import EXACT, declared_base, floor_bound


def _gained(constant, kind):
    """input -> a gain (or an eps-free RMSNorm's gain) traced at ``constant`` -> RMSNorm(eps 1e-6)."""
    g = Graph()
    g.init_laws["s"], g.init_constants["s"] = "const", constant
    x = g.input("x", g.dim("d", base_size=8), encoding="dense")
    y = g.gain(x, "s", x.dims) if kind == "gain" else g.norm(x, "s", eps=0)
    return g, y, g.norm(y, "n", eps=1e-6)


@pytest.mark.parametrize("kind", ("gain", "norm"))
@pytest.mark.parametrize("constant", (1.0, 0.5, -0.5, 1e-4))
def test_a_constant_gain_scales_the_base_value(kind, constant):
    g, y, _ = _gained(constant, kind)
    base = declared_base(y, g)
    assert (base.value, base.side) == (abs(constant), EXACT)


@pytest.mark.parametrize("kind", ("gain", "norm"))
def test_a_zero_constant_gain_has_no_base_value(kind):
    g, y, _ = _gained(0.0, kind)
    assert declared_base(y, g) is None


@pytest.mark.parametrize("kind", ("gain", "norm"))
@pytest.mark.parametrize("constant, bound", ((1.0, False), (1e-2, False), (1e-4, True)))
def test_a_norm_behind_a_small_constant_gain_is_floor_bound(kind, constant, bound):
    """Moment constant^2 against eps 1e-6: 1e-8 lies below it, 1e-4 above."""
    _, _, z = _gained(constant, kind)
    assert floor_bound(z.producer) is bound
