"""Attention traced along width and heads together, its per-head size width / heads a two-axis monomial
(`tests/frontend_cases_heads.py`)."""
import pytest

from tensor_engine import ADAM, derive_for, parameterize, trace
from tensor_engine.exponents import Mono, _groups, normal, without_axes
from tests.cached import cache
from tests.frontend_cases_heads import Fused, Plain, Scores, example
from tests.test_frontend_cases import COEFFICIENTS

WIDTH, HEADS, HEAD_DIM = (32, 64), (2, 4), (16, 32)
ATTENTION = [Scores, Fused]


def coefficients(build, axes):
    d = derive_for(trace(build, example, None, {"x": "BTF"}, axes=axes).graph, ADAM)
    return {(name, c): getattr(rule, c) for name, rule in parameterize(d, ADAM).items() for c in COEFFICIENTS}


@cache
def along(cls, axes):
    """``cls``'s coefficients along ``axes`` of width, heads (each at its base size where not an axis)."""
    sizes = {"width": WIDTH, "heads": HEADS}
    return coefficients(lambda **grown: cls(**{"width": WIDTH[0], "heads": HEADS[0], **grown}),
                        {axis: sizes[axis] for axis in axes})


@cache
def per_head(cls):
    """``cls``'s coefficients along head_dim and heads, its width their product."""
    return coefficients(lambda head_dim, heads: cls(head_dim * heads, heads), {"head_dim": HEAD_DIM, "heads": HEADS})


def in_head_coordinates(scale):
    """width = head_dim heads: width^a heads^b is head_dim^a heads^(a + b)."""
    if not hasattr(scale, "at"):
        return scale
    return normal(tuple(tuple(Mono.of(head_dim=m.get("width"), heads=m.get("width") + m.get("heads")) for m in g)
                        for g in _groups(scale)))


def differing(cls):
    """The (parameter, coefficient) cells whose (width, heads) value is not the (head_dim, heads) one."""
    theirs = per_head(cls)
    return {cell: (str(mine), str(theirs[cell])) for cell, mine in along(cls, ("width", "heads")).items()
            if in_head_coordinates(mine) != theirs[cell]}


@pytest.mark.parametrize("cls", ATTENTION)
@pytest.mark.parametrize("axis, other", [("width", "heads"), ("heads", "width")])
def test_width_and_heads_together_give_each_axis_its_own_derivation(cls, axis, other):
    """Along one axis at the other's base size, the joint rules are that axis's alone."""
    joint = {cell: without_axes(scale, other) if hasattr(scale, "at") else scale
             for cell, scale in along(cls, ("width", "heads")).items()}
    assert joint == along(cls, (axis,))


def test_the_change_of_coordinates_holds_without_attention():
    assert differing(Plain) == {}


@pytest.mark.xfail(strict=True, reason="the rules are solved on every ray of the given axes; along heads at a fixed "
                   "width head_dim falls below 1, a ray the (head_dim, heads) axes do not have")
@pytest.mark.parametrize("cls", ATTENTION)
def test_attention_rules_do_not_depend_on_the_coordinates(cls):
    assert differing(cls) == {}
