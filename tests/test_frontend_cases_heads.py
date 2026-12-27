"""Models traced along width and heads together, their per-head size width / heads a two-axis monomial, against the
same models traced along head_dim and heads (`tests/frontend_cases_heads.py`)."""
import pytest

from tensor_engine import ADAM, derive_for, parameterize, trace
from tensor_engine.assumptions import HEAD_AVERAGED_SCORES
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono, _groups, normal, without_axes
from tensor_engine.solve import EXCHANGE_MIDPOINT
from tests.cached import cache
from tests.frontend_cases_heads import Fused, Grouped, Scores, example
from tests.test_frontend_cases import COEFFICIENTS

WIDTH, HEADS, HEAD_DIM = (32, 64), (2, 4), (16, 32)
ATTENTION = [Fused]
MODELS = [*ATTENTION, Grouped]      # Grouped: heads change the graph without attention


def derivation(build, axes):
    return derive_for(trace(build, example, None, {"x": "BTF"}, axes=axes).graph, ADAM)


def coefficients(d):
    return {(name, c): getattr(rule, c) for name, rule in parameterize(d, ADAM).items() for c in COEFFICIENTS}


@cache
def along_derivation(cls, axes):
    """``cls``'s derivation along ``axes`` of width, heads (each at its base size where not an axis)."""
    sizes = {"width": WIDTH, "heads": HEADS}
    return derivation(lambda **grown: cls(**{"width": WIDTH[0], "heads": HEADS[0], **grown}),
                      {axis: sizes[axis] for axis in axes})


@cache
def per_head_derivation(cls):
    """``cls``'s derivation along head_dim and heads, its width their product."""
    return derivation(lambda head_dim, heads: cls(head_dim * heads, heads), {"head_dim": HEAD_DIM, "heads": HEADS})


@cache
def along(cls, axes):
    return coefficients(along_derivation(cls, axes))


@cache
def per_head(cls):
    return coefficients(per_head_derivation(cls))


def in_head_coordinates(scale):
    """width = head_dim heads: width^a heads^b is head_dim^a heads^(a + b)."""
    if not hasattr(scale, "at"):
        return scale
    return normal(tuple(tuple(Mono.of(head_dim=m.get("width"), heads=m.get("width") + m.get("heads")) for m in g)
                        for g in _groups(scale)))


def exponent(scale, rates):
    return scale.at(rates) if hasattr(scale, "at") else scale


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("axis, other", [("width", "heads"), ("heads", "width")])
def test_width_and_heads_together_give_each_axis_its_own_derivation(cls, axis, other):
    """Along one axis at the other's base size, the joint rules are that axis's alone."""
    joint = {cell: without_axes(scale, other) if hasattr(scale, "at") else scale
             for cell, scale in along(cls, ("width", "heads")).items()}
    assert joint == along(cls, (axis,))


@pytest.mark.parametrize("cls", MODELS)
def test_the_rules_carry_heads(cls):
    """Heads change each model's rules beyond its width, so the agreements below are not vacuous."""
    rules = along(cls, ("width", "heads")).values()
    assert any(hasattr(scale, "at") and without_axes(scale, "heads") != scale for scale in rules)


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("heads", [0, 1])
def test_the_coordinates_agree_on_the_shared_rays(cls, heads):
    """Along width at rate 1 and heads at ``heads`` (head_dim at 1 - heads), the generators of the cone where head_dim
    does not shrink (0: heads fixed, 1: head_dim fixed), the (width, heads) and (head_dim, heads) rules agree."""
    mine, theirs = along(cls, ("width", "heads")), per_head(cls)
    assert ({cell: exponent(scale, {"width": 1, "heads": heads}) for cell, scale in mine.items()}
            == {cell: exponent(scale, {"head_dim": 1 - heads, "heads": heads}) for cell, scale in theirs.items()})


@pytest.mark.parametrize("cls", MODELS)
def test_the_rules_agree_under_the_change_of_coordinates(cls):
    """The (width, heads) rules read in head coordinates, on the cone where head_dim does not shrink, are the
    (head_dim, heads) ones."""
    mine = {cell: in_head_coordinates(scale) for cell, scale in along(cls, ("width", "heads")).items()}
    assert mine == per_head(cls)


@pytest.mark.parametrize("cls", ATTENTION)
def test_head_averaged_scores_are_stated_in_both_coordinates(cls):
    """Heads grow at a fixed head_dim on a ray of either trace, though along no axis of the (width, heads) one."""
    assert HEAD_AVERAGED_SCORES in along_derivation(cls, ("width", "heads")).stated
    assert HEAD_AVERAGED_SCORES in per_head_derivation(cls).stated


def test_a_midpoint_of_inits_solved_on_joint_rays_is_refused():
    """Hand-split q and k trade exactly and are taken at the mean of their per-axis rules. Along width and heads their
    inits are solved on joint rays (head_dim = width / heads crosses the axes), where the mean's heads exponent
    followed the coordinates; along width alone, or along head_dim and heads, the mean is their rule."""
    with pytest.raises(DerivationError, match=r"^joint-ray midpoint not derived: k\.weight, q\.weight trade exactly "
                                              r"and are taken at the mean of their per-axis rules, but along "
                                              r"\(heads, width\) a size grows on one axis and shrinks on another"):
        along_derivation(Scores, ("width", "heads"))
    for d in (along_derivation(Scores, ("width",)), per_head_derivation(Scores)):
        assert EXCHANGE_MIDPOINT in {stated.name for stated in d.stated}
    assert not along_derivation(Scores, ("heads",)).unresolved
