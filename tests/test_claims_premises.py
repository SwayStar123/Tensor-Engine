"""The sum, product and normalisation claims' domain restrictions at their actual reads."""
import pytest

from tensor_engine import ADAM, Graph, derive_for, measurable, verification
from tensor_engine.assumptions import (BALANCED_ROW_ENERGY, EXP_CHANGE_MOMENTS, FLIP_JUMP_BOUNDS, INDEPENDENT_FACTORS,
                                       NONZERO_NORM_ROWS, ORTHOGONAL_ADDENDS)
from tensor_engine.defn.mask import probability
from tensor_engine.score_clip import ScoreClip
from tensor_engine.primitives.route import moe_block
from tests.test_update_norms import BALANCED, counted, mlp


def _read(build):
    g = Graph()
    x = g.input("x", g.dim("in"), "dense")
    h = g.dim("hidden", width=1)
    a = g.linear(x, h, "A")
    g.loss(g.linear(build(g, x, a, h), g.dim("out"), "R"))
    return derive_for(g, ADAM)


def test_product_selects_the_law_at_the_actual_coupling():
    from tensor_engine.claims import MONOMIAL_EXPONENT
    from tensor_engine.certificate import _premise_lines
    # A shared source now uses joint bounds instead of assuming independence.
    shared = _read(lambda g, x, a, h: g.mul(a, g.linear(x, h, "B"), "product"))
    assert "mul_forward" in verification.verified(shared).uncredited
    assert "monomial_exponent" in verification.verified(shared).uncredited
    assert INDEPENDENT_FACTORS not in shared.stated
    assert set(MONOMIAL_EXPONENT.rests) <= set(shared.op_stated["product"])
    lines = set(_premise_lines(shared))
    for premise in MONOMIAL_EXPONENT.rests:
        assert f"stated {premise.name.replace(' ', '%20')} product" in lines
    # Fixed position ids, unlike x, add no common random input to the two projections.
    apart = _read(lambda g, x, a, h: g.mul(a, g.linear(g.input("p", x.dims, "position_index"), h, "B"), "product"))
    assert any(d.name == INDEPENDENT_FACTORS.name and d.outcome == "derived" for d in apart.decided)
    assert "mul_forward" in apart.claims_read
    assert "mul_forward" not in verification.verified(apart).uncredited
    assert INDEPENDENT_FACTORS not in apart.stated


def test_cross_moment_needs_a_centred_summand():
    from tensor_engine.assumptions import INIT_SUM_SEPARATION, SUM_SEPARATION
    # Equal summands are not orthogonal. Their sum only needs a non-cancellation bound.
    same = _read(lambda g, x, a, h: g.add(a, a, "same"))
    assert ORTHOGONAL_ADDENDS not in same.stated
    assert INIT_SUM_SEPARATION in same.op_stated["same"]
    centred = _read(lambda g, x, a, h: g.add(a, g.linear(x, h, "B")))
    assert any(d.name == ORTHOGONAL_ADDENDS.name and d.outcome == "derived" for d in centred.decided)
    assert ORTHOGONAL_ADDENDS not in centred.stated
    # Orthogonal at init does not imply noncancellation of the two trained changes.
    assert INIT_SUM_SEPARATION not in centred.stated and SUM_SEPARATION in centred.stated
    assert ORTHOGONAL_ADDENDS in _read(lambda g, x, a, h: g.offset(g.act(a, "relu"), "y", 1.)).stated
    assert ORTHOGONAL_ADDENDS not in _read(lambda g, x, a, h: g.offset(a, "y", 1.)).stated
    assert ORTHOGONAL_ADDENDS not in _read(lambda g, x, a, h: g.bias(a, "y", zero_init=False)).stated


@pytest.mark.parametrize("kind", ["rms", "layer", "l2"])
def test_nonzero_rows_only_without_a_floor(kind):
    for eps in (0., 1e-12):
        d = _read(lambda g, x, a, h: g.norm(a, "normalised", kind=kind, eps=eps))
        assert (NONZERO_NORM_ROWS in d.stated) == (eps == 0)
        assert (measurable.analyse(d.graph).moments.get("normalised") == NONZERO_NORM_ROWS.name) == (eps > 0)


def test_change_and_update_premises_reach_the_derivation():
    assert EXP_CHANGE_MOMENTS in _read(lambda g, x, a, h: g.act(a, "exp")).stated
    assert FLIP_JUMP_BOUNDS in derive_for(moe_block(), ADAM).stated
    assert BALANCED_ROW_ENERGY in derive_for(counted(mlp()), BALANCED).stated


def test_scaled_dropout_refuses_a_keep_probability_rounded_to_zero():
    assert 0 < probability(.5, 2.**26) < 1
    with pytest.raises(ValueError, match="positive keep probability"):
        probability(.5, 2.**27)


def test_score_clip_requires_a_positive_threshold():
    from types import SimpleNamespace
    model = SimpleNamespace(graph=Graph(), track=set())
    assert ScoreClip(model, tau=.125).tau == .125
    for tau in (-1., 0.):
        with pytest.raises(ValueError, match="positive"):
            ScoreClip(model, tau=tau)
