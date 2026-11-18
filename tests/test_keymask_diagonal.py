"""A keymask hiding a self-contraction's coherent diagonal (`keymask.hidden_diagonal`, claims.KEYMASK_HIDDEN_DIAGONAL):
the mask's own-position fact executed, the visible scores' exponent derived and measured through the shipped path, and
keymask_restriction's attainment premise stated exactly where the structure does not derive it."""
import pytest
import torch

from tensor_engine import Graph
from tensor_engine.calculus import ADAM
from tensor_engine.graph import DENSE
from tensor_engine.primitives.keymask import Keymask, visible
from tensor_engine.solve import derive_for
from tensor_engine.validate import SMALL_SIZES, conformance, gate
from tests.models_coverage import self_masked_attention

BASE = {"vocab": 64, "feats": 16, "d": 32, "block": 1, "out": 8}
PREMISE = "mask (forward reads keymask_restriction)"


def _mask(mode: str, count=None):
    """A keymask op of ``mode`` on a self-contraction; ``count`` "dim": a window over a Dim growing with width."""
    g = Graph()
    d = g.dim("d", width=1)
    scores = g.contract(*[g.linear(g.input("x", g.dim("feats"), encoding=DENSE), d, "W")] * 2, over=d, name="scores")
    if count == "dim":
        count = g.dim("win", width=1)
    kw = {"block": g.dim("block")} if mode == "blocks" else {"count": count}
    return g.keymask(scores, "mask", mode, selector=scores if mode == "topk" else None, **kw).producer


@pytest.mark.parametrize("T", (1, 5, 12))
def test_own_position_is_what_the_mask_executes(T):
    """A window (fixed or Dim count) shows every query its own position, block causality hides it from every query, a
    top-k selection's diagonal depends on the selector's values (undeclared)."""
    for count in (1, 3):
        assert Keymask.own_position(_mask("window", count)) is True and visible("window", T, T, count).diagonal().all()
    assert Keymask.own_position(_mask("window", "dim")) is True
    assert Keymask.own_position(_mask("blocks")) is False
    assert not any(visible("blocks", T, T, block=r).diagonal().any() for r in (1, 2, 3))
    assert Keymask.own_position(_mask("topk", 1)) is None
    eye = torch.eye(T)
    assert visible("topk", T, T, 1, selector=eye).diagonal().all()
    if T > 1:
        assert not visible("topk", T, T, 1, selector=eye.roll(1, dims=1)).diagonal().any()


def _measured(mode: str, ids: bool, grown: bool, vocab: int = 64):
    checks = conformance(self_masked_attention(mode, ids, grown), ADAM, "width", ratios=(1, 2, 4, 8),
                         base=dict(BASE, vocab=vocab), seeds=3, gradient_scale="init")
    (check,) = [c for c in checks if c.quantity == "forward" and c.name == "mask"]
    return check


@pytest.mark.parametrize("mode, ids, grown, vocab, derived", [
    ("blocks", True, True, 64, -0.5),       # ids from a vocabulary growing with width: P^1/2 = n^-1/2
    ("window", True, True, 64, 0.0),     # the diagonal shown: the scores' scale
    ("blocks", True, False, 4, 0.0),     # a fixed vocabulary: P = Theta(1)
    ("blocks", False, False, 64, 0.0),   # a fixed-size dense input through a fresh map: P = Theta(1)
])
def test_visible_scores_of_a_self_contraction_are_derived_and_measured(mode, ids, grown, vocab, derived):
    """The masked scores' derived exponent, and the shipped GraphModel's slope (3 seeds) within the conformance
    allowance of it, two-sided."""
    check = _measured(mode, ids, grown, vocab)
    assert check.engine == pytest.approx(derived) and check.bound is None
    assert gate([check], SMALL_SIZES) == ([], [])


@pytest.mark.parametrize("mode, ids, grown, stated", [
    ("blocks", True, True, False),          # hidden diagonal, Gram derived: keymask_hidden_diagonal is read
    ("window", True, True, False),          # a fixed window shows the diagonal
    ("blocks", False, False, False),        # a fixed-size dense input: Gram derived
    ("blocks", False, True, True),          # a dense input growing with width: Gram underived
    ("topk", True, True, True),             # a top-k selection's diagonal is value dependent
])
def test_restriction_premise_is_stated_only_where_not_derived(mode, ids, grown, stated):
    d = derive_for(self_masked_attention(mode, ids, grown), ADAM)
    text = " ".join(s.statement for s in d.stated if s.name == "upper-only terms read attained")
    assert (PREMISE in text) == stated
