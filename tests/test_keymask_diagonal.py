"""A keymask hiding a self-contraction's coherent diagonal (`keymask.hidden_diagonal`, claims.KEYMASK_HIDDEN_DIAGONAL):
the mask's own-position fact executed, the visible scores' exponent derived and measured through the shipped path, and
the restriction's attained reading gated exactly where the structure does not derive it."""
from dataclasses import replace

import pytest
import torch

from tensor_engine import Graph, Mono
from tensor_engine.calculus import ADAM
from tensor_engine.claims.attainment import InitStructure, Key, attains_table, gated
from tensor_engine.graph import DENSE
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.onset import zero_at_init
from tensor_engine.primitives.keymask import Keymask, hidden_diagonal, shows_every_row, visible
from tensor_engine.provenance import GRAM_ACROSS_POSITIONS
from tensor_engine.solve import derive_for
from tensor_engine.validate import SEQ, SMALL_SIZES, conformance, fired, gate
from tests.lean_runner import requires_lean
from tests.models_coverage import kept_axis_self_attention, self_masked_attention

BASE = {"vocab": 64, "feats": 4, "d": 32, "block": 1, "out": 8}
RESTRICTION = Key("keymask", "forward", "keymask_restriction", 0, "x0")


def _mask(mode: str, count=None):
    """A keymask op of ``mode`` on a self-contraction; ``count`` "dim": a window over a Dim growing with width."""
    g = Graph()
    d = g.dim("d", width=1)
    scores = g.contract(*[g.linear(g.input("x", g.dim("feats"), encoding=DENSE), d, "W")] * 2, over=d, name="scores")
    if count == "dim":
        count = g.dim("win", width=1)
    kw = {"block": g.dim("block")} if mode == "blocks" else {"count": count}
    return g.keymask(scores, "mask", mode, selector=scores if mode == "topk" else None, **kw).producer


def test_a_window_is_read_to_show_every_row_a_key_only_when_it_shows_the_diagonal():
    """An empty window (count 0) shows its rows no key, so `shows_every_row` must not claim them shown."""
    assert shows_every_row(_mask("window", 1)) and visible("window", 4, 4, 1).any(1).all()
    assert not shows_every_row(_mask("window", 0)) and not visible("window", 4, 4, 0).any()


@pytest.mark.parametrize("T", (1, 5, 12))
def test_own_position_is_what_the_mask_executes(T):
    """A window (fixed or Dim count) shows every query its own position, an empty one none, block causality hides it
    from every query, a top-k selection's diagonal depends on the selector's values (undeclared)."""
    for count in (1, 3):
        assert Keymask.own_position(_mask("window", count)) is True and visible("window", T, T, count).diagonal().all()
    assert Keymask.own_position(_mask("window", "dim")) is True
    assert Keymask.own_position(_mask("window", 0)) is None and not visible("window", T, T, 0).diagonal().any()
    assert Keymask.own_position(_mask("blocks")) is False
    assert not any(visible("blocks", T, T, block=r).diagonal().any() for r in (1, 2, 3))
    assert Keymask.own_position(_mask("topk", 1)) is None
    eye = torch.eye(T)
    assert visible("topk", T, T, 1, selector=eye).diagonal().all()
    if T > 1:
        assert not visible("topk", T, T, 1, selector=eye.roll(1, dims=1)).diagonal().any()




@pytest.mark.parametrize("mode, ids, grown, vocab, competing", [
    ("blocks", True, True, 64, 0.0),     # ids from a vocabulary growing with width (competing: the diagonal's, x)
    ("window", True, True, 64, -0.5),    # the diagonal shown
    ("blocks", True, False, 4, -0.5),    # a fixed vocabulary: ids collide with a fixed chance
    ("blocks", False, False, 64, -0.5),  # a fixed-size dense input (4 features) through a fresh map
])
def test_visible_scores_of_a_self_contraction_are_derived_and_measured(mode, ids, grown, vocab, competing):
    """The shipped GraphModel's slope (3 seeds) is within the conformance allowance of the masked scores' derived
    exponent, and the competing reading (the other of x and x - 1/2) fires against the same measurement."""
    checks = conformance(self_masked_attention(mode, ids, grown), ADAM, "width", ratios=(1, 2, 4, 8),
                         base=dict(BASE, vocab=vocab), seeds=3, gradient_scale="init")
    (check,) = [c for c in checks if c.quantity == "forward" and c.name == "mask"]
    assert check.bound is None
    assert gate([check], SMALL_SIZES) == ([], [])
    assert fired([replace(check, engine=competing)], SMALL_SIZES)


def _shifted_window() -> Graph:
    """A window of 4 keys on h against h shifted by 5 positions: init-coherent pairs, but at k = q - 5, never shown."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("tokens", g.dim("vocab", width=1)), d, "W_in")
    k = g.slice(h, (d,), "k", position_index=(1, [(j + 5) % SEQ for j in range(SEQ)]))
    m = g.keymask(g.contract(h, k, over=d, name="scores"), "mask", "window", count=4)
    g.loss(g.linear(g.attend(g.sink_softmax(m, "probs"), h, "att"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def test_a_window_off_the_coherent_pairs_is_not_attained():
    """keymask_restriction's attained reading (the visible scores at the scores' derived scale) fires against the
    shifted window's executed slope (8 seeds): the premise `test_premises_are_stated_only_where_not_derived` states
    there is needed, not derivable."""
    checks = conformance(_shifted_window(), ADAM, "width", ratios=(1, 2, 4, 8), base={"vocab": 64, "d": 32, "out": 8},
                         seeds=8, gradient_scale="init")
    (mask, scores) = ([c for c in checks if c.quantity == "forward" and c.name == n] for n in ("mask", "scores"))
    assert fired([replace(mask[0], engine=scores[0].engine)], SMALL_SIZES)


def _mixed_chain(second: str = "blocks") -> Graph:
    """A self-contraction of an operand mixing positions (an average over a window of 2), masked by block causality
    then ``second`` (block causality, or a window), or by a window alone ("window")."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("tokens", g.dim("vocab", width=1)), d, "W_in")
    inner = g.contract(g.linear(h, d, "W_q"), g.linear(h, d, "W_k"), over=d, name="inner")
    a = g.attend(g.softmax(g.keymask(inner, "win", "window", count=2), "p0", mask="none"), h, "mixed")
    scores = g.contract(a, a, over=d, name="scores")
    if second == "window":
        m = g.keymask(scores, "mask", "window", count=4)
    else:
        m = g.keymask(g.keymask(scores, "mask0", "blocks", block=g.dim("b1")), "mask", "blocks", block=g.dim("b2"))
    g.loss(g.linear(g.attend(g.sink_softmax(m, "probs"), h, "att"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def _hidden_twice(second: str) -> Graph:
    """Block causality on a self-contraction of a lookup, then ``second``: block causality (the diagonal hidden
    earlier, every row past the first blocks keeps a key) or a window of one key (it shows only k = q, hidden)."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("tokens", g.dim("vocab", width=1)), d, "W_in")
    hidden = g.keymask(g.contract(h, h, over=d, name="scores"), "mask0", "blocks", block=g.dim("block"))
    m = (g.keymask(hidden, "mask", "window", count=1) if second == "window"
         else g.keymask(hidden, "mask", "blocks", block=g.dim("block2")))
    g.loss(g.linear(g.attend(g.sink_softmax(m, "probs"), h, "att"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def _growing_window() -> Graph:
    """A window over a count growing with width, on positions growing with it: the diagonal averaged down."""
    g = Graph(seq=Mono.of(width=1))
    d = g.dim("d", width=1)
    h = g.linear(g.input("tokens", g.dim("vocab", width=1)), d, "W_in")
    m = g.keymask(g.contract(h, h, over=d, name="scores"), "mask", "window", count=g.dim("win", width=1))
    g.loss(g.linear(g.attend(g.sink_softmax(m, "probs"), h, "att"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def _position_ids() -> Graph:
    """Position-index ids: no collisions, so P is its 1/d floor."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("pos", g.dim("vocab"), encoding="position_index"), d, "W_in")
    m = g.keymask(g.contract(h, h, over=d, name="scores"), "mask", "blocks", block=g.dim("block"))
    g.loss(g.linear(g.attend(g.sink_softmax(m, "probs"), h, "att"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def _dense_twice() -> Graph:
    """Two block masks on a self-contraction of a dense input growing with width (its Gram underived)."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("feats", width=1), encoding=DENSE), d, "W_in")
    hidden = g.keymask(g.contract(h, h, over=d, name="scores"), "mask0", "blocks", block=g.dim("block"))
    m = g.keymask(hidden, "mask", "blocks", block=g.dim("block2"))
    g.loss(g.linear(g.attend(g.sink_softmax(m, "probs"), h, "att"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def _softcapped() -> Graph:
    """Scores through a tanh (an op declaring no carry) before the mask: no contraction is certified behind it."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("tokens", g.dim("vocab", width=1)), d, "W_in")
    capped = g.act(g.contract(h, h, over=d, name="scores"), "tanh", name="capped")
    m = g.keymask(capped, "mask", "blocks", block=g.dim("block"))
    g.loss(g.linear(g.attend(g.sink_softmax(m, "probs"), h, "att"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def _held() -> Graph:
    """Block causality on contract(h, stop_gradient(h)): one tensor's values at both sides (`overlap.through`)."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("tokens", g.dim("vocab", width=1)), d, "W_in")
    m = g.keymask(g.contract(h, g.stop_gradient(h), over=d, name="scores"), "mask", "blocks", block=g.dim("block"))
    g.loss(g.linear(g.attend(g.sink_softmax(m, "probs"), h, "att"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def _projected() -> Graph:
    """Block causality on distinct projections W_q h, W_k h of one stream: entries alike, the scores' scale."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("tokens", g.dim("vocab", width=1)), d, "W_in")
    scores = g.contract(g.linear(h, d, "W_q"), g.linear(h, d, "W_k"), over=d, name="scores")
    m = g.keymask(scores, "mask", "blocks", block=g.dim("block"))
    g.loss(g.linear(g.attend(g.sink_softmax(m, "probs"), h, "att"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("make, restricted", [
    (lambda: self_masked_attention("blocks"), ()),                  # hidden diagonal, Gram derived, collisions set P
    (lambda: self_masked_attention("window"), ()),                  # a fixed window shows the diagonal
    (lambda: self_masked_attention("blocks", False, False), ()),    # a fixed-size dense input: Gram derived
    (lambda: self_masked_attention("blocks", False, True), ("mask",)),  # a dense input growing: Gram underived
    (lambda: self_masked_attention("topk"), ("mask",)),             # a top-k selection's diagonal is value dependent
    (_growing_window, ("mask",)),                                   # a growing window averages the diagonal down
    (_mixed_chain, ("mask0", "mask")),                              # a position-mixing operand, hidden earlier
    (lambda: _mixed_chain("window"), ()),                           # its coherent diagonal shown: any operand
    (lambda: _hidden_twice("blocks"), ()),                          # a diagonal hidden earlier
    (lambda: _hidden_twice("window"), ("mask",)),                   # no key provably visible
    (_dense_twice, ("mask0", "mask")),                              # hidden earlier, the first read underived
    (_softcapped, ("mask",)),                                       # an undeclared op between scores and mask
    (_position_ids, ()),                                            # P's 1/d floor: distinct rows of an i.i.d. table
    (_projected, ()),                                               # entries alike
    (_shifted_window, ("mask",)),                                   # coherent pairs off k = q
    (_held, ()),                                                    # a self-contraction past a stop_gradient
    (kept_axis_self_attention, ("mask",)),                          # a contracted coordinate the map keeps
])
def test_the_restriction_is_attained_only_where_derived(make, restricted):
    """keymask_restriction's forward, where the rule reads it (no hidden diagonal), reads attained
    (`positivity.STRUCTURAL`, "visible scores kept") at exactly the keymasks outside ``restricted``, where the
    structure derives the visible scale; the hidden-diagonal reading is a lower bound wherever it is read."""
    g = make()
    d = derive_for(g, ADAM)
    init = InitStructure(d.graph, *zero_at_init(d.graph), d.assumptions)
    masks = [op for op in d.graph.ops if op.kind == "keymask" and hidden_diagonal(op) is None]
    assert {op.output.name for op in masks} >= set(restricted)
    table = attains_table()
    upper = {op.output.name for op in masks if gated(RESTRICTION, table[RESTRICTION], lambda: init.met(op))[0]
             == "upper_only"}
    assert upper == set(restricted)
    assert table[RESTRICTION._replace(source="keymask_hidden_diagonal")][0] == "lower"


@pytest.mark.parametrize("mode, ids, stated", [("blocks", True, True), ("blocks", False, True), ("window", True, False)])
def test_a_hidden_diagonal_states_its_maps_law_and_gram(mode, ids, stated):
    """The hidden diagonal's P (`overlap.gram`: a dense input's Gram Theta(1), which orthogonal positions break; a
    lookup's ids at an i.i.d. table, which an orthogonal init breaks) rests on `GRAM_ACROSS_POSITIONS`, stated where
    the mask hides the diagonal; a window hiding none states nothing of it."""
    d = derive_for(self_masked_attention(mode, ids, grown=ids), ADAM)
    assert (GRAM_ACROSS_POSITIONS in d.stated) == stated


@requires_lean
def test_hidden_diagonal_is_encoded_and_the_lean_rule_uses_it():
    """The protocol carries `hidden_diagonal` and the Lean rule reads it: Python and Lean agree on both branches, and a
    query with the field dropped disagrees."""
    from tensor_engine import Assumptions, rules
    from .rulecheck_differential_shared import _call, _mismatches
    queries = {}
    for mode, field, expected in (("blocks", "width:-1/2", Mono.of(width="-1/2")), ("window", "_", Mono())):
        op = self_masked_attention(mode).tensors["mask"].producer
        query, answer = _call({"forward": rules.forward}, "forward", op, [Mono()], [], None, None, None, None,
                              Assumptions(), "shared")
        assert f" hidden_diagonal={field} " in query and answer == ((expected,), (), ())
        queries[query] = answer
    assert _mismatches(queries) == []
    dropped = {q.replace("hidden_diagonal=width:-1/2", "hidden_diagonal=_"): a for q, a in queries.items()
               if "hidden_diagonal=width" in q}
    assert dropped and _mismatches(dropped)


def test_topk_reads_every_candidate_without_differentiating_the_selector():
    from tensor_engine.primitives.keymask import keymask

    g = Graph()
    d = g.dim("d", base_size=1)
    x = g.input("x", d, encoding="dense")
    grid = g.contract(x, x, d, "scores")
    joined = g.keymask(grid, "topk", "topk", count=1, selector=grid).producer
    read = Keymask().index_map(joined).inputs[1]
    assert read.kind == "identity" and read.keys == "all" and read.detached

    scores = torch.zeros(1, 1, 3, requires_grad=True)
    for candidate in range(3):
        values = torch.zeros_like(scores)
        values[..., candidate] = 1.
        selector = values.requires_grad_()
        masked = keymask(scores, "topk", count=1, selector=selector)
        grad, selector_grad = torch.autograd.grad(masked.sum(), (scores, selector), allow_unused=True)
        expected = torch.zeros_like(scores)
        expected[..., candidate] = 1.
        torch.testing.assert_close(grad, expected)
        assert selector_grad is None
