"""`tp.compare` reads the engine's exponent as what it claims at that step: "bound" rows only where the init forward is
refused, and a refused alignment keeps its reason in the note."""
from tensor_engine.objectives import CROSS_ENTROPY
from fractions import Fraction

import pytest

from tensor_engine import SGD, Graph, Mono, derive_for
from tensor_engine.tp.compare import Row, _bound_rows, init_bounds

pytestmark = pytest.mark.on_change("tensor_engine/tp/", "tensor_engine/onset.py")


W_H1_INIT = {"W_h1": Mono.of(width=Fraction(-1))}


def bias_mlp() -> Graph:
    """x -> W_in -> relu -> W_h1 -> + b_h1 (zero init) -> relu -> W_out."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu", name="h0")
    h = g.act(g.bias(g.linear(h, n, "W_h1"), "b_h1", zero_init=True), "relu", name="h1")
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    return g


def test_where_the_init_forward_is_refused_a_bounded_row_is_open():
    """Without an init forward (`onset.init_forward` refused) a row below `Derivation.forward`'s upper bound is "bound";
    one outside `init_bounds`, or larger, stays real."""
    d = derive_for(bias_mlp(), SGD, init=W_H1_INIT)
    assert init_bounds(d) == {"b_h1", "h1", "W_out"}
    rows = [Row("forward", name, 0, Fraction(0), Fraction(-1), 1.0, verdict, kind="real")
            for name, verdict in (("h1", "TP smaller"), ("h0", "TP smaller"), ("W_out", "TP LARGER"))]
    assert [r.kind for r in _bound_rows(rows, d, "refused")] == ["bound", "real", "real"]


def test_a_refused_alignment_keeps_its_reason_in_the_rows_note():
    """`tp.compare` notes a row resting on the trained alignment with the orders' own statement: a refused one's
    message (`Stated.refused_by`) stays in the note."""
    from types import SimpleNamespace
    from tensor_engine.onset import TRAINED_ALIGNMENT
    from tensor_engine.tp.compare import ALIGNMENT_NOTE, _alignment_note
    refused = TRAINED_ALIGNMENT.refused_by(ValueError("the scale cap"))
    assert _alignment_note(SimpleNamespace(stated=(refused,))) == (
        f"{ALIGNMENT_NOTE} (Read so because an evaluation was refused: ValueError: the scale cap)")
    assert _alignment_note(SimpleNamespace(stated=(TRAINED_ALIGNMENT,))) == ALIGNMENT_NOTE
    with pytest.raises(ValueError, match=f"do not state '{TRAINED_ALIGNMENT.name}'"):      # never a silent plain note
        _alignment_note(SimpleNamespace(stated=()))
