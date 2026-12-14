"""What the terms (`Primitive.defn`) derive that no proof covers: the sums a term names are its `accumulations`', and
the read encoder at the boundary between term labels and core witnesses."""
import pytest

from tensor_engine import derive
from tensor_engine.defn import accumulate, pointwise
from tensor_engine.exponents import ONE
from tensor_engine.primitives import of
from tensor_engine.primitives.base import gradient_formed
from tests.derivation_grid import GRAPHS

# Its accumulations refuse it: P_eff exceeds the graph's declared uses (`weight_gradient`).
UNDECLARED_USES = {"deep_modern_tied_pos"}


@pytest.mark.parametrize("graph", sorted(GRAPHS))
def test_term_names_the_sum_rule_sums(graph):
    """A hand-written `sum_rule` declares as many sums as its term names: forward sums, gradients on live paths and
    the gradients of broadcast operands."""
    d = derive(GRAPHS[graph]())
    ops = [op for op in d.graph.ops if of(op).defn(op) is not None]
    if graph in UNDECLARED_USES:
        with pytest.raises(ValueError, match="declare the graph's uses"):
            [of(op).accumulations(op, d) for op in ops]
        return
    for op in ops:
        p, defn = of(op), of(op).defn(op)
        forward, backward = accumulate.sites(p, op, d, defn, gradient_formed)
        broadcast = [i for i in pointwise.broadcasts(defn) if len(op.inputs) > 1 and gradient_formed(op, d, i)]
        named = len(forward) + len(list(backward)) + len(broadcast)
        assert len(p.accumulations(op, d)) == named, f"{graph} {op.output.name}"


def _probe(out, *inputs):
    """An op of these input terms' feature dims and ``out``'s, read through the core."""
    from types import SimpleNamespace

    from tensor_engine.defn.reads import reads
    from tensor_engine.defn.term import Defn
    dims = lambda t: tuple(lab.dim for lab in t.labels if lab.dim is not None)
    op = SimpleNamespace(kind="probe", attrs={},
                         inputs=[SimpleNamespace(dims=dims(x), producer=None, physical_layout=None) for x in inputs],
                         output=SimpleNamespace(dims=dims(out), physical_layout=None))
    return reads(op, Defn(out, None))


def _labels():
    from tensor_engine.defn import term
    from tensor_engine.graph import Graph
    return term, term.feature(Graph().dim("f"))


def test_a_state_that_does_not_accumulate_reads_no_certain_prefix():
    """out_t = S_t = x_{t-1}: a delay, not every earlier position."""
    term, f = _labels()
    x = term.Input((term.B, term.P, f), 0)
    delay = term.recurrence((x,), (term.B, f), (term.B, term.P, f), ONE, lambda s, sx: (sx, s), "memory")
    assert _probe(delay, x).index_map.inputs[0].positions == "top"


def test_a_state_the_output_never_reads_reads_no_certain_prefix():
    term, f = _labels()
    x, y = term.Input((term.B, term.P, f), 0), term.Input((term.B, term.P, f), 1)
    dead = term.recurrence((x, y), (term.B, f), (term.B, term.P, f), ONE,
                           lambda s, sx, sy: (term.co("add", s, sx), sy), "memory")
    assert _probe(dead, x, y).index_map.inputs[0].positions == "top"


def test_nested_recurrences_lag_by_the_innermost_annihilation_only():
    """R1_t = x_t R1_{t-1} + y_t, R2_t = R1_t R2_{t-1} + z_t: x_0 is never read, x_1 is."""
    term, f = _labels()
    x, y, z = (term.Input((term.B, term.P, f), i) for i in range(3))

    def step(s, a, b):
        nxt = term.co("add", term.co("mul", a, s), b)
        return nxt, nxt
    inner = term.recurrence((x, y), (term.B, f), (term.B, term.P, f), ONE, step, "memory")
    outer = term.recurrence((inner, z), (term.B, f), (term.B, term.P, f), ONE, step, "memory")
    assert _probe(outer, x, y, z).index_map.inputs[0].lag == 1


def test_a_top_k_over_positions_reads_every_position():
    term, f = _labels()
    x = term.Input((term.B, term.P, f), 0)
    r = _probe(term.co("mul", x, term.Sel(x.labels, x, term.P, 1)), x)
    assert r.index_map.inputs[0].positions == "across" and r.index_map.rows is None


@pytest.mark.parametrize("covers", [True, False])
def test_only_unit_stride_windows_cover_their_input(covers):
    term, f = _labels()
    x = term.Input((term.B, term.P, f), 0)
    ix = term.Aff(term.P, term.P, stride=1 if covers else 2)
    positions = _probe(term.move(x.labels, ix, x), x).index_map.inputs[0].positions
    assert positions == (("window", True) if covers else "top")


def test_a_second_position_label_read_whole_is_no_identity():
    term, f = _labels()
    p1 = term.Label("p1", term.POSITION)
    x = term.Input((term.B, term.P, p1, f), 0)
    r = _probe(term.co("add", x, term.red("sum", (p1,), x)), x)
    assert r.index_map.inputs[0].positions == "top" and r.local_along(None, f.dim, 0) is not True


def test_a_constant_over_positions_is_a_fixed_table():
    term, f = _labels()
    x = term.Input((term.B, term.P, f), 0)
    assert _probe(term.co("add", x, term.Const((term.P, f), lambda ctx: [[1.], [2.]])), x).index_map.rows is None


def test_a_key_read_whole_and_kept_is_not_consumed():
    term, f = _labels()
    k = term.Label("k", term.KEY)
    x = term.Input((term.B, term.P, k, f), 0)
    r = _probe(term.co("div", x, term.red("sum", (k,), x)), x)
    assert r.index_map.inputs[0].keys == "all" and r.key_consumed == ()
