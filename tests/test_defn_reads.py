"""What the terms (`Primitive.defn`) derive that no proof covers: the sums a term names are its `accumulations`', and
the read encoder at the boundary between term labels and core witnesses."""
from collections import Counter

import pytest

from tensor_engine import derive
from tensor_engine.defn import accumulate, contractions, counts, diff, pointwise, term
from tensor_engine.exponents import ONE
from tensor_engine.primitives import of
from tensor_engine.primitives.base import Primitive, gradient_formed
from tests.derivation_grid import GRAPHS


def named_sums(op, defn: term.Defn, formed, trained: bool, graph) -> tuple[dict, Counter, int]:
    """What the term names, read apart from `accumulate.sites` (which the base `sum_rule` itself walks): the primitive's
    forward sums by name and length, the lengths of the cotangent contractions (`accumulate.gradients`; a broadcast
    operand's is its copies' length, on an op of several inputs only) and the number of weight gradients, whose length
    `weight_gradient` derives from the uses."""
    grads = [g for g in accumulate.gradients(defn, formed, trained) if not g.peer or len(op.inputs) > 1]
    lengths = Counter(pointwise.copies(op, graph, g.over) if g.peer else g.length for g in grads if g.port is not None)
    weights = sum(g.port is None for g in grads)
    if weights:
        # Before the weight sum over uses, its adjoint can contract other axes (e.g. entries of a stack).
        adjoints = diff.adjoint(defn)
        shared = {t for i, adj in adjoints.items() if i is not None and formed(i) for t in term.walk(adj)}
        for t in term.walk(adjoints[None]):
            if isinstance(t, diff.Differential) and t not in shared and (over := contractions.summed(t)):
                if all(l.sort not in (term.BATCH, term.POSITION) for l in over):
                    lengths[counts.length(t)] += 1
    return {s.what: s.length for s in of(op).forward_sums(op)}, lengths, weights


# Its accumulations refuse it: P_eff exceeds the graph's declared uses (`weight_gradient`).
UNDECLARED_USES = {"deep_modern_tied_pos"}
# A fold's gradient sums are its own `sum_rule`'s, which its term (`fold.writes`) does not name: they are not yet
# derived from the term (open), which would remove this exclusion.
FOLDS = {"residual"}


@pytest.mark.parametrize("graph", sorted(GRAPHS))
def test_term_names_the_sum_rule_sums(graph):
    """A hand-written `sum_rule` declares the sums its term names (`named_sums`): forward sums by name and length,
    gradients on live paths and of broadcast operands by length. Kinds on the base rule walk the same sites, so only
    overriding kinds are compared."""
    d = derive(GRAPHS[graph]())
    ops = [op for op in d.graph.ops if of(op).defn(op) is not None]
    if graph in UNDECLARED_USES:
        with pytest.raises(ValueError, match="declare the graph's uses"):
            [of(op).accumulations(op, d) for op in ops]
        return
    for op in ops:
        p = of(op)
        if type(p).sum_rule is Primitive.sum_rule or op.kind in FOLDS:
            continue
        trained = op.param is not None and op.param.trainable
        forward, lengths, weights = named_sums(op, p.defn(op), lambda i: gradient_formed(op, d, i), trained, d.graph)
        declared = p.accumulations(op, d)
        backward = Counter(a.length for a in declared if not a.forward)
        assert {a.what: a.length for a in declared if a.forward} == forward, f"{graph} {op.output.name}"
        assert not lengths - backward and sum((backward - lengths).values()) == weights, f"{graph} {op.output.name}"


def test_some_kind_overrides_the_sum_rule():
    """The comparison above covers kinds with their own `sum_rule`."""
    assert any(type(of(op)).sum_rule is not Primitive.sum_rule
               for op in derive(GRAPHS["mlp2_relu"]()).graph.ops if of(op).defn(op) is not None)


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


def _crops(monkeypatch, parts: dict):
    """One input axis cut by sibling ops, each reading its window (a fraction range of the axis, rounded) as ``parts``
    says: the ops' tensors and the crops' reads alone (their terms stand in a linear's)."""
    from tensor_engine import Graph
    from tensor_engine.defn.reads import reads
    from tensor_engine.graph import DENSE
    from tensor_engine.primitives import PRIMITIVES
    g = Graph()
    d, h = g.dim("d", width=1), g.dim("h", width=1)
    x = g.input("x", d, encoding=DENSE)
    outs = {name: g.linear(x, h, name) for name in parts}
    src, win = term.feature(d), term.feature(h)

    def crop(op):
        a, b = parts[op.output.name]
        lo, hi = ("mul", -1, ("round", src, a)), ("add", ("round", src, b), ("mul", -1, src))
        ix = term.Aff(src, win, None, lo, hi, 1, 1, 1)
        return term.Defn(term.move((term.B, term.P, win), ix, term.Input((term.B, term.P, src), 0)))
    monkeypatch.setitem(vars(PRIMITIVES["linear"]), "defn", crop)
    alone = {name: reads(t.producer, crop(t.producer)).index_map.inputs for name, t in outs.items()}
    return outs, alone


def test_sibling_crops_that_tile_their_axis_read_exact_windows(monkeypatch):
    """One crop of an axis of unknown extent reads no window (unsure); crops tiling the axis are equal widths, so each
    reads the fraction of the axis it takes (the core checks the cover)."""
    from fractions import Fraction

    from tensor_engine.defn.reads import with_siblings
    half = (Fraction(0), Fraction(1, 2)), (Fraction(1, 2), Fraction(1))
    outs, alone = _crops(monkeypatch, {"low": half[0], "high": half[1]})
    tensors = list(outs.values())
    assert all(m.unsure for maps in alone.values() for m in maps)
    for name, window in zip(outs, half):
        (found,) = with_siblings(outs[name].producer, tensors, alone[name])
        assert not found.unsure and [f[0] for f in found.features] == ["take"]
        assert found.features[0][-2:] == window


def test_sibling_crops_that_leave_a_gap_or_overlap_read_no_window(monkeypatch):
    from fractions import Fraction

    from tensor_engine.defn.reads import with_siblings
    for parts in ({"low": (Fraction(0), Fraction(1, 2)), "high": (Fraction(1, 2), Fraction(3, 4))},
                  {"low": (Fraction(0), Fraction(1, 2)), "high": (Fraction(1, 4), Fraction(1))}):
        outs, alone = _crops(monkeypatch, parts)
        (found,) = with_siblings(outs["low"].producer, list(outs.values()), alone["low"])
        assert found.unsure and not found.features, parts


def test_a_row_analysis_never_clears_a_blind_unsure_read():
    """A top-k's cut leaves the value read unsure for a reason no row demand (`demand_sound`) speaks to: a masked row's
    lag keeps it unsure (`Map.blind`)."""
    from tensor_engine.index_maps import _demand, _Rows
    term, f = _labels()
    x = term.Input((term.B, term.P, f), 0)
    m, = _probe(term.co("mul", x, term.Sel(x.labels, x, term.P, 1)), x).index_map.inputs
    assert m.unsure and m.blind
    demanded, _, _ = _demand(m, "mask", _Rows(), _Rows("masked", "live", "3"), ("1",))
    assert demanded.unsure and demanded.lag == 0


@pytest.mark.parametrize("shift, lag, keys", [("stopped max", 1, "prefix"), ("max", 0, "prefix"),
                                               ("sum", 0, "top")])
def test_a_causal_row_lags_only_past_a_shift_that_reads_no_position(shift, lag, keys):
    """exp(z - c) / sum_k exp(z - c) over causal scores z, c constant along keys: a stopped row max keeps position 0
    unread (lag 1); an unstopped one reads row 0's score (lag 0, keys still the causal prefix); a sum of the input over
    positions and keys reads position 0 and every key from every row (`keyReading_lag`)."""
    term, f = _labels()
    k = term.Label("k", term.KEY)
    x = term.Input((term.B, term.P, k), 0)
    z = term.Co(x.labels, "where", (term.Pred((term.P, k), ("<=", k, term.P)), x, term.Const((), float("-inf"))))
    c = {"stopped max": term.Stop(term.red("max", (k,), z)), "max": term.red("max", (k,), z),
         "sum": term.red("sum", (term.P, k), x)}[shift]
    e = term.co("exp", term.co("sub", z, c))
    m = _probe(term.co("div", e, term.red("sum", (k,), e)), x).index_map.inputs[0]
    assert (m.lag, m.keys) == (lag, keys)


@pytest.mark.parametrize("shift", ["sum over positions", "plus the row max", "two differences", "second input"])
def test_logits_a_key_row_does_not_recognise_leave_its_keys_unknown(shift):
    """exp(z - c) / sum_k exp(z - c) over causal scores z with c varying along the keys (or two such differences, or a
    second input's sum): neither a key set nor a lag is claimed for any input read, and no row demand clears the read
    (`keyRow_reads`, `keyReading_varies`)."""
    from tensor_engine.index_maps import _demand, _Rows
    term, f = _labels()
    k = term.Label("k", term.KEY)
    x, y = term.Input((term.B, term.P, k), 0), term.Input((term.B, term.P, k), 1)
    z = term.Co(x.labels, "where", (term.Pred((term.P, k), ("<=", k, term.P)), x, term.Const((), float("-inf"))))
    a = {"sum over positions": term.co("sub", z, term.red("sum", (term.P,), x)),
         "plus the row max": term.co("sub", z, term.co("add", x, term.red("max", (k,), x))),
         "two differences": term.co("sub", term.co("sub", z, term.red("sum", (term.P,), x)),
                                    term.red("sum", (term.P,), x)),
         "second input": term.co("sub", z, term.red("sum", (term.P,), y))}[shift]
    e = term.co("exp", a)
    reads = _probe(term.co("div", e, term.red("sum", (k,), e)), x, y).index_map.inputs
    for m in reads[:2 if shift == "second input" else 1]:
        assert (m.keys, m.lag, m.unsure, m.blind) == ("top", 0, True, True)
        demanded, _, _ = _demand(m, "mask", _Rows(), _Rows("masked", "live", "3"), ("1",))
        assert demanded.unsure
