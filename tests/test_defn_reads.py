"""The stage-1 gate: the read hooks and forward sums a primitive's term derives (`defn.reads`, `defn.counts`) against
the hand-written hooks they replaced, frozen in tests/golden/shipped_hooks.txt, on every op of the six kinds in the
derivation grid and `defn_corpus`. Equal, except where the term reads finer than the conservative hook did
(`REFINED`) or the hook claimed a read the op does not make (`CORRECTED`). And the sums its term names are its
`sum_rule`'s."""
import ast
from pathlib import Path

import pytest

from tensor_engine import derive
from tensor_engine.defn import counts, term
from tensor_engine.exponents import ONE
from tensor_engine.primitives import of
from tensor_engine.primitives.base import gradient_formed
from tests.defn_corpus import corpus, graph
from tests.derivation_grid import GRAPHS

SHIPPED = Path(__file__).parent / "golden" / "shipped_hooks.txt"
KINDS = ("act", "attend", "delta_rule", "linear", "norm", "route")
CORPUS = {f"grid/{name}": make for name, make in GRAPHS.items()} | {
    name: lambda make=make: graph(make) for name, (make, _, _) in corpus(KINDS).items()}
# Where the shipped hook said less: a shared dim read at its own coordinate (`Map.passes`) that it did not claim, a
# locality it left undetermined (None); each field lists the values the derivation may supply. Each derived value is
# the term's reading (`Core/Term.lean`). A norm's statistic is dense along what it reduces, so it may only be non-local.
REFINED = {"attend": {"passes": {True}, "local": {True, False}}, "route": {"passes": {True}},
           "delta_rule": {"passes": {True}, "local": {True, False}}, "norm": {"passes": {True}, "local": {False}}}
# Where the shipped hook claimed a read the op does not make: a convolution's windows read some of an image's further
# position axes (`Map.keys`), not certainly all; a strided one's windows need not cover its input (`linear.covers`).
CORRECTED = {("linear", "maps"): lambda op, shipped, derived: [
    (("top",) if "stride" in op.attrs.get("spatial", {}) else m[:1]) + ("top",) + m[2:]
    if m[0] == "('window', True)" and m[1] == "all" else m for m in shipped] == derived,
             # Design gap, sound but coarser: the mode lattice has no uncovered window, so a strided one reads top and
             # leaves every dim's locality undetermined.
             ("linear", "local"): lambda op, shipped, derived: "stride" in op.attrs.get("spatial", {}) and derived == [
                 [(d, None) for d, _ in dims] for dims in shipped]}


def _links(op) -> list:
    """`axis_links` as its equivalence classes (the groups' union), sorted: the grouping a hook lists them in is free."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for group in of(op).axis_links(op):
        for a, b in zip(group, group[1:]):
            parent[find(tuple(a))] = find(tuple(b))
        for a in group:
            find(tuple(a))
    classes = {}
    for x in parent:
        classes.setdefault(find(x), []).append(x)
    return sorted(sorted(c) for c in classes.values() if len(c) > 1)


def hooks(op) -> dict:
    p = of(op)
    m = p.index_map(op)
    dims = list(dict.fromkeys([d for x in op.inputs for d in x.dims] + list(op.output.dims)))
    return {"rows": m.rows,
            "maps": [(str(x.positions), x.keys, x.detached, x.lag, x.unsure, x.features) for x in m.inputs],
            "passes": [x.passes for x in m.inputs],
            "local": [[(d.name, p.local_along(op, d, i)) for d in dims] for i in range(len(op.inputs))],
            "links": _links(op), "key_consumed": sorted(p.key_consumed(op)),
            "forward_sums": sorted((s.what, str(s.length), s.bounded) for s in p.forward_sums(op))}


def dump() -> str:
    return "".join(f"{name}\t{op.output.name}\t{op.kind}\t{hooks(op)!r}\n"
                   for name, make in CORPUS.items() for op in make().ops if op.kind in KINDS)


def _shipped() -> dict:
    rows = (line.split("\t") for line in SHIPPED.read_text().splitlines())
    return {(graph, out): (kind, ast.literal_eval(fields)) for graph, out, kind, fields in rows}


def _refines(kind: str, field: str, shipped, derived) -> bool:
    allowed = REFINED.get(kind, {}).get(field)
    if allowed is None:
        return False
    if field == "passes":
        return all(s == d or (not s and d in allowed) for s, d in zip(shipped, derived, strict=True))
    return all(sd == dd and (s == d or (s is None and d in allowed)) for si, di in zip(shipped, derived, strict=True)
               for (sd, s), (dd, d) in zip(si, di, strict=True))


@pytest.mark.parametrize("name", sorted(CORPUS))
def test_derived_hooks_equal_shipped(name):
    shipped = {out: v for (g, out), v in _shipped().items() if g == name}
    ops = [op for op in CORPUS[name]().ops if op.kind in KINDS]
    assert sorted(op.output.name for op in ops) == sorted(shipped)
    for op in ops:
        kind, frozen = shipped[op.output.name]
        assert kind == op.kind
        derived = hooks(op)
        for field, value in derived.items():
            corrected = CORRECTED.get((kind, field))
            assert (value == frozen[field] or _refines(kind, field, frozen[field], value)
                    or corrected is not None and corrected(op, frozen[field], value)), (
                f"{name} {op.output.name} ({kind}) {field}: shipped {frozen[field]}, derived {value}")


def sum_names(defn: term.Defn, formed, trained: bool) -> frozenset[tuple[str, bool]]:
    """`Primitive.sum_rule`'s structure: the sums its term names, each with whether it is a forward one; a gradient's
    only where it reaches an input whose gradient is formed (``formed(index)``) or a trained parameter."""
    nodes = term.walk(defn.out)
    live = {}
    reaches = _live(live, formed, trained)
    for t in nodes:         # a recurrence's slots: its operands', its state any operand's
        if isinstance(t, term.Rec):
            live |= {id(s): reaches(a) for s, a in zip(t.at, t.args)}
            live[id(t.state)] = any(map(reaches, t.args))
    names = {(s.what, True) for s in counts.forward_sums(defn)}
    for t in nodes:
        if isinstance(t, term.Rec):
            names |= {(t.grad, False)} if t.grad and any(map(reaches, t.args)) else set()
        else:
            names |= {(g, False) for a, g in zip(t.operands, getattr(t, "grads", ())) if g and reaches(a)}
    return frozenset(names)


def _live(live: dict, formed, trained: bool):
    def reaches(t: term.Term) -> bool:
        if id(t) not in live:
            live[id(t)] = (formed(t.index) if isinstance(t, term.Input) else trained if isinstance(t, term.Param)
                           else any(map(reaches, t.operands)))
        return live[id(t)]
    return reaches


# Its accumulations refuse it: P_eff exceeds the graph's declared uses (`weight_gradient`).
UNDECLARED_USES = {"deep_modern_tied_pos"}


@pytest.mark.parametrize("graph", sorted(GRAPHS))
def test_term_names_the_sum_rule_sums(graph):
    d = derive(GRAPHS[graph]())
    ops = [op for op in d.graph.ops if op.kind in KINDS]
    if graph in UNDECLARED_USES:
        with pytest.raises(ValueError, match="declare the graph's uses"):
            [of(op).accumulations(op, d) for op in ops]
        return
    for op in ops:
        p = of(op)
        trained = op.param is not None and op.param.trainable
        named = sum_names(p.defn(op), lambda i: gradient_formed(op, d, i), trained)
        assert {(a.what, a.forward) for a in p.accumulations(op, d)} == named, f"{graph} {op.output.name}"


# ----- reads the core must not under-state (each a term the statement review built against `Core/Term.lean`) --------
def _probe(out, *inputs):
    """An op of these input terms' feature dims and ``out``'s, read through the core."""
    from types import SimpleNamespace

    from tensor_engine.defn.reads import reads
    from tensor_engine.defn.term import Defn
    dims = lambda t: tuple(lab.dim for lab in t.labels if lab.dim is not None)
    op = SimpleNamespace(kind="probe", inputs=[SimpleNamespace(dims=dims(x)) for x in inputs],
                         output=SimpleNamespace(dims=dims(out)))
    return reads(op, Defn(out, None))


def _labels():
    from tensor_engine.defn import term
    from tensor_engine.graph import Graph
    return term, term.feature(Graph().dim("f"))


def test_a_state_that_does_not_accumulate_reads_no_certain_prefix():
    """out_t = S_t = x_{t-1}: a delay, not every earlier position."""
    term, f = _labels()
    x = term.Input((term.B, term.P, f), 0)
    delay = term.recurrence((x,), (term.B, f), (term.B, term.P, f), ONE, lambda s, sx: (sx, s), "memory", None)
    assert _probe(delay, x).index_map.inputs[0].positions == "top"


def test_a_state_the_output_never_reads_reads_no_certain_prefix():
    term, f = _labels()
    x, y = term.Input((term.B, term.P, f), 0), term.Input((term.B, term.P, f), 1)
    dead = term.recurrence((x, y), (term.B, f), (term.B, term.P, f), ONE,
                           lambda s, sx, sy: (term.co("add", s, sx), sy), "memory", None)
    assert _probe(dead, x, y).index_map.inputs[0].positions == "top"


def test_nested_recurrences_lag_by_the_innermost_annihilation_only():
    """R1_t = x_t R1_{t-1} + y_t, R2_t = R1_t R2_{t-1} + z_t: x_0 is never read, x_1 is."""
    term, f = _labels()
    x, y, z = (term.Input((term.B, term.P, f), i) for i in range(3))

    def step(s, a, b):
        nxt = term.co("add", term.co("mul", a, s), b)
        return nxt, nxt
    inner = term.recurrence((x, y), (term.B, f), (term.B, term.P, f), ONE, step, "memory", None)
    outer = term.recurrence((inner, z), (term.B, f), (term.B, term.P, f), ONE, step, "memory", None)
    assert _probe(outer, x, y, z).index_map.inputs[0].lag == 1


def test_a_top_k_over_positions_reads_every_position():
    term, f = _labels()
    x = term.Input((term.B, term.P, f), 0)
    r = _probe(term.co("mul", x, term.Sel(x.labels, x, term.P, ONE)), x)
    assert r.index_map.inputs[0].positions == "across" and r.index_map.rows is None


@pytest.mark.parametrize("covers", [True, False])
def test_only_unit_stride_windows_cover_their_input(covers):
    term, f = _labels()
    x = term.Input((term.B, term.P, f), 0)
    positions = _probe(term.Window(x.labels, x, f, None, covers), x).index_map.inputs[0].positions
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
    assert _probe(term.co("add", x, term.Const((term.P, f))), x).index_map.rows is None


def test_a_key_read_whole_and_kept_is_not_consumed():
    term, f = _labels()
    k = term.Label("k", term.KEY, shows=("all",))
    x = term.Input((term.B, term.P, k, f), 0)
    r = _probe(term.co("div", x, term.red("sum", (k,), x)), x)
    assert r.index_map.inputs[0].keys == "all" and r.key_consumed == ()
