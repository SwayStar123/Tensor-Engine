"""The stage-1 gate: the read hooks and forward sums a primitive's term derives (`defn.reads`, `defn.counts`) against
the hand-written hooks they replaced, frozen in tests/golden/shipped_hooks.txt, on every derivation-grid op of the
six kinds. Equal, except where the term reads finer than the conservative hook did (`REFINED`). And the sums its
term names are its `sum_rule`'s."""
import ast
from pathlib import Path

import pytest

from tensor_engine import derive
from tensor_engine.defn.counts import sum_names
from tensor_engine.primitives import of
from tensor_engine.primitives.base import gradient_formed
from tests.derivation_grid import GRAPHS

SHIPPED = Path(__file__).parent / "golden" / "shipped_hooks.txt"
KINDS = ("act", "attend", "delta_rule", "linear", "norm", "route")
# Where the shipped hook said less: a shared dim read at its own coordinate (`Map.passes`) that it did not claim, a
# locality it left undetermined (None). Each derived value is the term's reading (`Core/Term.lean`).
REFINED = {"attend": {"passes", "local"}, "route": {"passes"}}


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
                   for name, make in GRAPHS.items() for op in make().ops if op.kind in KINDS)


def _shipped() -> dict:
    rows = (line.split("\t") for line in SHIPPED.read_text().splitlines())
    return {(graph, out): (kind, ast.literal_eval(fields)) for graph, out, kind, fields in rows}


def _refines(kind: str, field: str, shipped, derived) -> bool:
    if field not in REFINED.get(kind, ()):
        return False
    if field == "passes":
        return all(d or not s for s, d in zip(shipped, derived, strict=True))
    return all(sd == dd and (s is None or s == d) for si, di in zip(shipped, derived, strict=True)
               for (sd, s), (dd, d) in zip(si, di, strict=True))


@pytest.mark.parametrize("graph", sorted(GRAPHS))
def test_derived_hooks_equal_shipped(graph):
    shipped = {out: v for (g, out), v in _shipped().items() if g == graph}
    ops = [op for op in GRAPHS[graph]().ops if op.kind in KINDS]
    assert sorted(op.output.name for op in ops) == sorted(shipped)
    for op in ops:
        kind, frozen = shipped[op.output.name]
        assert kind == op.kind
        derived = hooks(op)
        for field, value in derived.items():
            assert value == frozen[field] or _refines(kind, field, frozen[field], value), (
                f"{graph} {op.output.name} ({kind}) {field}: shipped {frozen[field]}, derived {value}")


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
