"""Plants of the term IR's refusals (`tensor_engine.defn`)."""
from __future__ import annotations

from tensor_engine.defn import counts, term
from tensor_engine.graph import DENSE, Graph, Reduction
from tensor_engine.primitives import of
from tests.plants import guards


def _laid_out(order: str):
    """`laid_out` of an input of dims (group, d) stored as batch, the seq lead dim, then ``order``'s dims ("g": group,
    "d": d)."""
    g = Graph()
    dims = {"g": g.dim("group"), "d": g.dim("d")}
    x = g.input("x", (dims["g"], dims["d"]), encoding=DENSE)
    x.layout = ("batch", g.seq, *(dims[c] for c in order))
    return term.laid_out(x, term.features(x.dims))


def _forward_sums(summed: str):
    """`forward_sums` of a linear op whose stand-in term sums its input's label and that of dim ``summed`` ("d": the
    input's again, "g": a factor's, naming no slot)."""
    g = Graph()
    dims = {name: g.dim(name) for name in "deg"}
    op = g.linear(g.input("x", dims["d"], encoding=DENSE), dims["e"], "W").producer
    labels = {name: term.feature(d) for name, d in dims.items()}
    out = term.ein((term.B, term.P, labels["e"]), term.Input((term.B, term.P, labels["d"]), 0),
                   term.Fac((labels["e"], labels[summed])), name="forward")
    return counts.forward_sums(op, term.Defn(out, None), ())


def _linear(rank: int):
    """`Linear.defn` of a linear op whose input keeps its first ``rank`` dims (d, e), against a parameter reading both."""
    g = Graph()
    d, e = g.dim("d"), g.dim("e")
    op = g.linear(g.input("x", (d, e), encoding=DENSE), g.dim("f"), "W").producer
    op.inputs[0].dims = op.inputs[0].dims[:rank]
    return of(op).defn(op)


def _norm(axis: int = 2, gain: tuple[str, ...] = ("e",)):
    """`Norm.defn` of a norm over ``e`` of an input (batch, positions, d, e), the reduction naming executed ``axis`` and
    the gain's dims (a gain of ``d`` over ``e``'s axis: `gain` "d")."""
    g = Graph()
    d, e = g.dim("d"), g.dim("e")
    x = g.input("x", (d, e), encoding=DENSE)
    x.layout = ("batch", g.seq, d, e)
    op = g.norm(x, "n", over=Reduction.of(g, (e,), "n", ((axis,), 4)), gain_dims=(e,)).producer
    op.param.out_dims = tuple(g.dims[name] for name in gain)
    return of(op).defn(op)


# a layout placing a dim twice or not at all has no labelling (an unplaced feature would go unread)
PLANTS = {"tensor_engine.defn.term:laid_out": guards(_laid_out, ("dg",), [("dd",), ("d",)]),
          # a summed feature label naming no input or parameter slot has no coordinate to anchor
          "tensor_engine.defn.counts:forward_sums.<locals>.total": guards(_forward_sums, ("d",), [("g",)]),
          # a reduced extent the executed axis it names does not hold has no labelling
          "tensor_engine.primitives.norm:_labels": guards(_norm, (3,), [(2,)]),
          # a gain over dims the executed axes it broadcasts along do not hold has no labelling
          "tensor_engine.primitives.norm:_gain_labels": guards(_norm, (3, ("e",)), [(3, ("d",))]),
          # an input with fewer dims than the parameter side it reads has no labelling of that side
          "tensor_engine.primitives.linear:Linear.defn": guards(_linear, (2,), [(1,)])}
