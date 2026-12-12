"""Plants of the term IR's refusals (`tensor_engine.defn`)."""
from __future__ import annotations

from tensor_engine.defn import counts, term
from tensor_engine.graph import DENSE, Graph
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


# a layout placing a dim twice or not at all has no labelling (an unplaced feature would go unread)
PLANTS = {"tensor_engine.defn.term:laid_out": guards(_laid_out, ("dg",), [("dd",), ("d",)]),
          # a summed feature label naming no input or parameter slot has no coordinate to anchor
          "tensor_engine.defn.counts:forward_sums.<locals>.total": guards(_forward_sums, ("d",), [("g",)])}
