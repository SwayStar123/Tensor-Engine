"""Plants of the term IR's refusals (`tensor_engine.defn`)."""
from __future__ import annotations

from tensor_engine.defn import term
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


# a layout placing a dim twice or not at all has no labelling (an unplaced feature would go unread)
PLANTS = {"tensor_engine.defn.term:laid_out": guards(_laid_out, ("dg",), [("dd",), ("d",)])}
