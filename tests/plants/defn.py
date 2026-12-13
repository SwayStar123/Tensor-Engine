"""Plants of the term IR's refusals (`tensor_engine.defn`)."""
from __future__ import annotations

import torch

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


def _norm(dims: str = "ee", layout: bool = True, over: str = "e", axes: tuple = (3,), rank: int = 4, gain: str = "e"):
    """`Norm.defn` of a norm over dims ``over`` (letters of e, f) at executed ``axes`` of rank ``rank`` of an input of
    ``dims`` (laid out (batch, positions, *dims) if ``layout``), its gain over ``gain`` ("o": a dim of the input's
    not)."""
    g = Graph()
    named = {c: g.dim(name) for c, name in zip("efo", ("e", "f", "other"))}
    x = g.input("x", tuple(named[c] for c in dims), encoding=DENSE)
    x.layout = ("batch", g.seq, *x.dims) if layout else None
    extents = tuple(named[c] for c in over)
    op = g.norm(x, "n", over=Reduction.of(g, extents, "n", (axes, rank)), gain_dims=(x.dims[-1],)).producer
    op.param.out_dims = (named[gain],)
    return of(op).defn(op)


def _spread(axes: int, runs: int = 0):
    """`_spread` of a tensor of ``axes`` axes read with the labels (batch, ``runs`` runs of positions, d)."""
    from tensor_engine.defn.run import _spread as spread
    labels = (term.B, *(term.Label(f"p{k}", term.POSITION) for k in range(runs)), term.feature(Graph().dim("d")))
    return spread(torch.zeros((2,) * axes), labels)


def _ranked(rank):
    """A `Reduction` naming axis 0 of a tensor of ``rank`` axes."""
    return Reduction((Graph().dim("d"),), (0,), 1, rank)


# a layout placing a dim twice or not at all has no labelling (an unplaced feature would go unread)
PLANTS = {"tensor_engine.defn.term:laid_out": guards(_laid_out, ("dg",), [("dd",), ("d",)]),
          # a summed feature label naming no input or parameter slot has no coordinate to anchor
          "tensor_engine.defn.counts:forward_sums.<locals>.total": guards(_forward_sums, ("d",), [("g",)]),
          # a reduction naming axes of no recorded rank, or an axis that does not hold the extent it names (the
          # kernel reduces exactly the named axes), has no labelling
          "tensor_engine.primitives.norm:_labels": guards(_norm, (), [("ef", True, "e")]),
          # a layout of another rank than the executed one, or axes placing a dim after the one it follows or too many
          # dims, place no features
          "tensor_engine.primitives.norm:_entries": guards(_norm, (), [("e", True), ("e", False, "ee", (2, 3)),
                                                                       ("ef", False, "f", (2,))]),
          # a gain over dims the trailing executed axes do not hold has no labelling
          "tensor_engine.primitives.norm:_gain_labels": guards(_norm, (), [("ee", True, "e", (3,), 4, "o")]),
          # a tensor with more or fewer axes than the labels it is read with (no run among them, or two) has no reading
          "tensor_engine.defn.run:_spread": guards(_spread, (2,), [(3,), (1,), (4, 2)]),
          # reduction axes of no recorded rank name no executed axis
          "tensor_engine.graph:Reduction.__post_init__": guards(_ranked, (3,), [(None,)]),
          # an input with fewer dims than the parameter side it reads has no labelling of that side
          "tensor_engine.primitives.linear:Linear.defn": guards(_linear, (2,), [(1,)])}
