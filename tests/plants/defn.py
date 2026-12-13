"""Plants of the term IR's refusals (`tensor_engine.defn`)."""
from __future__ import annotations

from tensor_engine.defn import counts, reads, term
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE
from tensor_engine.graph import Count, DENSE, Graph, Reduction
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


def _spread(rank):
    import torch
    from tensor_engine.defn.run import _spread
    return _spread(torch.ones((1,) * rank), (term.B, term.P))


def _broadcast(channel):
    g = Graph()
    d = g.dim("d")
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", d, g.seq)
    return g.gain(x, "gain", (d,), channel_axis=channel)


def _norm_axes(case):
    g = Graph()
    d = g.dim("d")
    x = g.input("x", d, encoding=DENSE)
    over = (d,)
    if case == "suffix":
        x.layout = ("batch", d, g.seq)
    if case in ("position", "unplaced"):
        x.layout = None
        rank = 2 if case == "position" else 4
        over = Reduction.of(g, (Count(g.seq),), "norm", ((1,), rank))
    op = g.norm(x, "norm", over=over).producer
    if case == "gain":
        op.attrs["channel_axis"] = 1
    return of(op).defn(op)


def _duplicate_axis(repeated):
    g = Graph()
    d = g.dim("d")
    x = g.input("x", (d, d), encoding=DENSE)
    labels = term.features(x.dims)
    return term.laid_out(x, labels[:1] * 2 if repeated else labels)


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


def _cycle(loop):
    x = term.co("relu", term.Input((term.B,), 0))
    if loop:
        object.__setattr__(x, "args", (x,))
    return term.walk(x)


def _direction(reverse):
    from dataclasses import replace
    g = Graph()
    d = g.dim("d")
    op = g.act(g.input("x", d, encoding=DENSE), "relu").producer
    x = term.Input((term.B, term.P, term.feature(d)), 0)
    r = term.recurrence((x,), (term.B, term.feature(d)), x.labels, ONE, lambda s, v: (v, s), "memory")
    out = term.Term(x.labels) if reverse is None else replace(r, reverse=reverse)
    return reads._encode(op, term.Defn(out))


def _undeclared(growing, contraction, name=None):
    g = Graph()
    d = g.dim("d", width=int(growing))
    op = g.act(g.input("x", d, encoding=DENSE), "relu").producer
    i = term.feature(d)
    source = term.Input((term.B, term.P, i), 0)
    value = term.ein((term.B, term.P), source, name=name) if contraction else term.red("sum", (i,), source, name)
    return counts.forward_sums(op, term.Defn(term.co("add", source, value)), ())


def _unknown(known):
    axis = term.Label("pos", term.POSITION, extent=3 if known else "infer")
    return counts.length(term.red("sum", (axis,), term.Input((term.B, axis), 0)))


def _linear(rank: int):
    """`Linear.defn` of a linear op whose input keeps its first ``rank`` dims (d, e), against a parameter reading both."""
    g = Graph()
    d, e = g.dim("d"), g.dim("e")
    op = g.linear(g.input("x", (d, e), encoding=DENSE), g.dim("f"), "W").producer
    op.inputs[0].dims = op.inputs[0].dims[:rank]
    return of(op).defn(op)


def _movement(ix):
    import torch
    from tensor_engine.defn.run import interpret
    source = term.Input((term.P,), 0)
    out = term.move((term.P,), ix, source)
    return interpret(term.Defn(out), None, [torch.ones(2)], None, None)


def _multiple(width):
    g = Graph()
    d = g.dim("features", width=1)
    g.counts.multiples[d.name] = 4
    g.counts.check_multiple(d, width)


def _extent(known):
    from tensor_engine.defn.run import _Interpreter
    axis = term.Label("row", term.POSITION, extent=2 if known else "infer")
    return _Interpreter(None, [], None, None)._shape(axis)


NOT_CHECKS = {"tensor_engine.defn.bases:_extent.<locals>.leaf":
              "An unresolved extent returns an unknown base count, not a refusal."}


# a layout placing a dim twice or not at all has no labelling (an unplaced feature would go unread)
PLANTS = {"tensor_engine.graph:CountContext.check_multiple": guards(_multiple, (8,), [(9,)]),
          "tensor_engine.defn.term:walk": guards(_cycle, (False,), [(True,)], raises=DerivationError),
          "tensor_engine.defn.reads:_encode.<locals>.node": guards(
              _direction, (False,), [(True,), (None,)], raises=(DerivationError, TypeError)),
          "tensor_engine.defn.run:_Interpreter._shape": guards(_extent, (True,), [(False,)]),
          "tensor_engine.defn.run:_Interpreter._move": guards(
              _movement, (term.Aff(term.P, term.P),),
              [(term.Aff(term.P, term.P, kernel=(1, 1)),), (term.Aff(term.P, term.P, kernel=2),),
               (term.Drop(term.P),)]),
          "tensor_engine.defn.run:_affine": guards(
              _movement, (term.Aff(term.P, term.P),), [(term.Aff(term.P, term.P, mode="invalid"),)]),
          "tensor_engine.defn.run:_spread": guards(_spread, (2,), [(3,)]),
          "tensor_engine.defn.pointwise:parameter_labels": guards(_broadcast, (1,), [(2,), (None,)], DerivationError),
          "tensor_engine.defn.term:feature_order": guards(_laid_out, ("dg",), [("dd",), ("d",)]),
          "tensor_engine.defn.term:laid_out": guards(_duplicate_axis, (False,), [(True,)]),
          "tensor_engine.primitives.norm:_reduction_layout": guards(_norm_axes, ("clean",), [("unplaced",)],
                                                                    DerivationError),
          "tensor_engine.primitives.norm:_labels": guards(_norm_axes, ("clean",), [("suffix",), ("position",)],
                                                          DerivationError),
          "tensor_engine.primitives.norm:Norm.defn": guards(_norm_axes, ("clean",), [("gain",)], DerivationError),
          # a summed feature label naming no input or parameter slot has no coordinate to anchor
          "tensor_engine.defn.counts:inventory.<locals>.total": guards(_forward_sums, ("d",), [("g",)]),
          "tensor_engine.defn.counts:_display": guards(
              _undeclared, (False, False), [(True, True), (True, False), (True, False, "named")],
              raises=DerivationError),
          "tensor_engine.defn.counts:_terms": guards(_unknown, (True,), [(False,)], raises=DerivationError),
          # an input with fewer dims than the parameter side it reads has no labelling of that side
          "tensor_engine.primitives.linear:MatrixUse.defn": guards(_linear, (2,), [(1,)])}
