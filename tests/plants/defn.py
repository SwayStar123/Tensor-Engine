"""Plants of the term IR's refusals (`tensor_engine.defn`)."""
from __future__ import annotations

from dataclasses import replace
from unittest import mock

import numpy as np
import torch

from tensor_engine import core, torch_ops
from tensor_engine.defn import counts, laws, pointwise, reads, scalar, selection, term
from tensor_engine.defn.constants import _Abstract, _UnsupportedTerm
from tensor_engine.errors import DerivationError, FirstStepRefused
from tensor_engine.exponents import ONE, Mono
from tensor_engine.graph import DENSE, Count, Graph, Reduction
from tensor_engine.objectives import MSE
from tensor_engine.primitives import of
from tensor_engine.primitives.base import CARRIES, default_start, term_for
from tensor_engine.primitives.step import Step
from tensor_engine.steps import STEPS
from tests.plants import Plant, guards
from tests.plants.refusals_3 import context
from tests.plants.refusals_6 import _model


def _laid_out(order: str):
    """`laid_out` of an input of dims (group, d) stored as batch, the seq lead dim, then ``order``'s dims ("g": group,
    "d": d)."""
    g = Graph()
    dims = {"g": g.dim("group"), "d": g.dim("d")}
    x = g.input("x", (dims["g"], dims["d"]), encoding=DENSE)
    x.layout = ("batch", g.counts.seq, *(dims[c] for c in order))
    return term.laid_out(x, term.features(x.dims))


def _duplicate_axis(repeated):
    g = Graph()
    d = g.dim("d")
    x = g.input("x", (d, d), encoding=DENSE)
    x.layout = ("batch", d, g.counts.seq, d)
    labels = term.features(x.dims)
    return term.laid_out(x, labels[:1] * 2 if repeated else labels)


def _pair(trailing: bool):
    """`pair` of an operand (d) stored with d last, or before the seq lead dim."""
    g = Graph()
    d = g.dim("d")
    x = g.input("x", (d,), encoding=DENSE)
    x.layout = ("batch", g.counts.seq, d) if trailing else ("batch", d, g.counts.seq)
    return term.pair(x, term.P, term.Label("key", term.KEY))


def _axis_layout(case: str):
    """`laid_out` with a label per position axis of a layout placing the dims of an input (d, e) in the order e, d
    (``case`` "extra": d twice, "missing": e not at all)."""
    g = Graph()
    d, e = g.dim("d"), g.dim("e")
    x = g.input("x", (d, e), encoding=DENSE)
    x.layout = ("batch", g.counts.seq, *{"ok": (e, d), "extra": (e, d, d), "missing": (d,)}[case])
    return term.laid_out(x, term.features(x.dims), axis=lambda k: term.Label(f"axis{k}", term.POSITION))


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


def _stack_lead(lead: bool):
    """A depth stack over an input stored batch, positions, d (``lead``: batch, a lead dim, d)."""
    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", g.dim("lead", base_size=2) if lead else g.counts.seq, d)
    g.depth_stack(x, "stack", depth=Mono.of(depth=1))


def _broadcast(channel, trailing=False):
    g = Graph()
    d = g.dim("d")
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", g.counts.seq, d) if trailing else ("batch", d, g.counts.seq)
    return pointwise.parameter_labels(x, (d,), channel, name="gain")


def _added(pick):
    g = Graph()
    w = g.dim("w")
    h = g.linear(g.input("x", g.dim("i"), encoding=DENSE), w, "W")
    return pointwise.inputs(g.add(h, g.slice(h, (w,), "token", position_index=(1, pick))).producer)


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
    axis = term.Label("pos", term.POSITION, extent=ONE if known else "infer")
    return counts.length(term.red("sum", (axis,), term.Input((term.B, axis), 0)))


def _linear(rank: int):
    """`MatrixUse.defn` of a linear op whose input keeps its first ``rank`` dims (d, e); the parameter reads both."""
    g = Graph()
    d, e = g.dim("d"), g.dim("e")
    op = g.linear(g.input("x", (d, e), encoding=DENSE), g.dim("f"), "W").producer
    op.inputs[0].dims = op.inputs[0].dims[:rank]
    return of(op).defn(op)


def _norm(dims: str = "ee", layout: bool | str = True, over: str = "e", axes: tuple | None = (3,), rank: int | None = 4,
          gain: str = "e"):
    """`Norm.defn` of a norm over dims ``over`` (letters of e, f) at executed ``axes`` of rank ``rank`` (None: the
    trailing dims) of an input of ``dims`` (laid out (batch, positions, *dims) if ``layout``, "split": with positions
    again after the first), its gain over ``gain`` ("o": a dim of the input's not)."""
    g = Graph()
    named = {c: g.dim(name) for c, name in zip("efo", ("e", "f", "other"))}
    x = g.input("x", tuple(named[c] for c in dims), encoding=DENSE)
    x.layout = (("batch", g.counts.seq, x.dims[0], g.counts.seq, *x.dims[1:]) if layout == "split" else
                ("batch", g.counts.seq, *x.dims) if layout else None)
    if layout == "links":
        x.layout = None
        x.placement = ("batch", *x.dims, ("position", x.name, 1))
    extents = tuple(named[c] for c in over)
    executed, trailing_rank = (None, rank) if axes is None else ((axes, rank), None)
    reduction = Reduction.of(g, extents, "n", executed, rank=trailing_rank)
    op = g.norm(x, "n", over=reduction, gain_dims=(x.dims[-1],)).producer
    op.param.out_dims = (named[gain],)
    return of(op).defn(op)


def _normalised(axes: int, over: str = "e", named: tuple | None = None):
    """The executed norm of ones of ``axes`` axes over the trailing dims ``over`` (the axes ``named`` instead) of an
    input laid out (batch, positions, *over)."""
    norm = _norm(over, over=over, axes=named, rank=2 + len(over), gain=over[-1])
    return norm.executes_as([torch.ones((2,) * axes)], torch.ones(2), context())


def _spread(axes: int, runs: int = 0):
    """`_spread` of a tensor of ``axes`` axes read with the labels (batch, ``runs`` runs of positions, d)."""
    from tensor_engine.defn.run import _spread as spread
    labels = (term.B, *(term.Label(f"p{k}", term.POSITION) for k in range(runs)), term.feature(Graph().dim("d")))
    return spread(torch.zeros((2,) * axes), labels)


def _ranked(rank, axes=(0,)):
    """A `Reduction` over d naming ``axes`` of a tensor of ``rank`` axes."""
    return Reduction((Graph().dim("d"),), axes, 1, rank)


def _movement(ix, size=2, labels=(term.P,)):
    from tensor_engine.defn.run import interpret
    out = term.move(labels, ix, term.Input((term.P,), 0))
    return interpret(term.Defn(out), None, [torch.ones(size)], None, None)


def _multiple(width):
    g = Graph()
    d = g.dim("features", width=1)
    g.counts.multiples[d.name] = 4
    g.counts.check_multiple(d, width)


def _abstract_pair(node):
    from tensor_engine.primitives.dependence import Step
    return _Abstract(None, Step(None, context(), [], (), None, [], None, ()))._pair(node)


def _extent(dim):
    """`_shape` of an inferred extent, of a dim or of none."""
    from tensor_engine.defn.run import _Interpreter
    axis = term.Label("row", term.FEATURE, dim=Graph().dim("d") if dim else None, extent="infer")
    return _Interpreter(None, [], None, context())._shape(axis)


def _kernel(fn, registered=None, executed=None):
    """`_degree_kernel` of ``fn``, the registry and the executed table also holding the given entries."""
    with mock.patch.dict(reads.ACTIVATIONS, registered or {}), mock.patch.dict(torch_ops.ACTIVATIONS, executed or {}):
        return reads._degree_kernel(fn)


def _kernels():
    """Each refusal of a family name beside a name that differs only in the refused property."""
    relu = replace(reads.ACTIVATIONS["relu"], torch=torch.sigmoid)
    for fault, clean, name in (
            ({"fn": "custom", "registered": {"custom": relu}}, {"fn": "custom"}, "custom"),     # not a built-in
            ({"fn": "relu", "registered": {"relu": relu}}, {"fn": "relu"}, "relu"),             # redefined
            ({"fn": "relu", "executed": {"relu": torch.sigmoid}}, {"fn": "relu"}, "relu"),        # another executed fn
            ({"fn": "leaky_relu@0.25", "executed": {"leaky_relu@0.25": torch.sigmoid}},
             {"fn": "leaky_relu@0.25"}, "leaky_relu"),
            ({"fn": "leaky_relu@2"}, {"fn": "leaky_relu@0.25"}, "leaky_relu")):                 # out of range
        yield Plant(lambda fault=fault: _kernel(**fault), lambda clean=clean: _kernel(**clean),
                    fired=lambda found: found is None, silent=lambda found, name=name: found == name)


def _recurrent():
    """A running sum over a fixed table."""
    return term.recurrence((term.Const((term.P,), [1.0, 2.0]),), (), (term.P,), ONE,
                           lambda s, v: (term.co("add", s, v), term.co("add", s, v)), "total")


def _delta():
    """The laws of a delta-rule read, a rank-one recurrence."""
    g = Graph()
    heads, k, v = g.dim("heads"), g.dim("k"), g.dim("v")
    q, key, value = (g.input(name, (heads, d), encoding=DENSE) for name, d in (("q", k), ("key", k), ("value", v)))
    g.delta_rule(q, key, value, None, None, "read", erase=False)
    op = g.ops[-1]
    return laws.evaluate(of(op).defn(op).out, op, [laws.opaque((1.0, 0.0))] * 3, context(seq_len=4))


NOT_CHECKS = {"tensor_engine.defn.bases:_extent.<locals>.leaf":
              "An unresolved extent returns an unknown base count, not a refusal.",
              "tensor_engine.defn.reads:_ix": "a predicate's wire expression, or None (sent without "
                                              "value data)"}


def _selected(record: bool, **recorded):
    """`selection.applies` of a routed op, with its recorded ``eps`` kept or dropped and ``recorded`` in its attrs."""
    g = Graph(positions=Mono.of(positions=1))
    d = g.dim("d", width=1)
    experts = g.dim("experts", base_size=8, experts=1, top=1)
    top = g.dim("top", base_size=2, top=1)
    x = g.input("x", d, encoding=DENSE)
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "a")
    g.route(scores, g.grouped(x, experts, d, "expert"), experts, top, "r")
    op = next(op for op in g.ops if op.kind == "route")
    parts = selection.parts(term_for(of(op), op).out)
    op = replace(op, attrs={k: v for k, v in (op.attrs | recorded).items() if record or k != "eps"})
    return selection.applies(op, parts)


def _attention(training: bool):
    """softmax, dropout, attend predicted in order: in training the mask leaves the attend's weights no row law."""
    g = Graph()
    heads = g.dim("heads")
    scores = g.input("s", (heads,), encoding=DENSE)
    values = g.input("v", (heads, g.dim("d")), encoding=DENSE)
    out = g.attend(g.dropout(g.softmax(scores, "probs"), 0.1, "dropped"), values, "attn")
    ctx = context(training=training, seq_len=4, notes={})
    moments = {scores: (1.0, 0.0), values: (1.0, 0.0)}
    for op in g.ops:
        if op.output not in moments:
            moments[op.output] = of(op).predict(op, [moments[x] for x in op.inputs], ctx)
    return moments[out]


def _biased(pretrained: bool):
    """A drawn bias's predicted moments, its value a pretrained checkpoint's or not."""
    g = Graph()
    g.bias(g.input("x", g.dim("d"), encoding=DENSE), "b", zero_init=False)
    if pretrained:
        g.freeze("b", pretrained=True)
    op = g.ops[-1]
    return of(op).predict(op, [(1.0, 0.0)], context())


def _two_inputs():
    """A product op of inputs x, y over d, and its term's first input."""
    g = Graph()
    d = g.dim("d")
    op = g.mul(*(g.input(name, d, encoding=DENSE) for name in "xy"), "xy").producer
    return op, term.Input((term.B, term.P, term.feature(d)), 0)


def _product(out, *given):
    """The moments of ``out(x, y)`` over the inputs x, y of `_two_inputs` (independent, RMS 1 unless ``given`` laws)."""
    op, x = _two_inputs()
    return laws.evaluate(out(x, replace(x, index=1)), op, list(given) or [laws.opaque((1.0, 0.0))] * 2,
                         context()).moments


def _keyed(x):
    """``x`` read along a key axis in place of its positions: its law's cosine is over keys only."""
    return replace(x, labels=(term.B, term.Label("key", term.KEY), *x.labels[2:]))


def _buffered(moving: bool):
    """The scalar program of a recorded buffer, held fixed or moving between steps."""
    op, x = _two_inputs()
    return scalar.program(op, term.Defn(term.Buf(x.labels, recorded=[1.0, 2.0], moving=moving)))


def _mul(x, y):
    return term.co("mul", x, y)


def _relu(x, y):
    return term.co("relu", x)


def _drawn(scale: bool = True, sorts: tuple = (term.POSITION,)):
    """An input law whose entries' second moment varies over positions (its centred part one profiled field unless
    ``scale`` is off), its Gram over ``sorts``."""
    s = np.array([1.0, 1.0, 2.0, 2.0])
    return laws.Law(1.0, {sort: laws.Gram(0.0) for sort in sorts},
                    coords=laws.Coords((term.POSITION,), np.zeros(4), s * s, s if scale else None))


def _tabled(*tables):
    """x times a fixed table over each (labels, values), the labels a function of x when callable."""
    def out(x, y):
        for labels, values in tables:
            x = term.co("mul", x, term.Const(labels(x) if callable(labels) else labels, value=values))
        return x
    return out


KEY_AXIS, OTHER_POSITION = term.Label("key", term.KEY, extent=4), term.Label("other", term.POSITION)
ONES = [1.0, 2.0, 3.0, 4.0]
TABLES = tuple(term.Const((term.P,), value=ONES) for _ in range(2))


def _copies(twice: bool):
    """x copied along one position axis, or along a second one beside its own."""
    def out(x, y):
        if twice:
            return term.move((*x.labels[:2], OTHER_POSITION, x.labels[2]), term.Bc(OTHER_POSITION, 3), x)
        return term.move(x.labels, term.Bc(x.labels[1], 3), replace(x, labels=(x.labels[0], x.labels[2])))
    return out


def _summed(over):
    return lambda x, y: term.red("sum", over(x.labels), x)


def _projected(constant: bool):
    """The profile of a projection of an input law of uneven entries, its weight a drawn or a constant one."""
    g = Graph()
    op = g.linear(g.input("x", g.dim("d"), encoding=DENSE), g.dim("e"), "W").producer
    op.param.zero_init = constant
    return laws.matrix(op, of(op).defn(op).out).profiled(op, _drawn().coords, 1.0)


def _started(declared):
    """A linear's parameter start, its kind declaring ``declared`` against the term's drawn leaf."""
    from unittest import mock
    g = Graph()
    op = g.linear(g.input("x", g.dim("d"), encoding=DENSE), g.dim("e"), "W").producer
    with mock.patch.object(type(of(op)), "initial", declared, create=True):
        return default_start(op)


def _profile(carries: bool):
    """The first-step profile of an activation (a coordinatewise term) or of a softmax (its row sum couples them)."""
    g = Graph()
    x = g.input("x", g.dim("d"), encoding=DENSE)
    op = (g.act(x, "relu") if carries else g.softmax(x, "s")).producer
    return of(op).first_step_profile(op)


def _softmax_of(shift: bool):
    """softmax (read as even, mean-zero entries) of an input, offset by 0.5 or not, as predicted at init."""
    g = Graph()
    x = g.input("x", g.dim("d"), encoding=DENSE)
    h = g.softmax(g.offset(x, "o", value=0.5) if shift else x, "s")
    g.loss(g.linear(h, g.dim("out"), "R"), MSE)
    return _model(g, {"d": 4, "out": 2}).predicted_rms(4)


LAWS = {
    # a loaded buffer's statistics are not derived, nor a max's
    "tensor_engine.defn.laws:evaluate.<locals>.read": (
        *guards(_product, (lambda x, y: term.co("mul", x, y),),
                [(lambda x, y: term.co("mul", x, term.Buf(x.labels)),)], FirstStepRefused),
        Plant(lambda: _product(lambda x, y: term.red("max", x.labels[-1:], x)), _delta, raises=FirstStepRefused)),
    "tensor_engine.defn.laws:_even": guards(_product, (_relu, laws.opaque((1.0, 0.0)), laws.opaque((1.0, 0.0))),
                                            [(_relu, _drawn(), laws.opaque((1.0, 0.0)))], FirstStepRefused),
    # a read atom of uneven entries needs one profiled field per axis its labels name once, over positions alone
    "tensor_engine.defn.laws:_uneven": guards(_product, (_mul, _drawn(), laws.opaque((1.0, 0.0))), [
        (_mul, _drawn(scale=False), laws.opaque((1.0, 0.0))),
        (_mul, _drawn(sorts=(term.POSITION, term.KEY)), laws.opaque((1.0, 0.0))),
        (lambda x, y: _mul(replace(x, labels=x.labels[:1] + x.labels[2:]), y), _drawn(), laws.opaque((1.0, 0.0))),
        (_tabled(((OTHER_POSITION,), ONES)),),
        (_tabled(((term.P,), ONES), ((term.P,), ONES[:2])),)], FirstStepRefused),
    # tables alone: every `_table` call of the clean case reads one, whatever order its atoms come in
    "tensor_engine.defn.laws:_table": guards(_product, (lambda x, y: term.co("mul", *TABLES),), [
        (_tabled(((term.P,), [1.0, float("nan"), 3.0, 4.0])),),
        (_tabled(((term.P,), [ONES[:2], ONES[2:]])),),
        (_tabled((lambda x: x.labels[2:], [ONES[:2], ONES[2:]])),),
        (_tabled(((KEY_AXIS,), ONES)),),
        (_tabled((lambda x: term.features((x.labels[2].dim,) * 2), [ONES[:2], ONES[2:]])),)], FirstStepRefused),
    "tensor_engine.defn.laws:_ein": guards(
        _product, (lambda x, y: term.ein(x.labels[:2], x, y),), [(lambda x, y: term.ein(x.labels[:2], x, x),)],
        FirstStepRefused),
    "tensor_engine.defn.laws:_clt": guards(_product, (_summed(lambda labels: labels[2:]),), [
        (_summed(lambda labels: labels[1:2]),),
        (lambda x, y: term.red("sum", x.labels[2:], replace(x, labels=(*x.labels[:2], KEY_AXIS, x.labels[2]))),)],
        FirstStepRefused),
    "tensor_engine.defn.laws:_broadcast": guards(_product, (_copies(False),), [(_copies(True),)], FirstStepRefused),
    "tensor_engine.defn.laws:Projection.profiled": guards(_projected, (False,), [(True,)], FirstStepRefused),
    "tensor_engine.primitives.base:default_start": guards(_started, (term.Start.DRAW,), [(term.Start.ONES,)]),
    # a softmax's row sum couples its coordinates: a profiled gradient has no reading through it
    "tensor_engine.primitives.base:Primitive.first_step_profile": Plant(
        lambda: _profile(False), lambda: _profile(True), fired=lambda profile: profile is None,
        silent=lambda profile: profile == CARRIES),
    "tensor_engine.torch_model:GraphModel.predicted_rms.<locals>.even": guards(
        _softmax_of, (False,), [(True,)], DerivationError),
    "tensor_engine.defn.laws:row_note": guards(_attention, (False,), [(True,)], FirstStepRefused),
    "tensor_engine.defn.laws:_entry": guards(_biased, (False,), [(True,)], FirstStepRefused),
    "tensor_engine.defn.laws:_expand": guards(_product, (lambda x, y: term.co("mul", x, y),),
                                              [(lambda x, y: term.co("mul", x, x),)], FirstStepRefused),
    "tensor_engine.defn.laws:_polynomial": guards(_product, (lambda x, y: term.co("mul", x, term.co("relu", y)),), {
        (lambda x, y: term.co("mul", x, term.co("relu", x)),): FirstStepRefused,
        (lambda x, y: term.co("mul", x, _keyed(y)),): FirstStepRefused}),
    # a recorded buffer's values bound it only while it holds still
    "tensor_engine.defn.scalar:_encode.<locals>.instruction": guards(_buffered, (False,), [(True,)]),
}


def _step(fn: str, **declared):
    """`Step.step` of leaf ``fn`` on an input, `STEPS` declaring ``declared`` too."""
    g = Graph()
    x = g.input("x", g.dim("in"), encoding=DENSE)
    with mock.patch.dict(STEPS, declared):
        return Step.step(g, x, fn)


# a layout placing a dim twice or not at all has no labelling (an unplaced feature would go unread)
PLANTS = LAWS | {"tensor_engine.primitives.depth_stack:_lead": guards(
              _stack_lead, (False,), [(True,)], raises=DerivationError),
          # a selected sum recording no eps is refused; one recording a biased selection its term does not make
          # does not apply
          "tensor_engine.defn.selection:applies": (
              *guards(_selected, (True,), [(False,)], DerivationError),
              Plant(lambda: _selected(True, selection_bias=True), lambda: _selected(True),
                    fired=lambda applies: applies is False, silent=lambda applies: applies is True)),
          # an undeclared leaf has no rule; a declared one the verified core holds no range for, or holds another
          # slope for, has no bound
          "tensor_engine.primitives.step:Step.step": tuple(
              Plant(lambda fn=fn, declared=declared: _step(fn, **declared), lambda: _step("floor"), raises=error,
                    core=True)
              for fn, declared, error in (("sign", {}, ValueError),
                                          ("frac", {"frac": STEPS["floor"]}, DerivationError),
                                          ("floor", {"floor": STEPS["positive"]}, DerivationError))),
          "tensor_engine.graph:CountContext.check_multiple": guards(_multiple, (8,), [(9,)]),
          "tensor_engine.defn.pointwise:parameter_labels": (
              *guards(_broadcast, (1,), [(2,)], DerivationError),
              *guards(_broadcast, (None, True), [(None,)], DerivationError)),
          "tensor_engine.defn.pointwise:inputs": guards(_added, (slice(0, 1),), [(0,)], DerivationError),
          "tensor_engine.defn.term:_walk": guards(_cycle, (False,), [(True,)], raises=DerivationError),
          "tensor_engine.defn.reads:_degree_kernel": tuple(_kernels()),
          "tensor_engine.defn.reads:_wire.<locals>.node": guards(
              _direction, (False,), [(True,), (None,)], raises=(DerivationError, TypeError)),
          "tensor_engine.defn.constants:_Abstract._pair": guards(
              _abstract_pair, (_recurrent(),),
              [(term.Slot(()),)], _UnsupportedTerm),
          "tensor_engine.defn.run:_Interpreter._shape": guards(_extent, (True,), [(False,)]),
          "tensor_engine.defn.run:_Interpreter._move": (
              *guards(_movement, (term.Aff(term.P, term.P),),
                      [(term.Aff(term.P, term.P, kernel=(1, 1)),), (term.Aff(term.P, term.P, kernel=2),)]),
              *guards(_movement, (term.Drop(term.P), 1, ()), [(term.Drop(term.P),)])),
          "tensor_engine.defn.run:_affine": guards(
              _movement, (term.Aff(term.P, term.P),), [(term.Aff(term.P, term.P, mode="invalid"),)]),
          "tensor_engine.defn.term:feature_order": guards(_laid_out, ("dg",), [("dd",), ("d",)]),
          "tensor_engine.defn.term:pair": guards(_pair, (True,), [(False,)], raises=DerivationError),
          "tensor_engine.defn.term:laid_out": (*guards(_duplicate_axis, (False,), [(True,)]),
                                               *guards(_axis_layout, ("ok",), [("extra",), ("missing",)])),
          # a summed feature label naming no input or parameter slot has no coordinate to anchor
          "tensor_engine.defn.counts:inventory.<locals>.total": guards(_forward_sums, ("d",), [("g",)]),
          "tensor_engine.defn.counts:_display": guards(
              _undeclared, (False, False), [(True, True), (True, False), (True, False, "named")],
              raises=DerivationError),
          "tensor_engine.defn.counts:_terms": guards(_unknown, (True,), [(False,)], raises=DerivationError),
          # a view with one more position run than the recorded rank keeps a trailing reduction's axes: named axes
          # move, and fewer axes than the reduction is wide hold none
          "tensor_engine.primitives.norm:_normalise": (*guards(_normalised, (4,), [(4, "e", (2,))]),
                                                       *guards(_normalised, (5, "ef"), [(1, "ef")])),
          "tensor_engine.primitives.norm:_labels": (
              *guards(_norm, (), [("e", "links", "e", (2,), 3), ("e", "links", "e", None, 3), ("ef", True, "", ()),
                                  ("ef", True, "e")]),
              # two position runs need the rank the layout fits
              *guards(_norm, ("ef", "split", "f", None, 5, "f"), [("ef", "split", "f", None, None)]),
              # a rank above the layout's is absorbed by its one position run
              *guards(_norm, ("e", True, "e", None, 4), [
                  ("ef", "split", "f", None, 4), ("ef", "split", "f", None, 6),
                  # rank 1 below (batch, g.counts.seq, e, f): g.counts.seq, the one size-1 entry, drops one axis at most
                  ("ef", True, "f", None, 1, "f")])),
          # a layout of another rank than the executed one, or axes placing a dim after the one it follows or too many
          # dims, place no features
          "tensor_engine.primitives.norm:_entries": (
              *guards(_norm, (), [("e", True)]),
              *guards(_norm, ("e", False, "e", (2,), 3), [("e", False, "ee", (2, 3)), ("ef", False, "e", (2,), 3, "f"),
                                                          ("e", False, "e", (0,), 5),
                                                          ("ef", False, "e", (1,), 5, "f")])),
          # a gain over dims the trailing executed axes do not hold has no labelling
          "tensor_engine.primitives.norm:_gain_labels": guards(_norm, (), [("ee", True, "e", (3,), 4, "o")]),
          # a tensor with more or fewer axes than the labels it is read with (no run among them, or two) has no reading
          "tensor_engine.defn.run:_spread": guards(_spread, (2,), [(3,), (1,), (4, 2)]),
          # reduction axes of no recorded rank, out of its range or not one per extent, or a trailing reduction wider than its
          # rank, name no executed axes
          "tensor_engine.graph:Reduction.__post_init__": (*guards(_ranked, (3,), [(None,), (0,), (3, (0, 1))]),
                                                          *guards(_ranked, (1, None), [(0, None)])),
          # a count scaling with the batch that is not the batch's expression is no position count
          "tensor_engine.graph:Count.__post_init__": guards(Count, (Mono.of(position=1),),
                                                            [(Mono.of(batch=1),)]),
          # an input with fewer dims than the parameter side it reads has no labelling of that side
          "tensor_engine.primitives.linear:MatrixUse.defn": guards(_linear, (2,), [(1,)])}


def _same_factor(leaf):
    from tensor_engine.defn.canonical import canonical
    return canonical(term.co("mul", leaf(), leaf())).fn == "sq"


PLANTS["tensor_engine.defn.canonical:same_factor"] = Plant(
    lambda: _same_factor(lambda: term.Draw((), None)),
    lambda: _same_factor(lambda: term.Input((), 0)))


def _unit(y):
    """`regions._unit` of scalar term ``y`` and the slope the core profiles it with."""
    from tensor_engine.defn import regions
    _, slope = core.chart_profile(y, False, False)
    regions._unit((y, slope), None)


def _power(n):
    return term.co("pow", term.Input((), 0), term.Const((), n))


# a power past the quadrature budget has no moment certificate; x - x has one, of a second moment bounded below by 0
PLANTS["tensor_engine.defn.regions:_unit"] = tuple(
    Plant(lambda y=y: _unit(y), lambda twin=twin: _unit(twin), raises=DerivationError, core=True, via=via)
    for y, twin, via in ((_power(2**18), _power(2), None),
                         (term.co("sub", term.Input((), 0), term.Input((), 0)),
                          term.co("add", term.Input((), 0), term.Input((), 0)), "tensor_engine.defn.program:require")))
