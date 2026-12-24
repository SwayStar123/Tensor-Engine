"""Plants of the term IR's refusals (`tensor_engine.defn`)."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from unittest import mock

import numpy as np
import torch

from tensor_engine import core
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.defn import counts, laws, pointwise, reads, scalar, selection, term
from tensor_engine.defn.constants import _Abstract, _UnsupportedTerm
from tensor_engine.errors import DerivationError, FirstStepRefused
from tensor_engine.exponents import ONE, Mono
from tensor_engine.graph import DENSE, Count, Graph, Reduction
from tensor_engine.objectives import MSE
from tensor_engine.primitives import of
from tensor_engine.primitives.base import _unary, default_start, term_for
from tensor_engine.primitives.pointwise import Pointwise
from tensor_engine.primitives.step import Step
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


def _broadcast(channel):
    g = Graph()
    d = g.dim("d")
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", d, g.counts.seq)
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


def _projection_collision(conflict):
    from tensor_engine.rulecheck_fields import _projections
    from tensor_engine.rulelang import Item, Port, RuleSet, Sum, NOTHING
    a = Port(0, lambda _: 0)
    b = Port(0, lambda _: 1) if conflict else a
    return _projections(RuleSet("probe", Sum(Item("input", a), Item("size", b)), NOTHING, ()))


def _shared_fibre(entries):
    from tensor_engine.defn import run
    d = term.feature(Graph().dim("d"))
    args = tuple(term.Input((term.B, term.P, d), i) for i in range(2))
    rec = term.recurrence(args, (term.B, d), args[0].labels, ONE, lambda s, u, v: (u, v), "memory")
    xs = [torch.ones(1, 2, n) for n in (3, entries)]
    return run.interpret(term.Defn(rec), None, xs, None, context())


def _transition_wire(fault):
    """The transition certificate needs the actual scalar, axes, step instructions and bound slots."""
    from tensor_engine.defn.diff import Differential
    g = Graph()
    d = g.dim("d")
    op = g.act(g.input("x", d, encoding=DENSE), "relu").producer
    lab = term.Label("unplaced", term.STORAGE) if fault == "layout" else term.feature(d)
    x = term.Input((term.B, term.P, lab), 0)

    def update(s, u):
        gate = term.co("leaky_relu@0.2" if fault == "family" else "sigmoid", u)
        y = term.ein(s.labels, s, gate)
        if fault == "differential":
            y = Differential(s.labels, y.args, like=u)
        if fault == "missing":
            y = u
        if fault == "unknown":
            y = term.Term(s.labels)
        return y, y

    r = term.recurrence((x,), (term.B, lab), x.labels, ONE, update, "memory")
    return reads.valued(op, term.Defn(r), "transition")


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


def _spread(axes: int, runs: int = 0):
    """`_spread` of a tensor of ``axes`` axes read with the labels (batch, ``runs`` runs of positions, d)."""
    from tensor_engine.defn.run import _spread as spread
    labels = (term.B, *(term.Label(f"p{k}", term.POSITION) for k in range(runs)), term.feature(Graph().dim("d")))
    return spread(torch.zeros((2,) * axes), labels)


def _ranked(rank, axes=(0,)):
    """A `Reduction` over d naming ``axes`` of a tensor of ``rank`` axes."""
    return Reduction((Graph().dim("d"),), axes, 1, rank)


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


def _abstract_pair(node):
    from tensor_engine.primitives.dependence import Step
    return _Abstract(None, Step(None, context(), [], (), None, [], None, ()))._pair(node)


def _extent(known):
    from tensor_engine.defn.run import _Interpreter
    axis = term.Label("row", term.POSITION, extent=2 if known else "infer")
    return _Interpreter(None, [], None, None)._shape(axis)


NOT_CHECKS = {"tensor_engine.defn.bases:_extent.<locals>.leaf":
              "An unresolved extent returns an unknown base count, not a refusal.",
              "tensor_engine.defn.reads:_ix": "a predicate's wire expression, or None (sent without "
                                              "value data)"}


def _selected(record: bool):
    """`selection.applies` of a routed op, with its recorded ``eps`` kept or dropped."""
    g = Graph(positions=Mono.of(positions=1))
    d = g.dim("d", width=1)
    experts = g.dim("experts", base_size=8, experts=1, top=1)
    top = g.dim("top", base_size=2, top=1)
    x = g.input("x", d, encoding=DENSE)
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "a")
    g.route(scores, g.grouped(x, experts, d, "expert"), experts, top, "r")
    op = next(op for op in g.ops if op.kind == "route")
    parts = selection.selected_sum(term_for(of(op), op).out)
    op = op if record else replace(op, attrs={k: v for k, v in op.attrs.items() if k != "eps"})
    return selection.applies(op, parts)


def _attention(training: bool, axis=4, keys=None):
    """softmax, dropout, attend predicted in order: in training the mask leaves the attend's weights no row law."""
    g = Graph()
    heads = g.dim("heads")
    scores = g.input("s", (heads,), encoding=DENSE)
    scores.layout = ("batch", g.counts.seq, 4, heads)
    values = g.input("v", (heads, g.dim("d")), encoding=DENSE)
    out = g.attend(g.dropout(g.softmax(scores, "probs"), 0.1, "dropped"), values, "attn", key_count=keys)
    ctx = context(training=training, seq_len=4, notes={}, position_axis=lambda t: axis)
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
    """The scalar program of x + a recorded buffer, held fixed or moving between steps."""
    op, x = _two_inputs()
    return scalar.program(op, term.Defn(term.co("add", x, term.Buf(x.labels, recorded=[1.0, 2.0], moving=moving))))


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
    "tensor_engine.defn.laws:evaluate.<locals>.read": guards(_product, (lambda x, y: term.co("mul", x, y),), {
        (lambda x, y: term.co("mul", x, term.Buf(x.labels)),): FirstStepRefused,
        (lambda x, y: term.red("max", x.labels[-1:], x),): FirstStepRefused}),
    "tensor_engine.defn.laws:_even": guards(_product, (_relu, laws.opaque((1.0, 0.0)), laws.opaque((1.0, 0.0))),
                                            [(_relu, _drawn(), laws.opaque((1.0, 0.0)))], FirstStepRefused),
    # a read atom of uneven entries needs one profiled field per axis its labels name once, over positions alone
    "tensor_engine.defn.laws:_uneven": guards(_product, (_mul, _drawn(), laws.opaque((1.0, 0.0))), [
        (_mul, _drawn(scale=False), laws.opaque((1.0, 0.0))),
        (_mul, _drawn(sorts=(term.POSITION, term.KEY)), laws.opaque((1.0, 0.0))),
        (lambda x, y: _mul(replace(x, labels=x.labels[:1] + x.labels[2:]), y), _drawn(), laws.opaque((1.0, 0.0))),
        (_tabled(((OTHER_POSITION,), ONES)),),
        (_tabled(((term.P,), ONES), ((term.P,), ONES[:2])),)], FirstStepRefused),
    "tensor_engine.defn.laws:_table": guards(_product, (_tabled(((term.P,), ONES)),), [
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
    "tensor_engine.primitives.base:Primitive.first_step_profile": Plant(
        lambda: _profile(True), lambda: _profile(False)),
    "tensor_engine.torch_model:GraphModel.predicted_rms.<locals>.even": guards(
        _softmax_of, (False,), [(True,)], DerivationError),
    "tensor_engine.defn.laws:_positions": guards(_attention, (False,), [(False, None)], FirstStepRefused),
    "tensor_engine.defn.laws:_positions.<locals>.leaf": guards(
        _attention, (False, Mono()), [(False, Mono.of(width=1))], FirstStepRefused),
    "tensor_engine.defn.laws:_keys": guards(_attention, (False,), [(False, 4, 3)], FirstStepRefused),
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


def _step(fn: str, held: bool = True):
    """`Step.step` of leaf ``fn`` on an input; without ``held``, with a core holding no leaf."""
    g = Graph()
    x = g.input("x", g.dim("in"), encoding=DENSE)
    with mock.patch.object(core, "step_leaf", core.step_leaf if held else lambda fn: None):
        return Step.step(g, x, fn)


def _binding(fn: str, replaced: bool = False):
    """`scalar._binding` of ``fn`` on an input; ``replaced``: with tanh's executor registered under relu."""
    with mock.patch.dict(ACTIVATIONS, {"relu": ACTIVATIONS["tanh"]} if replaced else {}):
        return scalar._binding(term.co(fn, term.Input((), 0)))


def _unary_law(fn: str, termless: bool = False):
    """`base._unary` (required) of ``fn``: half of x (an interpreted map), x + y (two inputs) or tanh (a hand kernel);
    ``termless``: its primitive giving no term."""
    g = Graph()
    d = g.dim("d", width=1)
    xs = [g.input(name, d, encoding=DENSE) for name in ("x", "y")[:1 + (fn == "add")]]
    ports = [term.Input((term.B, term.P, term.feature(d)), i) for i in range(len(xs))]
    out = term.co("mul", *ports, term.Const((), 0.5)) if fn == "half" else term.co(fn, *ports)
    op = g.define(term.Defn(out), xs, "out").producer
    with mock.patch("tensor_engine.primitives.base.term_for", lambda *_: None) if termless else nullcontext():
        return _unary(of(op), op, required=True)


# a layout placing a dim twice or not at all has no labelling (an unplaced feature would go unread)
PLANTS = LAWS | {"tensor_engine.primitives.depth_stack:_lead": guards(
              _stack_lead, (False,), [(True,)], raises=DerivationError),
          "tensor_engine.defn.selection:applies": guards(_selected, (True,), [(False,)], DerivationError),
          # an unknown leaf has no rule; one the verified core holds no range for has no bound
          "tensor_engine.primitives.step:Step.step": tuple(replace(plant, core=True) for plant in guards(
              _step, ("positive",), [("sign",), ("positive", False)], raises=(ValueError, DerivationError))),
          "tensor_engine.graph:CountContext.check_multiple": guards(_multiple, (8,), [(9,)]),
          "tensor_engine.defn.pointwise:parameter_labels": guards(_broadcast, (1,), [(2,), (None,)], DerivationError),
          "tensor_engine.defn.pointwise:inputs": guards(_added, (slice(0, 1),), [(0,)], DerivationError),
          "tensor_engine.defn.term:_walk": guards(_cycle, (False,), [(True,)], raises=DerivationError),
          "tensor_engine.primitives.base:_unary": guards(_unary_law, ("half",), {
              ("add",): DerivationError, ("tanh",): DerivationError, ("half", True): NotImplementedError}),
          # an exported program without its transfer could not be replayed or carry its obligations
          "tensor_engine.defn.rules:InstructionRules.__post_init__": guards(
              lambda source: replace(Pointwise.rule_set, source=source), (Pointwise.rule_set.source,), [(None,)]),
          "tensor_engine.defn.scalar:_binding": (
              Plant(lambda: _binding("relu", replaced=True), lambda: _binding("relu"),
                    fired=lambda name: name is None, silent=lambda name: name == "relu"),
              Plant(lambda: _binding("leaky_relu@2"), lambda: _binding("leaky_relu@0.25"), raises=DerivationError)),
          # a refused binding reads as a replaced executor
          "tensor_engine.defn.scalar:_checked": Plant(
              lambda: scalar._checked(term.co("leaky_relu@2", term.Input((), 0))),
              lambda: scalar._checked(term.co("leaky_relu@0.25", term.Input((), 0))),
              fired=lambda name: name is None, silent=lambda name: name == "leaky_relu"),
          "tensor_engine.defn.reads:_wire.<locals>.ls": guards(
              _transition_wire, (None,), [("layout",)], DerivationError),
          "tensor_engine.defn.reads:_wire.<locals>.node": (
              *guards(_direction, (False,), [(True,), (None,)], raises=(DerivationError, TypeError)),
              *guards(_transition_wire, (None,), [("differential",), ("family",), ("missing",), ("unknown",)],
                      DerivationError)),
          "tensor_engine.defn.constants:_Abstract._pair": guards(
              _abstract_pair, (term.Const((), 1),),
              [(term.Slot(()),)], _UnsupportedTerm),
          "tensor_engine.rulecheck_fields:_projections.<locals>.record": guards(
              _projection_collision, (False,), [(True,)], ValueError),
          "tensor_engine.defn.run:_unrolled": guards(_shared_fibre, (3,), [(1,)], ValueError),
          "tensor_engine.defn.run:_Interpreter._shape": guards(_extent, (True,), [(False,)]),
          "tensor_engine.defn.run:_Interpreter._move": guards(
              _movement, (term.Aff(term.P, term.P),),
              [(term.Aff(term.P, term.P, kernel=(1, 1)),), (term.Aff(term.P, term.P, kernel=2),),
               (term.Drop(term.P),)]),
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
          # a reduction naming axes of no recorded rank, or an axis that does not hold the extent it names (the
          # kernel reduces exactly the named axes), has no labelling
          "tensor_engine.primitives.norm:_normalise": guards(
              lambda shape: _norm("e", axes=(1,), rank=2).executes_as([torch.ones(shape)], torch.ones(2), context()),
              ((2, 2),), [((1, 2, 2),)]),
          "tensor_engine.primitives.norm:_labels": guards(_norm, (), [
              ("e", "links", "e", (2,), 3), ("e", "links", "e", None, 3),
              ("ef", True, "", ()), ("ef", True, "e"), ("ef", "split", "f", None, None), ("ef", "split", "f", None, 4),
              ("ef", "split", "f", None, 6),
              # rank 1 below (batch, g.counts.seq, e, f): g.counts.seq, the one size-1 entry, drops one axis at most
              ("ef", True, "f", None, 1, "f")]),
          # a layout of another rank than the executed one, or axes placing a dim after the one it follows or too many
          # dims, place no features
          "tensor_engine.primitives.norm:_entries": guards(_norm, (), [("e", True), ("e", False, "ee", (2, 3)),
                                                                       ("ef", False, "e", (2,), 3, "f"),
                                                                       ("e", False, "e", (0,), 5),
                                                                       ("ef", False, "e", (1,), 5, "f")]),
          # a gain over dims the trailing executed axes do not hold has no labelling
          "tensor_engine.primitives.norm:_gain_labels": guards(_norm, (), [("ee", True, "e", (3,), 4, "o")]),
          # a tensor with more or fewer axes than the labels it is read with (no run among them, or two) has no reading
          "tensor_engine.defn.run:_spread": guards(_spread, (2,), [(3,), (1,), (4, 2)]),
          # reduction axes of no recorded rank, out of its range or not one per extent, or a trailing reduction wider than its
          # rank, name no executed axes
          "tensor_engine.graph:Reduction.__post_init__": guards(_ranked, (3,), [(None,), (0,), (3, (0, 1)), (0, None)]),
          # a count scaling with the batch that is not the batch's expression is no position count
          "tensor_engine.graph:Count.__post_init__": guards(Count, (Mono.of(position=1),),
                                                            [(Mono.of(batch=1),)]),
          # an input with fewer dims than the parameter side it reads has no labelling of that side
          "tensor_engine.primitives.linear:MatrixUse.defn": guards(_linear, (2,), [(1,)])}


def _product(leaf):
    from tensor_engine.defn.canonical import canonical
    return canonical(term.co("mul", leaf(), leaf())).fn == "sq"


PLANTS["tensor_engine.defn.canonical:same_factor"] = Plant(
    lambda: _product(lambda: term.Draw((), None)),
    lambda: _product(lambda: term.Input((), 0)))


def _selected_mass(rms, floor, rho=0.):
    g = Graph()
    m = term.feature(g.dim("m", base_size=4))
    scores = term.Input((term.B, term.P, m), 0)
    mask = term.Sel(scores.labels, scores, m, 2)
    selected = laws.Selected(mask, laws.opaque((rms, 0.)), True, floor)
    return selected.contract(laws.opaque((1., rho)), 1., context())


PLANTS["tensor_engine.defn.laws:Selected.contract"] = guards(
    _selected_mass, (1., None), [(0., 0.), (1., -2.), (1., 0., 1.), (1., 0.)], FirstStepRefused)


def _member_ports(repeated):
    g = Graph()
    d = g.dim("members", base_size=4)
    s = g.input("s", d, encoding=DENSE)
    v = g.input("v", (d, g.dim("f")), encoding=DENSE)
    op = g.route(s, v, d, g.dim("k", base_size=2), "route", normalize=False).producer
    if repeated:
        op = replace(op, inputs=(s, s))
    return laws.evaluate(term_for(of(op), op).out, op, [laws.opaque((1., 0.))] * 2, context())


def _origin_keys(width, declared):
    g = Graph()
    d = g.dim("d", base_size=4)
    q, k, v = (g.input(name, d, encoding=DENSE) for name in ("q", "k", "v"))
    a = g.contract(q, k, d, "first", key_count=2)
    b = g.contract(q, v, d, "second", key_count=declared)
    op = g.softmax(g.add(a, b, "sum"), "p", mask="none", key_count=2).producer
    return laws.score_key_counts(op, context(position_axis=lambda source: width if source is v else 2))


PLANTS["tensor_engine.defn.laws:_selected"] = guards(_member_ports, (False,), [(True,)], FirstStepRefused)
PLANTS["tensor_engine.defn.laws:score_key_counts"] = guards(
    _origin_keys, (2, 2), [(1, 2), (1, 1)], FirstStepRefused)


def _unit_power(n):
    from tensor_engine import core
    from tensor_engine.defn import regions
    y = term.co("pow", term.Input((), 0), term.Const((), n))
    _, slope = core.chart_profile(y, False, False)
    regions._unit((y, slope), None)


PLANTS["tensor_engine.defn.regions:_unit"] = Plant(
    lambda: _unit_power(2**18), lambda: _unit_power(2), raises=DerivationError, core=True)
