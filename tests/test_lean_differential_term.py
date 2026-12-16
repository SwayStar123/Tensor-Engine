"""Differential test of a term's value and reverse-mode derivative (`formal/TensorEngine/Core/TermEval.lean`, evaluated
on Float by `primcheck_term`): on every op of `defn_corpus`'s graphs and `ADVERSARIAL` cases whose term the encoder
places and Lean finds `evaluable`, each node's Lean value is the one `defn/run.py`'s interpreter computes, and Lean's
`vjpInput` / `vjpLeaf` are `torch.autograd.grad` of the interpreted term, at float64 (summation-order rounding only:
`lean_runner.TOL`). Lean is fed the term through the shipped encoder (`defn.reads.valued`) and the inputs, leaves and
draws the interpreter used. Hand-built cases add a repeated operand, operands sharing a label, an empty batch and
extents 1 and 7. Excluded, each by its reason: a term with an unplaced or storage label (the encoder cannot place it),
one whose position run holds other than one axis or whose label is broadcast from a singleton (one Lean coordinate
per label cannot hold it); refused by Lean: a grouped statistic and a rescaled parameter gradient (no value sent)."""
import math
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from tensor_engine.defn import reads, term
from tensor_engine.defn.run import _Interpreter, _Value
from tensor_engine.graph import DENSE, Graph
from tensor_engine.primitives import of
from tests.defn_corpus import ADVERSARIAL, corpus, graph
from tests.lean_runner import TOL, decode, floats, run_exe, build_exe, requires_lean
from tests.lipschitz_harness import build
from tests.test_defn import KINDS

pytestmark = requires_lean
PRIMCHECK = "primcheck_term"
# The kinds whose terms the encoder places and `Valued.evaluable` accepts on the corpus, each checked on at least one op.
COVERED = ("act", "add", "attend", "bias", "dropout", "gain", "grouped", "lerp", "linear", "mix", "mul", "norm",
           "offset", "stop_gradient")
SUPPLIED = ("p", "f", "b")      # `reads._value` of a leaf whose data the environment supplies


@dataclass
class Case:
    """One op's Lean query and what the interpreter and autograd computed, flattened in the query's output order;
    ``parts`` names each segment of it."""
    kind: str
    name: str
    tokens: list
    expected: torch.Tensor
    parts: list


class Excluded(Exception):
    """An op whose values cannot be laid out over its term's labels."""


def _run(op, defn, xs, w, ctx, env=None):
    """Every node's value as `run.interpret` computes it (inputs and parameters first, then each node)."""
    interp = _Interpreter(op, xs, w, ctx, env)
    nodes = term.walk(defn.out)
    for t in nodes:
        if isinstance(t, (term.Input, term.Param)):
            interp.value(t)
    for t in nodes:
        interp.value(t)
    return interp, nodes


def _extents(interp, nodes, labels):
    """Each wire label's extent: the size of its axis on every node holding it (one axis each), a packed label's
    factors' product being its axis' size."""
    seen = {}
    for t in nodes:
        v = interp.value(t)
        for lab, n in v.axes:
            if n != 1:
                raise Excluded(f"label {lab.name} holds {n} axes")
        for (lab, _), size in zip(v.axes, v.tensor.shape, strict=True):
            seen.setdefault(lab, set()).add(size)
    if any(len(sizes) > 1 for sizes in seen.values()):
        raise Excluded("a label broadcast from a singleton")

    def extent(lab):
        if lab in seen:
            return next(iter(seen[lab]))
        try:
            return math.prod(interp._shape(lab))
        except ValueError:
            return 0        # on no node: no value reads it
    ext = {lab: extent(lab) for lab in labels}
    for lab in seen:
        if lab.packed and math.prod(ext[f] for f in lab.packed) != ext[lab]:
            raise Excluded(f"packed label {lab.name} is not its factors' product")
    return ext


def _laid_out(v, tensor, ext):
    """``tensor`` (shaped as the value ``v``) over the wire's labels of its node: packed axes unpacked, row-major."""
    shape = [k for (lab, _), size in zip(v.axes, tensor.shape) for k in ([ext[f] for f in lab.packed] or [size])]
    return tensor.reshape(shape).reshape(-1)


def prepare(op, defn, xs, w, ctx, seed=0):
    """The Lean query of an op Lean found evaluable, and the interpreter's values and autograd's cotangents."""
    wire, labels = reads.valued(op, defn)
    first, nodes = _run(op, defn, xs, w, ctx)
    supplied = [t for t in nodes if reads._value(t) in SUPPLIED]
    draws = [t for t in nodes if isinstance(t, term.Draw)]
    held = {id(t): _Value(first.value(t).tensor.detach().clone(), first.value(t).axes) for t in (*supplied, *draws)}
    grads = [t for t in nodes if reads._value(t) in ("p", "f")]
    for t in grads:
        held[id(t)].tensor.requires_grad_()
    leaves = [x.detach().clone().requires_grad_() for x in xs]
    interp, _ = _run(op, defn, leaves, w, ctx, held)
    ext = _extents(interp, nodes, labels)
    inputs = [t for t in nodes if isinstance(t, term.Input)]

    def flat(t, tensor=None):
        v = interp.value(t)
        return _laid_out(v, v.tensor if tensor is None else tensor, ext)

    root = interp.value(defn.out).tensor
    dy = torch.randn(root.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
    sources = [leaves[t.index] for t in inputs] + [held[id(t)].tensor for t in grads]
    # A root no source reaches (a stopped gradient) sends every source a zero cotangent.
    cotangents = torch.autograd.grad(root, sources, dy, allow_unused=True) if root.requires_grad else [None] * len(sources)
    cotangents = [torch.zeros_like(s) if c is None else c for s, c in zip(sources, cotangents)]
    data = [flat(t) for t in (*inputs, *supplied, *draws)] + [flat(defn.out, dy)]
    tokens = [*wire.split(), str(len(labels)), *(str(ext[lab]) for lab in labels),
              *(tok for d in data for tok in floats(d.detach()))]
    parts = [(f"node {k} ({type(t).__name__})", flat(t)) for k, t in enumerate(nodes)]
    parts += [(f"vjpInput {t.index}", flat(t, c)) for t, c in zip(inputs, cotangents)]
    parts += [(f"vjpLeaf {type(t).__name__}", flat(t, c)) for t, c in zip(grads, cotangents[len(inputs):])]
    expected = torch.cat([p.detach() for _, p in parts]) if parts else torch.zeros(0, dtype=torch.float64)
    return Case(op.kind, op.output.name, tokens, expected, [(what, p.numel()) for what, p in parts])


def evaluate(ops):
    """(op, defn, xs, w, ctx) -> its checked `Case` (with Lean's answer as ``case.got``) or why it is excluded."""
    exe = build_exe(PRIMCHECK)
    wires = [None if reads._unplaced(defn) else reads.valued(op, defn)[0] for op, defn, *_ in ops]
    verdicts = iter(run_exe(exe, [w for w in wires if w is not None]))
    results = []
    for (op, defn, xs, w, ctx), wire in zip(ops, wires):
        if wire is None:
            results.append("an unplaced or storage label")
            continue
        verdict = next(verdicts)
        if verdict == "error: the term is not evaluable":
            results.append("not evaluable")
            continue
        assert verdict == "error: unexpected end of input", (op.kind, verdict)
        try:
            results.append(prepare(op, defn, xs, w, ctx))
        except Excluded as e:
            results.append(str(e))
    cases = [r for r in results if isinstance(r, Case)]
    for case, line in zip(cases, run_exe(exe, [" ".join(c.tokens) for c in cases])):
        assert not line.startswith("error"), (case.kind, case.name, line)
        case.got = decode(line) if line else torch.zeros(0, dtype=torch.float64)
    return results


def compare(case):
    assert case.got.shape == case.expected.shape, (case.kind, case.name, case.got.shape, case.expected.shape)
    start = 0
    for what, n in case.parts:
        torch.testing.assert_close(case.got[start:start + n], case.expected[start:start + n], rtol=TOL, atol=TOL,
                                   equal_nan=True, msg=lambda m: f"{case.kind} {case.name} {what}: {m}")
        start += n


def _corpus_ops():
    ops = []
    for name, (make, base, inputs) in corpus(KINDS).items():
        g = graph(make)
        own = {n: d.base_size for n, d in g.dims.items() if d.base_size is not None}
        model = build(g, base=own if base is None else base)
        model.tape = []
        torch.manual_seed(1)
        model(None, inputs=inputs(model))
        for op, layer, xs, _ in model.tape:
            defn = of(op).defn(op)
            if defn is not None:
                w = None if op.param is None else model.used_parameter(op, layer).detach()
                ctx = replace(model.ctx, buffer=lambda n, layer=layer: model.fixed_buffer(n, layer))
                ops.append((op, defn, xs, w, ctx))
    for make in ADVERSARIAL.values():
        op, xs, w = make()
        ops.append((op, of(op).defn(op), xs, w, _ctx()))
    return ops


def _ctx(factor=1.0):
    return SimpleNamespace(dtype=torch.float64, factor=lambda op: factor, size=lambda d: d.base_size, ratios={},
                           buffer=lambda n: None, training=True)


@pytest.fixture(scope="module")
def corpus_ops():
    return _corpus_ops()


@pytest.fixture(scope="module")
def checked(corpus_ops):
    return evaluate(corpus_ops)


def test_every_evaluable_corpus_op_has_the_interpreters_values_and_autograds_cotangents(checked):
    """`Valued.values`, `vjpInput` and `vjpLeaf` are `defn/run.py`'s values and torch autograd's cotangents on every
    corpus op Lean evaluates."""
    cases = [r for r in checked if isinstance(r, Case)]
    assert cases
    for case in cases:
        compare(case)


def test_the_check_covers_the_pinned_kinds(checked):
    """The kinds Lean evaluates on the corpus stay evaluated: a refusal of any of them fails here."""
    assert set(COVERED) <= {r.kind for r in checked if isinstance(r, Case)}


def _ungroupable(defn):
    """A grouped statistic or a rescaled parameter gradient: values `Core/TermEval` does not compute."""
    return any(isinstance(t, term.Red) and t.groups != 1 or isinstance(t, term.Param) and t.differential is not None
               for t in term.walk(defn.out))


def test_a_grouped_statistic_is_refused_not_evaluated_ungrouped(corpus_ops, checked):
    """The encoder sends a grouped `Red` (GroupNorm's) with no value, so Lean refuses its term."""
    grouped = [r for (op, defn, *_), r in zip(corpus_ops, checked) if _ungroupable(defn)]
    assert grouped and set(grouped) == {"not evaluable"}


def test_a_parameter_with_a_rescaled_gradient_is_refused():
    """`run.py` rescales a `Param.differential`'s gradient and `vjpLeaf` does not: the encoder sends it no value."""
    op, defn, xs, w, ctx = _shared()
    out = defn.out
    rescaled = term.ein(out.labels, *out.args[:2], replace(out.args[2], differential=term.Fac()), out.args[3])
    assert evaluate([(op, term.Defn(rescaled), xs, w, ctx)]) == ["not evaluable"]


def _linear(batch, seq, d, e, factor=1.0):
    g = Graph()
    op = g.linear(g.input("x", g.dim("d", base_size=d), encoding=DENSE), g.dim("e", base_size=e), "W").producer
    x = torch.randn(batch, seq, d, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    return op, [x], torch.randn(e, d, dtype=torch.float64, generator=torch.Generator().manual_seed(4)), _ctx(factor)


def _norm(batch, seq, d):
    g = Graph()
    op = g.norm(g.input("x", g.dim("d", base_size=d), encoding=DENSE), "n", eps=0.25).producer
    x = torch.randn(batch, seq, d, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    w = torch.randn(d, dtype=torch.float64, generator=torch.Generator().manual_seed(6))
    return op, [x], w, _ctx()


def _shipped(op, xs, w, ctx):
    return op, of(op).defn(op), xs, w, ctx


def _square():
    """x * x as one ein whose two operands are the same node."""
    g = Graph()
    d = g.dim("d", base_size=7)
    op = g.act(g.input("x", d, encoding=DENSE), "relu").producer
    x = term.Input((term.B, term.P, term.feature(d)), 0)
    xs = [torch.randn(2, 3, 7, dtype=torch.float64, generator=torch.Generator().manual_seed(7))]
    return op, term.Defn(term.ein(x.labels, x, x)), xs, None, _ctx()


def _shared():
    """sum_d x_d x_d W_ed: a repeated operand and a parameter sharing the summed label."""
    op, xs, w, ctx = _linear(2, 3, 5, 3, factor=0.5)
    d, e = (term.feature(t.dims[0]) for t in (op.inputs[0], op.output))
    x = term.Input((term.B, term.P, d), 0)
    out = term.ein((term.B, term.P, e), x, x, term.Param((e, d)), term.Fac())
    return op, term.Defn(out), xs, w, ctx


HAND = {"repeated_operand": _square, "repeated_operand_and_shared_summed_label": _shared,
        "empty_batch_linear": lambda: _shipped(*_linear(0, 3, 4, 2)),
        "empty_batch_norm": lambda: _shipped(*_norm(0, 2, 5)),
        "unit_and_prime_extents_linear": lambda: _shipped(*_linear(1, 1, 7, 1, factor=0.25)),
        "prime_extents_norm": lambda: _shipped(*_norm(3, 1, 7))}


@pytest.mark.parametrize("name", HAND)
def test_a_hand_built_case_has_the_interpreters_values_and_autograds_cotangents(name):
    """`Core/TermEval` = `defn/run.py` and torch autograd on a repeated operand, a shared summed label, an empty batch
    (zero rows: the parameter's cotangent is an empty sum) and extents 1 and 7."""
    (result,) = evaluate([HAND[name]()])
    assert isinstance(result, Case), result
    compare(result)
