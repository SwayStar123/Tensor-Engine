"""`Core/TermEval`'s values and reverse-mode derivative (`primcheck_term`, Float) are `defn/run.py`'s values and
`torch.autograd.grad` of the interpreted term (float64, `lean_runner.TOL`): on every corpus and `ADVERSARIAL` op Lean
evaluates, fed through the shipped encoder (`defn.reads.valued`) with the data the interpreter used, and on hand-built
cases (a repeated operand, a shared summed label, an empty batch, extents 1 and 7). Every op not evaluated is pinned
with its reason (`EXCLUDED`)."""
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
from tests.lean_runner import TOL, build_exe, floats, record_checked, requires_lean, run_exe, runner
from tests.lipschitz_harness import build
from tests.test_defn import KINDS

pytestmark = requires_lean
PRIMCHECK = "primcheck_term"
EXCLUDED = {
    "adversarial/norm_channel_and_positions_without_a_layout": "label p2 holds 2 axes",
    "adversarial/norm_middle_position_axes_of_five": "label p2 holds 2 axes",
    "attention/probs": "not evaluable: masked",
    "attention_window/scaled_dot_product_attention_mask": "not evaluable: masked",
    "channels/bias": "not evaluable: move",
    "concat": "not evaluable: move",
    "conformance_delta_rule/decay": "not evaluable: co bounded_decay",
    "conformance_depth_push/act0": "not evaluable: co gelu",
    "conformance_depth_push/act1": "not evaluable: co gelu",
    "conformance_depth_push/probs0": "not evaluable: masked",
    "conformance_depth_push/probs1": "not evaluable: masked",
    "conformance_depth_push/read_attn1": "not evaluable: move",
    "conformance_depth_push/read_mlp0": "not evaluable: move",
    "conformance_depth_push/read_mlp1": "not evaluable: move",
    "conformance_depth_read/act0": "not evaluable: co gelu",
    "conformance_depth_read/act1": "not evaluable: co gelu",
    "conformance_depth_read/probs0": "not evaluable: masked",
    "conformance_depth_read/probs1": "not evaluable: masked",
    "conformance_depth_read/read_attn1": "not evaluable: move",
    "conformance_depth_read/read_mlp0": "not evaluable: move",
    "conformance_depth_read/read_mlp1": "not evaluable: move",
    "conformance_depth_stack/act0": "not evaluable: co gelu",
    "conformance_depth_stack/act1": "not evaluable: co gelu",
    "conformance_depth_stack/probs0": "not evaluable: masked",
    "conformance_depth_stack/probs1": "not evaluable: masked",
    "conformance_depth_stack/read_attn1": "not evaluable: move",
    "conformance_depth_stack/read_mlp0": "not evaluable: move",
    "conformance_depth_stack/read_mlp1": "not evaluable: move",
    "conformance_feature_softmax/shared_h": "not evaluable: co softplus",
    "conformance_keymask/far": "not evaluable: sel",
    "conformance_keymask/grouped": "not evaluable: sel",
    "conformance_keymask/near": "not evaluable: masked",
    "conformance_keymask/selector": "not evaluable: pred",
    "conformance_route/scores": "not evaluable: co sqrt_softplus",
    "conformance_route/shared_h": "not evaluable: co softplus",
    "conformance_scan/cumprod_positions": "not evaluable: red",
    "conformance_score_bias/probs": "not evaluable: masked",
    "conformance_sink_softmax/probs": "not evaluable: masked",
    "conformance_spatial_pool/max_pool": "not evaluable: move",
    "conformance_spatial_transform/crop_pad": "not evaluable: move",
    "contract_over_two/p": "not evaluable: masked",
    "contract_over_two/p_single": "not evaluable: masked",
    "coordinatewise/b": "not evaluable: move",
    "deep/act": "not evaluable: co gelu",
    "deep/probs": "not evaluable: masked",
    "delta_rule": "not evaluable: slot",
    "delta_rule_channel_False_False/decay": "not evaluable: co bounded_decay",
    "delta_rule_channel_True_True/decay": "not evaluable: co bounded_decay",
    "delta_rule_head_False_True/decay": "not evaluable: co bounded_decay",
    "depth_push": "not evaluable: move",
    "depth_random/act0": "not evaluable: co gelu",
    "depth_random/act1": "not evaluable: co gelu",
    "depth_random/probs0": "not evaluable: masked",
    "depth_random/probs1": "not evaluable: masked",
    "depth_random/read_attn1": "not evaluable: move",
    "depth_random/read_mlp0": "not evaluable: move",
    "depth_random/read_mlp1": "not evaluable: move",
    "depth_stack": "not evaluable: fold",
    "gpt/act0": "not evaluable: co gelu",
    "gpt/act1": "not evaluable: co gelu",
    "gpt/probs0": "not evaluable: masked",
    "gpt/probs1": "not evaluable: masked",
    "group_columns/p": "not evaluable: masked",
    "group_rows/p": "not evaluable: masked",
    "head_selection/shown": "not evaluable: sel",
    "head_selection_one/shown": "not evaluable: sel",
    "head_selection_over/shown": "not evaluable: sel",
    "hyper_residual": "not evaluable: fold",
    "linear_dim_lead/W": "label p holds 0 axes",
    "linear_dim_lead/a": "label p holds 0 axes",
    "linear_dim_lead/h": "label p holds 0 axes",
    "loaded_tables/gain": "not evaluable: table",
    "loaded_tables/selected": "not evaluable: table",
    "loaded_tables/shift": "not evaluable: table",
    "modern/k_rope": "not evaluable: co pow",
    "modern/probs": "not evaluable: masked",
    "modern/q_rope": "not evaluable: co pow",
    "moves/adaptive_max": "not evaluable: masked",
    "moves/mapped": "not evaluable: table",
    "moves/max": "not evaluable: move",
    "moves/padded": "not evaluable: move",
    "norm_gains/a": "not evaluable: co clamp",
    "normalized/act": "not evaluable: co gelu",
    "normalized/probs": "not evaluable: masked",
    "parallel_block/k_rope": "not evaluable: co pow",
    "parallel_block/q_rope": "not evaluable: co pow",
    "parallel_block/window": "not evaluable: masked",
    "partial_group/far": "not evaluable: sel",
    "partial_group/grouped": "not evaluable: sel",
    "partial_group/near": "not evaluable: masked",
    "partial_group/selector": "not evaluable: pred",
    "pool": "not evaluable: move",
    "residual": "not evaluable: fold",
    "rotary/inverse": "not evaluable: co pow",
    "rotary/plain": "not evaluable: co pow",
    "route": "not evaluable: sel",
    "scalar_maps/fixed": "not evaluable: co clamp",
    "scalar_maps/gelu_tanh": "not evaluable: co gelu_tanh",
    "scalar_maps/hardsigmoid": "not evaluable: co hardsigmoid",
    "scalar_maps/hardswish": "not evaluable: co hardswish",
    "scalar_maps/leaky_relu(fixed)": "not evaluable: co leaky_relu@0.125",
    "scalar_maps/relu6": "not evaluable: co relu6",
    "scans/product": "not evaluable: red",
    "score_bias": "not evaluable: pred",
    "shortconv": "not evaluable: move",
    "sink_window/window": "not evaluable: pred",
    "slice_two_positions/W": "label p holds 2 axes",
    "softmax_one/p": "not evaluable: masked",
    "stream": "not evaluable: fold",
    "stream_map": "not evaluable: fold",
    "tables/scale_False": "not evaluable: table",
    "tables/scale_True": "not evaluable: table",
    "tables/shift": "not evaluable: table",
    "traced_batch_norm_2d/bn.bias": "label p holds 2 axes",
    "traced_batch_norm_2d/bn.weight": "label p2 holds 2 axes",
    "traced_batch_norm_2d/bn2.bias": "label p holds 2 axes",
    "traced_batch_norm_2d/bn2.weight": "label p2 holds 2 axes",
    "traced_batch_norm_2d/relu": "label p holds 2 axes",
    "traced_batch_norm_2d/relu_1": "label p holds 2 axes",
    "traced_gpt/gelu": "not evaluable: co gelu",
    "traced_gpt/gelu_1": "not evaluable: co gelu",
    "traced_gpt/getitem_10": "not evaluable: move",
    "traced_gpt/getitem_11": "not evaluable: move",
    "traced_gpt/getitem_12": "not evaluable: move",
    "traced_gpt/getitem_4": "not evaluable: move",
    "traced_gpt/getitem_5": "not evaluable: move",
    "traced_gpt/getitem_6": "not evaluable: move",
    "traced_gpt/scaled_dot_product_attention_1_probs": "not evaluable: masked",
    "traced_gpt/scaled_dot_product_attention_probs": "not evaluable: masked",
    "traced_group_norm/bn.bias": "label p holds 2 axes",
    "traced_group_norm/bn.weight": "not evaluable: red",
    "traced_group_norm/bn2.bias": "label p holds 2 axes",
    "traced_group_norm/bn2.weight": "not evaluable: red",
    "traced_group_norm/relu": "label p holds 2 axes",
    "traced_group_norm/relu_1": "label p holds 2 axes",
    "traced_l2_over_batch/normalize": "not evaluable: co clamp",
    "traced_strided_conv/conv.weight": "a label broadcast from a singleton",
    "transformer/probs0": "not evaluable: masked",
    "transformer/probs1": "not evaluable: masked",
    "zero": "not evaluable: shape",
}
"""``case/op`` or a kind none of whose ops is evaluated -> why it is not (`excluded`)."""
# A zero row at eps 0: 0 * rsqrt 0 is NaN in torch and on Float alike (over ℝ, `Core/TermEval` divides by 0 to 0).
ZERO_ROWS = ("adversarial/norm_one_of_two_position_axes", "adversarial/norm_zero_row_of_a_position_axis")
NOT_EVALUABLE = "error: the term is not evaluable"
SUPPLIED = ("p", "f", "b")      # `reads._value` of a leaf whose data the environment supplies


def _tag(t):
    """`reads._value` of a node (a leaf's tag does not read label indices)."""
    return reads._value(t, lambda lab: 0)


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
    """Each wire label's extent: the size of its axis on every node holding it (one axis each)."""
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
    return {lab: extent(lab) for lab in labels}


def prepare(op, defn, xs, w, ctx, seed=0):
    """The Lean query of an op Lean found evaluable, and the interpreter's values and autograd's cotangents."""
    wire, labels = reads.valued(op, defn)
    first, nodes = _run(op, defn, xs, w, ctx)
    supplied = [t for t in nodes if _tag(t) in SUPPLIED]
    draws = [t for t in nodes if isinstance(t, term.Draw)]
    held = {id(t): _Value(first.value(t).tensor.detach().clone(), first.value(t).axes) for t in (*supplied, *draws)}
    grads = [t for t in nodes if _tag(t) in ("p", "f")]
    for t in grads:
        held[id(t)].tensor.requires_grad_()
    leaves = [x.detach().clone().requires_grad_() for x in xs]
    interp, _ = _run(op, defn, leaves, w, ctx, held)
    ext = _extents(interp, nodes, labels)
    inputs = [t for t in nodes if isinstance(t, term.Input)]

    def flat(t, tensor=None):
        return (interp.value(t).tensor if tensor is None else tensor).reshape(-1)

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
        if verdict.startswith(NOT_EVALUABLE):
            results.append("not evaluable: " + verdict.split(": ")[-1])
            continue
        assert verdict == "error: unexpected end of input", (op.kind, verdict)
        try:
            results.append(prepare(op, defn, xs, w, ctx))
        except Excluded as e:
            results.append(str(e))
    cases = [r for r in results if isinstance(r, Case)]
    outputs = runner(PRIMCHECK)([c.tokens for c in cases], timeout=300, labels=[(c.kind, c.name) for c in cases])
    for case, out in zip(cases, outputs, strict=True):
        case.got = out
    return results


def compare(case, nan=False):
    assert case.got.shape == case.expected.shape, (case.kind, case.name, case.got.shape, case.expected.shape)
    start = 0
    for what, n in case.parts:
        torch.testing.assert_close(case.got[start:start + n], case.expected[start:start + n], rtol=TOL, atol=TOL,
                                   equal_nan=nan, msg=lambda m: f"{case.kind} {case.name} {what}: {m}")
        start += n
    assert start == case.got.numel()


def _instruction(node):
    if isinstance(node, term.Co):
        return term.Co, node.fn
    if isinstance(node, term.Red):
        return term.Red, node.how
    if isinstance(node, term.Move):
        return term.Move, type(node.ix)
    return type(node)


def _replay_outputs(ops, cases):
    """Replay the smallest checked wire (input + output words) exercising each instruction on nonempty data.

    Lean reinterprets and serializes every node and cotangent again for the mutation audit. Only the audit
    needs this subset; the differential compares the entire corpus. The hand-built edge cases replay separately.
    """
    seen, outputs = set(), []
    for key in sorted(cases, key=lambda k: len(cases[k].tokens) + cases[k].got.numel()):
        case = cases[key]
        nodes = term.walk(ops[key][1].out)
        # prepare emits one value segment per node before the cotangents, in walk order.
        used = {_instruction(t) for t, (_, size) in zip(nodes, case.parts[:len(nodes)], strict=True) if size}
        if used - seen:
            outputs.append(case.got)
            seen.update(used)
    return outputs


def _corpus_ops():
    """``case/op`` -> (op, its term, inputs, parameter, ctx), each op at its first run in the case's model."""
    ops = {}
    for name, (make, base, inputs) in corpus(KINDS).items():
        g = graph(make)
        own = {n: d.base_size for n, d in g.dims.items() if d.base_size is not None}
        model = build(g, base=own if base is None else base)
        model.tape = []
        torch.manual_seed(1)
        model(None, inputs=inputs(model))
        for op, layer, xs, _ in model.tape:
            defn = of(op).defn(op)
            if defn is not None and f"{name}/{op.output.name}" not in ops:
                w = None if op.param is None else model.used_parameter(op, layer).detach()
                ctx = replace(model.ctx, buffer=lambda n, layer=layer, model=model: model.fixed_buffer(n, layer))
                ops[f"{name}/{op.output.name}"] = (op, defn, xs, w, ctx)
    for name, make in ADVERSARIAL.items():
        op, xs, w = make()
        ops[f"adversarial/{name}"] = (op, of(op).defn(op), xs, w, _ctx())
    return ops


def excluded(ops, results):
    """Each op not evaluated with its reason: by kind where no op of the kind is evaluated for one reason, else by op."""
    reasons = {}
    for (key, (op, *_)), r in zip(ops.items(), results):
        reasons.setdefault(op.kind, {})[key] = None if isinstance(r, Case) else r
    pins = {}
    for kind, by_op in reasons.items():
        if None not in by_op.values() and len(set(by_op.values())) == 1:
            pins[kind] = next(iter(by_op.values()))
        else:
            pins |= {key: r for key, r in by_op.items() if r is not None}
    return pins


def _ctx(factor=1.0):
    return SimpleNamespace(dtype=torch.float64, factor=lambda op: factor, size=lambda d: d.base_size, ratios={},
                           buffer=lambda n: None, training=True)


@pytest.fixture(scope="module")
def corpus_ops():
    return _corpus_ops()


@pytest.fixture(scope="module")
def checked(corpus_ops):
    return evaluate(list(corpus_ops.values()))


def test_every_evaluable_corpus_op_has_the_interpreters_values_and_autograds_cotangents(corpus_ops, checked):
    """`Valued.valuesWith` and `cotangentsWith` are `defn/run.py`'s values and torch autograd's cotangents on every
    corpus op Lean evaluates."""
    cases = {key: r for key, r in zip(corpus_ops, checked) if isinstance(r, Case)}
    assert cases
    for key, case in cases.items():
        compare(case, nan=key in ZERO_ROWS)
    assert all(cases[key].expected.isnan().any() for key in ZERO_ROWS)
    record_checked(_replay_outputs(corpus_ops, cases))


def test_every_op_not_evaluated_is_pinned_with_its_reason(corpus_ops, checked):
    """No op drops out of the check, or joins it, unnoticed: the ops not evaluated, with their reasons, are `EXCLUDED`."""
    assert excluded(corpus_ops, checked) == EXCLUDED


def _ungroupable(defn):
    """A grouped statistic or a rescaled parameter gradient: values `Core/TermEval` does not compute."""
    return any(isinstance(t, term.Red) and t.groups != 1 or isinstance(t, term.Param) and t.differential is not None
               for t in term.walk(defn.out))


def test_a_grouped_statistic_is_refused_not_evaluated_ungrouped(corpus_ops, checked):
    """The encoder sends a grouped `Red` (GroupNorm's) with no value, so Lean refuses its term."""
    grouped = [r for (op, defn, *_), r in zip(corpus_ops.values(), checked) if _ungroupable(defn)]
    assert grouped and set(grouped) == {"not evaluable: red"}


def test_a_parameter_with_a_rescaled_gradient_is_refused():
    """`run.py` rescales a `Param.differential`'s gradient and `vjpLeaf` does not: the encoder sends it no value."""
    op, defn, xs, w, ctx = _shared()
    out = defn.out
    rescaled = term.ein(out.labels, *out.args[:2], replace(out.args[2], differential=term.Fac()), out.args[3])
    assert evaluate([(op, term.Defn(rescaled), xs, w, ctx)]) == ["not evaluable: leaf"]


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
    """x * x as one ein whose two operands are the same node, on a relu op only for its dims (no shipped term is x*x)."""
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


def _hand(x, build, positions=1):
    """A term ``build(x, label)`` over the input x (labels b, then ``positions`` position labels, then a feature label
    per further axis, all of one dim a), on a relu op only for its dims; ``label(name, n)`` makes a position label of
    extent n (None: inferred)."""
    g = Graph()
    a = g.dim("a", base_size=x.shape[-1])
    dims = (a,) * (x.ndim - 1 - positions)
    op = g.act(g.input("x", dims, encoding=DENSE), "relu").producer
    x_ = term.Input((term.B, *term.positions(positions), *term.features(dims)), 0)
    return op, term.Defn(build(x_, lambda name, n="infer": term.Label(name, term.POSITION, extent=n))), [x], None, \
        _ctx()


def _window(batch):
    """A reversed, dilated, strided window, zero-padded on both sides."""
    def build(x, label):
        b, p, a = x.labels
        w, k = label("w"), label("k")
        return term.move((b, w, a, k), term.Aff(p, w, k, lo=2, hi=1, stride=2, dilation=2, kernel=3, reverse=True), x)
    return _hand(torch.randn(batch, 7, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(8)), build)


def _reindexed():
    """A slice with a negative step, a roll by a negative shift, a radix reshape."""
    def build(x, label):
        b, p, a = x.labels
        s, r, u, v = label("s"), label("r"), label("u", 2), label("v", 2)
        sliced = term.move((b, s, a), term.Gat(p, s, slice(None, None, -2)), x)
        rolled = term.move((b, r, a), term.Mod(s, r, shift=-1), sliced)
        return term.move((b, a, u, v), term.Radix((r,), (u, v)), rolled)
    return _hand(torch.randn(2, 8, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(9)), build)


def _tied():
    """A max over a repeated dim's second axis with ties (torch's amax splits the cotangent evenly), times
    where(fixed mask, x, |x|) at zeros of x."""
    x = torch.randint(-1, 2, (3, 4, 4), generator=torch.Generator().manual_seed(10)).to(torch.float64)
    assert ((x == x.amax(-1, keepdim=True)).sum(-1) > 1).any() and (x == 0).any()

    def build(x, label):
        b, a, a1 = x.labels
        picked = term.co("where", term.pred(("<=", a1, 1)), x, term.co("abs", x))
        return term.ein(x.labels, term.red("max", (a1,), x), picked)
    return _hand(x, build, positions=0)


def _masked():
    """x times a mask reading a table at a wrapped negative index, a float32 floor and an `and` of relations."""
    def build(x, label):
        b, a = x.labels
        table = ("table", (3, 1, 4, 1, 5), ("add", a, -2))
        mask = term.pred(("and", ("<", table, ("floor32", a, 0.7)), ("<=", a, 3)))
        return term.ein(x.labels, x, mask)
    return _hand(torch.randn(2, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(11)), build,
                 positions=0)


HAND = {"repeated_operand": _square, "repeated_operand_and_shared_summed_label": _shared,
        "reversed_dilated_window": lambda: _window(2), "reversed_dilated_window_empty_batch": lambda: _window(0),
        "negative_slice_negative_roll_radix": _reindexed, "tied_max_where_abs_at_zero": _tied,
        "table_floor32_and_mask": _masked,
        "empty_batch_linear": lambda: _shipped(*_linear(0, 3, 4, 2)),
        "empty_batch_norm": lambda: _shipped(*_norm(0, 2, 5)),
        "unit_and_prime_extents_linear": lambda: _shipped(*_linear(1, 1, 7, 1, factor=0.25)),
        "prime_extents_norm": lambda: _shipped(*_norm(3, 1, 7))}


@pytest.mark.parametrize("name", HAND)
def test_a_hand_built_case_has_the_interpreters_values_and_autograds_cotangents(name):
    """`Core/TermEval` = `defn/run.py` and torch autograd on a repeated operand, a shared summed label, an empty batch
    (zero rows: the parameter's cotangent is an empty sum), extents 1 and 7, and the moves', predicates' and max's
    edge cases."""
    (result,) = evaluate([HAND[name]()])
    assert isinstance(result, Case), result
    compare(result)
    record_checked([result.got])


def test_a_max_over_an_empty_box_is_an_error():
    """run.py's max over no entry is −∞, which no real is: `primcheck_term` refuses it rather than read a corner."""
    op, defn, *_ = _tied()
    wire, labels = reads.valued(op, defn)
    over = next(t for t in term.walk(defn.out) if isinstance(t, term.Red)).over
    tokens = [*wire.split(), str(len(labels)), *("0" if lab in over else "2" for lab in labels)]
    assert run_exe(build_exe(PRIMCHECK), [" ".join(tokens)]) == ["error: a max over an empty box"]
