"""The primitive registry (`tensor_engine.primitives`): one class per op kind holds all of that kind's knowledge."""
import math

import pytest

from tensor_engine import Assumptions, Mono, activations, primitives
from tensor_engine.objectives import CROSS_ENTROPY, Objective
from tensor_engine.assumptions import (RANDOM_BACKWARD_INDEPENDENCE, ROUTED_SIGN_COHERENCE,
                                       SUMMED_BACKWARD_NONCANCELLATION, TESTED_USE_NONCANCELLATION,
                                       TRAINED_RANDOM_BACKWARD_INDEPENDENCE, VANISHING_Z_DOT, GradientScale,
                                       declared_positions)
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE, Envelope
from tensor_engine.primitives.base import Primitive
from tensor_engine.rulelang import DIRECTIONS

from tensor_engine.model_zoo import models as M
from tests.models_pretrained import pretrained_mlp

REQUIRED = ("forward", "delta", "backward", "carried", "forward_zero", "backward_zero", "changes", "predict")


@pytest.fixture(scope="module")
def sample_ops():
    from tests.defn_corpus import corpus, graph
    from tests.test_defn_regions import _lift, c, co, t
    g, h, x = _lift()
    # The generic prediction audit needs a term with a known moment law.
    sample = g.define(t.Defn(co("mul", x, c(.5))), [h], "half").producer
    samples = {sample.kind: sample}
    for make, _, _ in corpus(primitives.KINDS).values():
        for op in graph(make).ops:
            samples.setdefault(op.kind, op)
        if samples.keys() == primitives.KINDS:
            break
    return samples


def _prediction(op):
    """One position and unit input moments, including the notes passed by a normalizer."""
    from tensor_engine.torch_ops import Context

    def extent(dim):
        return dim.base_size or 4

    ctx = Context(size=extent, base_size=extent, factor=lambda _: 1.0, init_scale=lambda _: 1.0,
                  multiplier=lambda _: 1.0, base_residuals=lambda _: 1, base_std={}, seq_len=1, batch=1)

    def predict(node):
        return primitives.of(node).predict(node, [(1.0, 0.0)] * len(node.inputs), ctx)

    for x in op.inputs:
        if x.producer and primitives.of(x.producer).normalisation(x.producer):
            predict(x.producer)
    return predict(op)


def test_a_dependent_gate_has_no_first_step_joint_law():
    from tensor_engine.errors import FirstStepRefused
    from tensor_engine.primitives.pointwise import conformance_graph
    with pytest.raises(FirstStepRefused, match="no moment law for dependent operands"):
        _prediction(conformance_graph().tensors["gate"].producer)


@pytest.mark.parametrize("kind", sorted(primitives.PRIMITIVES))
def test_every_primitive_defines_the_required_rules(kind, sample_ops):
    primitive = primitives.PRIMITIVES[kind]
    op = sample_ops.get(kind)
    assert primitive.kind == kind
    direct = type(primitive).run is not Primitive.run
    defined = type(primitive).defn is not Primitive.defn
    assert direct != defined, f"{kind} must supply exactly one kernel: run or the term's executes_as"
    z = [False] * len(op.inputs) if op else None
    pz = False if op and op.param else None
    for name in REQUIRED:
        if name in DIRECTIONS:
            assert primitive.defines(name)
        elif getattr(type(primitive), name) is getattr(Primitive, name):
            assert op is not None, f"{kind} does not define {name}"     # derived from its term, which needs a sample
            if name == "predict":
                rms, rho = _prediction(op)
                assert math.isfinite(rms) and math.isfinite(rho)
            elif name == "carried":
                assert primitive.carried(op) == op.inputs
            elif name == "init_parity":
                odd = {"source": -1}
                assert primitive.init_parity(op, [odd], None) == (odd if primitive.odd_slots(op) else {"source": 0})
            elif name == "forward_zero":
                assert isinstance(primitive.forward_zero(op, z, pz), bool)
            elif name == "backward_zero":
                inputs, weight = primitive.backward_zero(op, z, pz)
                assert len(inputs) == len(z) and all(isinstance(v, bool) for v in inputs)
                assert isinstance(weight, bool) if op.param else weight is None
            elif name == "changes":
                assert isinstance(primitive.changes(op, z, z, z, False, pz), bool)
            elif name == "carried":
                assert all(any(x is i for i in op.inputs) for x in primitive.carried(op))
            else:
                assert name == "run", f"{kind} does not define {name}"
    assert primitive.stream_role in (None, "start", "update")


def test_the_test_models_use_only_registered_kinds():
    graphs = [M.mlp(2), M.transformer(scale_heads=True, qk_norm=True, glu=True), M.hdit_graph(),
              M.deep_transformer(modern=True, tied=True), M.deep_transformer(stream="normalized", biases=True,
                                                                             pos_embed=True)]
    used = {op.kind for g in graphs for op in g.ops}
    assert used <= primitives.KINDS
    with pytest.raises(AssertionError):
        primitives.of(type("Op", (), {"kind": "unknown"})())


@pytest.mark.parametrize("fn", sorted(activations.ACTIVATIONS))
def test_declared_oddness_matches_the_executed_function(fn):
    import torch
    x = torch.randn(64, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    f = activations.resolve(activations.ACTIVATIONS[fn].torch)
    assert torch.allclose(f(-x), -f(x)) == activations.ACTIVATIONS[fn].odd


@pytest.mark.parametrize("fn", sorted(activations.ACTIVATIONS))
def test_a_declared_reflection_constant_matches_the_executed_function(fn):
    """f(x) + f(-x) is the declared constant where one is declared, and is not constant where none is (an odd function
    declares none: its 0 is `odd`'s)."""
    import torch
    x = torch.randn(64, dtype=torch.float64, generator=torch.Generator().manual_seed(0)) * 4
    a = activations.ACTIVATIONS[fn]
    f = activations.resolve(a.torch)
    found = f(x) + f(-x)
    constant = torch.allclose(found, found[:1].expand_as(found))
    assert (a.reflection is not None) == (constant and not a.odd)
    if a.reflection is not None:
        assert torch.allclose(found, torch.full_like(found, a.reflection))


@pytest.mark.parametrize("fn", sorted(activations.ACTIVATIONS))
def test_declared_monotonicity_and_sign_match_the_executed_function(fn):
    """On the function's domain (where its executed value is not NaN: sqrt's x >= 0)."""
    import torch
    y = activations.resolve(activations.ACTIVATIONS[fn].torch)(torch.linspace(-8, 8, 4001, dtype=torch.float64))
    y = y[~y.isnan()]
    steps = y.diff()
    assert bool((steps >= 0).all() or (steps <= 0).all()) == activations.ACTIVATIONS[fn].monotone
    assert bool((y >= 0).all() or (y <= 0).all()) == activations.ACTIVATIONS[fn].one_signed
    assert bool((y >= 0).all()) == activations.ACTIVATIONS[fn].nonnegative


@pytest.mark.parametrize("kind", sorted(primitives.PRIMITIVES))
def test_declared_claims_are_the_ones_the_module_reads(kind):
    """A primitive's ``claims`` are the claims its module imports (and so reads through its globals, where a test can
    patch them) and those its rule set reads by name from the claims package, and may add the claims the engine
    helpers of its rule set's nodes read (`claim_readers.evaluator_claims`: a `SumGains` reads `EQUICORRELATED_SUM`
    through `rules.sum_gains`)."""
    import sys

    from tensor_engine.claim_readers import evaluator_claims
    from tensor_engine.claims.core import Claim
    from tensor_engine import claims
    from tensor_engine.rulelang import walk
    primitive = primitives.PRIMITIVES[kind]
    module = sys.modules[type(primitive).__module__]
    held = {name for name, value in vars(module).items() if isinstance(value, Claim)}
    own_rules = "rule_set" in vars(type(primitive))     # an inherited rule set's claims are its owner's
    named, helped = set(held), set()
    if own_rules:
        named |= set(primitive.rule_set.claims())
        helped = set().union(*(evaluator_claims().get(type(n).__name__, ())
                               for _, roots in primitive.rule_set.roots() for r in roots for n in walk(r)))
    assert named <= set(primitive.claims) <= named | helped
    assert all(isinstance(getattr(claims, name), Claim) for name in primitive.claims)


def test_rules_expose_every_claim_they_read():
    """rules.py imports only its helpers' claims; every claim the rules read (`CLAIMS_USED`) is readable from it by
    name, the claims package's object (what tests patch)."""
    import re
    from pathlib import Path

    from tensor_engine import claims, rules
    source = (Path(rules.__file__)).read_text(encoding="utf-8")
    imported = set(re.search(r"from \.claims import \(([^)]*)\)", source).group(1).replace("\n", " ")
                   .replace(" ", "").split(",")) - {""}
    assert imported == set(rules.HELPER_CLAIMS)
    assert set(rules.HELPER_CLAIMS) <= set(primitives.CLAIMS_USED)
    assert all(getattr(rules, name) is getattr(claims, name) for name in primitives.CLAIMS_USED)


def test_a_derivation_reports_its_primitives_stated_assumptions():
    from tensor_engine import ADAM, derive_for
    from tensor_engine.primitives.softmax import SPREAD_ATTENTION
    stated = derive_for(M.deep_transformer(), ADAM, init_independent_of=("depth",)).stated
    assert SPREAD_ATTENTION in stated and len(stated) == len(set(stated))
    linear = derive_for(M.mlp(2), ADAM).stated
    assert TESTED_USE_NONCANCELLATION in linear

def _parallel_reuse(tied: bool):
    """A residual block whose branch reads one weight by two uses, neither upstream of the other (``tied``), or two
    weights."""
    from tensor_engine import Mono
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("hidden", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    m = g.norm(h, "ln")
    a = g.linear(m, n, "W")
    b = g.linear(g.act(m, "tanh", "t"), n, "W2", shared="W" if tied else None)
    h = g.residual(h, g.linear(g.act(g.add(a, b, "s"), "relu", "r"), d, "W_out"), "res")
    g.loss(g.linear(h, vocab, "head"))
    return g


def _two_streams():
    """A first stream's output ``a`` read by a second stream's block: W_a writes W_a a, W_s reads the second stream,
    both shared by its layers (`Graph.tie_depth`); ``a`` is computed before that stream and carries no use of W_a."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    first = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "first", depth=Mono.of(depth=1))
    first = g.residual(first, g.linear(g.norm(first, "ln1"), d, "W_1"), "res1")
    a = g.norm(first, "a")
    second = g.stream(g.linear(g.input("cond", vocab), d, "embed2"), "second", depth=Mono.of(depth=1))
    second = g.residual(second, g.linear(a, d, "W_a"), "res_a")
    second = g.residual(second, g.linear(g.norm(second, "ln2"), d, "W_s"), "res_s")
    g.loss(g.linear(g.norm(second, "ln_f"), vocab, "head"))
    g.tie_depth("W_a", "W_s")
    return g


def _block_linears(graph):
    from tensor_engine import roles
    return {op.output.name for b in roles.blocks(graph).values() for op in b.ops if op.kind == "linear"}


# case -> (graph, the uses whose input carries another use of their weight, read off how the graph is built)
Z_DOT_CASES = {
    "tied_roundtrip": (lambda: M.tied_roundtrip(True), lambda g: {"Wf"}),      # Wf reads stop_gradient(W^T c)
    "untied_roundtrip": (lambda: M.tied_roundtrip(False), lambda g: set()),
    "tied_head": (lambda: M.deep_transformer(tied=True), lambda g: {"unembed"}),   # reads the embedding's stream
    "tied_depth": (lambda: M.deep_transformer(tied_depth=True), _block_linears),   # every layer reuses the block
    "untied": (lambda: M.deep_transformer(), lambda g: set()),
    "parallel_reuse": (lambda: _parallel_reuse(True), lambda g: set()),   # tied, but neither use feeds the other
    "parallel_untied": (lambda: _parallel_reuse(False), lambda g: set()),
    # W_a reads the first stream, which no layer of its own block writes into; W_s reads its own block's stream
    "two_streams": (_two_streams, lambda g: {"W_s"}),
    # W_in trained, the layers after it pretrained (not drawn independently of the data)
    "pretrained": (pretrained_mlp, lambda g: {op.output.name for op in g.ops
                                              if op.kind == "linear" and op.param.name != "W_in"}),
}


@pytest.mark.parametrize("case", Z_DOT_CASES)
def test_forward_independence_readings_are_stated_where_an_input_may_depend_on_its_weight(case):
    """Vanishing Z-dot and random forward independence: stated for a random-init use exactly where its input carries
    another use of its weight (tied, or shared by the layers of its block); elsewhere W is drawn independently of x
    (`measurable.independent_of_weight`; the CLT reading itself is measured by tests/test_conformance.py
    `test_a_one_use_weight_holds_its_init_clt_reading_without_vanishing_z_dot`)."""
    from tensor_engine import ADAM, derive_for, measurable
    from tensor_engine.assumptions import RANDOM_FORWARD_INDEPENDENCE
    build, expected = Z_DOT_CASES[case]
    graph = build()
    d = derive_for(graph, ADAM)
    facts = measurable.analyse(graph)
    decided = {op.output.name for op in graph.ops if op.kind == "linear" and measurable.decided(op, facts)}
    for premise in (VANISHING_Z_DOT, RANDOM_FORWARD_INDEPENDENCE):     # the same certificate: x independent of W
        stated = {op.output.name for op in graph.ops
                  if op.kind == "linear" and premise in measurable.stated(op, facts)}
        assert stated == expected(graph)
        assert (premise in d.stated) == bool(stated)
        assert not decided & stated      # a use states it or records it derived, never both
        assert ({o.outcome for o in d.decided if o.name == premise.name} == {"derived"}) == bool(decided)


def test_an_undrawn_tied_weight_states_both_its_dependence_and_its_undrawn_init():
    """A constant init does not settle whether a use's input carries the weight: Wf reads W^T c with W constant, so it
    states vanishing Z-dot beside the undrawn init's reading."""
    from tensor_engine.assumptions import UNDRAWN_INIT_READING
    from tensor_engine.model_zoo.models import tied_roundtrip
    graph = tied_roundtrip(True)
    graph.params["W"].init_law = "const"
    op = next(op for op in graph.ops if op.output.name == "Wf")
    assert {VANISHING_Z_DOT, UNDRAWN_INIT_READING} <= set(primitives.of(op).stated(op))



@pytest.mark.parametrize("kind,bounds_stated", [
    ("gain", True), ("scale", False), ("zero_factor", True), ("inf_factor", True), ("nan_factor", True),
    ("table", True), ("nonzero_table", False), ("divided_table", False), ("buffer", True), ("add", False)])
def test_multiplier_bounds_are_stated_only_where_the_multipliers_scale_is_open(kind, bounds_stated):
    """A learned gain, a zero entry or a loaded table leaves them open; a constant factor or nonzero recorded
    entries fix them by construction."""
    from tensor_engine import ADAM, Graph, derive_for
    from tensor_engine.assumptions import LOADED_TABLE_ENTRIES, MULTIPLIER_SCALE_BOUNDS

    graph = Graph()
    width = graph.dim("width", width=1)
    x = graph.linear(graph.input("x", width, encoding="dense"), width, "W")
    if kind == "gain":
        y = graph.gain(x, "y", (width,))
    elif kind == "add":
        y = graph.add(x, x, "y")
    else:
        factors = {"zero_factor": 0.0, "inf_factor": math.inf, "nan_factor": math.nan}
        y = graph.scale(x, Mono(), "y", base_factor=factors.get(kind))
        if kind == "table":
            y.producer.attrs["table_value"] = [1, 0]
        elif kind in ("nonzero_table", "divided_table"):
            y.producer.attrs["table_value"] = [1, -0.5]
            y.producer.attrs["table_divide"] = kind == "divided_table"
        elif kind == "buffer":
            y.producer.attrs["buffer"] = "fixed_table"
    graph.loss(graph.linear(y, graph.dim("out"), "head"))
    d = derive_for(graph, ADAM)
    stated = d.stated
    assert (MULTIPLIER_SCALE_BOUNDS in stated) is bounds_stated
    derived = {o.outcome for o in d.decided if o.name == MULTIPLIER_SCALE_BOUNDS.name} == {"derived"}
    assert derived is (not bounds_stated and kind != "add")     # stated or recorded derived, never both
    assert (LOADED_TABLE_ENTRIES in stated) is (kind == "buffer")


def test_tensor_program_assumptions_follow_the_linear_readings_that_use_them():
    from tensor_engine import ADAM, Graph, derive_for
    from tensor_engine.assumptions import RANDOM_FORWARD_INDEPENDENCE

    def stated(kind):
        g = Graph()
        width, out = g.dim("width", width=1), g.dim("out")
        if kind == "activation":
            y = g.act(g.input("x", width, encoding="dense"), "relu", "y")
        elif kind == "lookup":
            y = g.linear(g.input("x", width), out, "W")
        elif kind == "conv":
            y = g.conv(g.input("x", width, encoding="dense"), out, g.dim("kernel"), "W")
        else:
            y = g.linear(g.input("x", width, encoding="dense"), out, "W", zero_init=kind == "zero")
        g.loss(y, CROSS_ENTROPY)
        return set(derive_for(g, ADAM).stated)

    # each layer is its weight's only use, so W is independent of its input
    assert all(VANISHING_Z_DOT not in stated(kind) for kind in ("dense", "conv", "lookup", "zero", "activation"))
    assert TESTED_USE_NONCANCELLATION in stated("zero")
    assert all(RANDOM_FORWARD_INDEPENDENCE not in stated(kind) for kind in ("dense", "conv", "lookup", "zero",
                                                                  "activation"))
    # each layer reads a graph input: no trained parameter's gradient passes through its backward
    assert all(s not in stated(kind) for kind in ("dense", "conv", "lookup", "zero")
               for s in (RANDOM_BACKWARD_INDEPENDENCE, SUMMED_BACKWARD_NONCANCELLATION))


def test_alignment_assumptions_reach_the_derivation_where_an_update_or_a_growing_sum_reads_them():
    """`UPDATE_INPUT_ALIGNMENT` where an aligned update (SGD) acts on its tested input, over any fan-in (its own action
    is attained under it, `positivity.OWN_UPDATE_READINGS`); a sign update's statements instead under Adam, over a
    growing fan-in only; neither for Muon's flat one; `ACTIVATION_ALIGNMENT` where a growing activation-change sum is
    read (attention's scores), under every optimizer, not over fixed fans."""
    from tensor_engine import ADAM, MUON, SGD, Graph, derive, derive_for
    from tensor_engine.assumptions import ACTIVATION_ALIGNMENT, UPDATE_INPUT_ALIGNMENT
    alignment = {ACTIVATION_ALIGNMENT, UPDATE_INPUT_ALIGNMENT, TESTED_USE_NONCANCELLATION}

    def fixed():
        g = Graph()
        a, b, c = g.dim("a"), g.dim("b"), g.dim("c")
        g.loss(g.linear(g.act(g.linear(g.input("x", a, encoding="dense"), b, "W1"), "relu", "h"), c, "W2"))
        return g

    def stated(graph, optimizer):
        return set(derive_for(graph, optimizer).stated) & alignment

    def frozen(graph):
        for name in list(graph.params):
            graph.freeze(name)
        return graph

    for optimizer, tested in ((SGD, {UPDATE_INPUT_ALIGNMENT}), (ADAM, {TESTED_USE_NONCANCELLATION}), (MUON, set())):
        assert stated(M.mlp(2), optimizer) == tested
        assert stated(M.attention_block(), optimizer) == tested | {ACTIVATION_ALIGNMENT}
        assert stated(fixed(), optimizer) == tested & {UPDATE_INPUT_ALIGNMENT}
    # nothing trained: no change is read, so nothing rests on its alignment
    assert ACTIVATION_ALIGNMENT not in derive(frozen(M.attention_block())).stated


def test_coherent_tied_linear_use_reports_the_clt_forward_assumption_of_its_remainder():
    """A coherent use's input beside its own rows is a CLT sum (`solve._forward`'s remainder): it rests on the vanishing
    Z-dot reading as any random-matrix forward does."""
    from tensor_engine import ADAM, derive_for
    from tensor_engine.assumptions import RANDOM_FORWARD_INDEPENDENCE
    g = M.deep_transformer(tied=True)
    derivation = derive_for(g, ADAM)
    readout = next(op for op in g.ops if op.output.name == "unembed")
    assert primitives.of(readout).stated(readout, derivation.assumptions) == (
        VANISHING_Z_DOT, RANDOM_FORWARD_INDEPENDENCE, TESTED_USE_NONCANCELLATION, declared_positions(Mono()))


def _carriers(graph, stated=None, optimizer=None, assumptions=Assumptions()):
    """The parameters `derive_for` attaches ``stated`` to (default Adam; default the random backward reading at the
    gradient scale), after checking the graph-level report."""
    from tensor_engine import ADAM, derive_for
    return _carried(derive_for(graph, optimizer or ADAM, assumptions), stated or _random_backward(assumptions))


def _random_backward(assumptions):
    """The random backward reading at ``assumptions``' gradient scale (`Stated.trained`)."""
    init = assumptions.gradient_scale == GradientScale.INIT
    return RANDOM_BACKWARD_INDEPENDENCE if init else TRAINED_RANDOM_BACKWARD_INDEPENDENCE


def _carried(derivation, stated):
    """`_carriers` of one derivation, for a graph read for more than one ``stated``. Stated with no carrier only as an
    attained row's reading, charged per op kind (`positivity.READINGS`: the attention mean rows' alignment)."""
    carry = {name for name, found in derivation.param_stated.items() if stated in found}
    assert (stated in derivation.stated) == bool(carry) or stated in _charged_readings(derivation.graph)
    return carry


# Known over-carries of `Rule.assumes`: carriers beyond the exact ones (an extra premise is sound if imprecise, a
# missing one a bug), each tied to its cause. A test fails once the engine drops one, so the list only shrinks.
EPS_EDGE = "eps edge: a step sized by eps alone reads its gradient's premises (a failure can only shrink the change)"
CROSSED_ROW = "change-row crossing: a rule reads every premise on the change rows it crosses, no per-term logs"
ROUTED_CLOSURE = "routed closure: an upper-side coherence failure reaches the router and readout through trained scales"
ROW_LOG = ("b242e7f327's regime logged on a carrier's gradient row: at training scale `solve.rests_on` "
           "lets each gradient row read its consumers' input changes, so it reaches every parameter whose gradient or "
           "change reads that carrier's step (parallel readouts too, via the loss gradient); whether they depend on it "
           "at leading order is not derived: a sound, possibly imprecise carry")
KINK_ROWS = ("the kink premise's rows: at training scale `solve.rests_on` lets gradient rows read their consumers' "
             "input changes (not an eps edge: the same under Lion), reaching the parameters reading the relu's change, "
             "parallel branches included; not derived at leading order: sound, possibly imprecise")
KINK_FLAG = ("a conservative kink flag: no init law propagates through the add whose summand pos_embed is zero-init, so "
             "`onset._singular_kinks` flags W_h's relu and states INIT_KINK_DENSITY on every param (ec0afb0a); sound")
BROAD = "broad export: an op premise no row logs sits on all its op's rows (`BROAD_PREMISE_EXPORT`)"
ZERO_SUMMAND = ("the sum's init reading states INIT_SUM_SEPARATION (`defn.rules.SumRules`, 06cdb37) whatever its "
                "summands' laws: with pos_embed zero at init the sum is the embedding itself and cannot cancel; sound")
OVER_CARRIES = {
    **{("attention", case, "contract"): ({"R", "W_v"}, EPS_EDGE)
       for case in ("self_attention", "causal", "growing_window", "blocks", "growing_topk")},
    **{("attention", case, "values"): ({"R", "W_k", "W_q"}, EPS_EDGE)
       for case in ("self_attention", "causal", "cross_attention", "growing_window", "blocks", "growing_topk")},
    ("attention", "cross_attention", "contract"): ({"R", "W_q", "W_v"}, EPS_EDGE),
    **{("attention", case, "contract"): ({"R", "W_k", "W_v"}, EPS_EDGE)
       for case in ("fixed_queries", "window_over_fixed_queries")},
    ("block", "contract"): ({"W_o", "W_v", "ln_f", "unembed"}, EPS_EDGE),
    ("block", "grown", "coefficient"): ({"W_o", "W_v", "ln_f", "unembed"}, EPS_EDGE),
    **{("block", grown, "values"): ({"W_k", "W_o", "W_q", "ln_f", "unembed"}, EPS_EDGE) for grown in ("grown", "fixed")},
    ("tested use", "fixed_fan_in"): ({"V"}, CROSSED_ROW),
    ("tested use swapped", "growing_fan_out"): ({"W"}, CROSSED_ROW),
    ("routed", "growing_member_fan_out"): ({"R", "router"}, ROUTED_CLOSURE),
    ("routed", "fixed_member_fan_out"): ({"B", "R", "router"}, ROUTED_CLOSURE),
    ("batch statistics", "batch_norm_1d"): ({"bn2.bias", "down.weight"}, BROAD),
    ("batch statistics", "batch_norm_2d"): ({"bn2.bias", "fc.weight"}, BROAD),
    ("batch statistics", "l2_over_batch"): ({"down.weight"}, BROAD),
    # premises (not parameters) on the embedding beyond the position table's sum: W_h's forward premises
    ("position table", "embed"): ({"random forward independence", "vanishing Z-dot"}, BROAD),
    ("position table", "embed", "kink"): ({"init kinks at bounded density"}, KINK_FLAG),
    ("position table", "embed", "init sum"): ({"init sum separation"}, ZERO_SUMMAND),
    ("carried relu", "u"): ({"R", "W", "n"}, EPS_EDGE),
    ("carried relu", "w"): ({"R", "U", "n"}, EPS_EDGE),
    ("carried relu", "kink", "u"): ({"R", "W", "n"}, KINK_ROWS),
    ("carried relu", "kink", "w"): ({"R", "U", "n"}, KINK_ROWS),
    # regimes logged on a carrier's gradient row (ROW_LOG)
    **{("readout chain", name): ({"R", "W"}, ROW_LOG)
       for name in ("trained random backward independence", "summed backward noncancellation")},
    ("readout chain", "derive", "trained random backward independence"): ({"R", "W"}, ROW_LOG),
    ("frozen W chain", "random"): ({"R"}, ROW_LOG),
    ("frozen W chain", "summed"): ({"R"}, ROW_LOG),
    **{("grown part", opt, "wide"): ({"R"}, ROW_LOG) for opt in ("SGD", "ADAM", "MUON")},
    **{("grown part", opt, "narrow"): ({"R", "W"}, ROW_LOG) for opt in ("SGD", "ADAM", "MUON")},
    ("grown part", "independent"): ({"R"}, ROW_LOG),
    ("replaced alignment", "SGD"): ({"R"}, ROW_LOG),
    ("grouped broadcast",): ({"W_e"}, ROW_LOG),
    ("repeated block",): ({"R"}, ROW_LOG),
    **{("short convolution", "alignment", zero_init, 1): ({"R", "S"}, ROW_LOG) for zero_init in (False, True)},
    ("short convolution", "tap", False, 1): ({"R", "S"}, ROW_LOG),
    **{("scan", scale): ({"R"}, ROW_LOG) for scale in ("init", "training")},
    ("mix values", True): ({"R", "Ww"}, ROW_LOG),
    **{("mix coefficient", cut): ({"R", "Wx"}, ROW_LOG) for cut in (None, "frozen", "stop_gradient")},
    ("mix coefficient", None, True): ({"R", "Wx"}, ROW_LOG),
    ("route score", True): ({"R", "W_e"}, ROW_LOG),
    ("hyper coefficient", True): ({"head", "ln_f"}, ROW_LOG),
    **{("hyper stream", name, frozen): (extra, ROW_LOG) for name, extra in (
        ("stream-gradient independence", {"S_head_pre", "W_head_pre", "head", "ln_f"}),
        ("coefficient-gradient independence", {"head", "ln_f"})) for frozen in (False, True)},
    ("routed experts", None): ({"C", "R", "expert", "router"}, ROW_LOG),
    ("routed experts", "frozen"): ({"C", "R", "expert", "router"}, ROW_LOG),
    ("routed experts", "stop_gradient"): ({"B", "C", "D", "R", "expert", "router"}, ROW_LOG),
    **{("routed grown", kind, ("adam", *case)): ({"R", "W", "router"}, ROW_LOG) for kind, case in (
        ("aligned", (("top",), ("top",))), ("aligned", (("experts", "top"), ("top",))),
        ("per block", (("experts", "top"), ("top",))), ("per block", (("experts", "top"), ())))},
}


def assert_carriers(found, expected, key):
    """Soundness: every ``expected`` (exact) carrier is ``found``; precision: the rest is ``key``'s recorded
    over-carry (`OVER_CARRIES`), none where none is recorded."""
    assert expected <= found, (key, expected - found)
    assert found - expected == OVER_CARRIES.get(key, (set(), None))[0], (key, found - expected)


def _charged_readings(graph) -> set:
    """The `positivity.READINGS` of the op kinds in ``graph``."""
    from tensor_engine.claims.positivity import READINGS
    kinds = {op.kind for op in graph.ops}
    return {reading for key, premises in READINGS.items() if key[0] in kinds for reading in premises}


def _readout_chain(cut=None, out_width=0, zero_init=True):
    """x -> V -> W -> tanh -> zero-init R: W^T g carries a coherent Z-dot term (g is built through R's grown part from
    tanh(W V x)), so V's gradient rests on the CLT reading of W^T g. ``cut``: V or W frozen, or V's output detached;
    ``out_width``: R's fan-out's width exponent (0: a fixed readout)."""
    from tensor_engine import Graph
    g = Graph()
    d_in, n, out = g.dim("in"), g.dim("hidden", width=1), g.dim("out", width=out_width)
    h = g.linear(g.input("x", d_in, encoding="dense"), n, "V")
    if cut == "stop_gradient":
        h = g.stop_gradient(h, "h_detached")
    g.loss(g.linear(g.act(g.linear(h, n, "W"), "tanh", "h"), out, "R", zero_init=zero_init), CROSS_ENTROPY)
    if cut in ("frozen", "frozen W"):
        g.freeze("V" if cut == "frozen" else "W")
    return g


@pytest.mark.parametrize("gradient_scale", ["init", "training"])
def test_random_backward_independence_rests_on_the_parameters_upstream_of_the_reading(gradient_scale):
    """Only V's gradient passes through W^T g; W's and R's do not (the use's own parameter is not upstream of it), and
    a zero-init R reads no random backward. Each scale states its own reading, and the other's on V: Adam's eps onset
    reading (`solve.eps_readings`) decides V's damped step at the other scale. V's gradient, summing those vectors,
    states their sums' noncancellation at both."""
    from tensor_engine import ADAM, derive_for

    assumptions = Assumptions(gradient_scale=gradient_scale)
    d = derive_for(_readout_chain(), ADAM, assumptions)
    other = TRAINED_RANDOM_BACKWARD_INDEPENDENCE if gradient_scale == "init" else RANDOM_BACKWARD_INDEPENDENCE
    for stated in (_random_backward(assumptions), SUMMED_BACKWARD_NONCANCELLATION, other):
        assert_carriers(_carried(d, stated), {"V"}, ("readout chain", stated.name))


def test_derive_reports_the_backward_regimes_without_an_optimizer():
    """`derive` (no optimizer) states the regimes a trained gradient's backward readings rest on."""
    from tensor_engine import derive
    d = derive(_readout_chain())
    assert TRAINED_RANDOM_BACKWARD_INDEPENDENCE in d.stated
    carried = {name for name, found in d.param_stated.items() if TRAINED_RANDOM_BACKWARD_INDEPENDENCE in found}
    assert_carriers(carried, {"V"}, ("readout chain", "derive", TRAINED_RANDOM_BACKWARD_INDEPENDENCE.name))


@pytest.mark.parametrize("cut", ["frozen", "stop_gradient"])
def test_random_backward_independence_is_not_stated_where_no_trained_gradient_passes(cut):
    from tensor_engine import ADAM, derive_for
    d = derive_for(_readout_chain(cut), ADAM)
    assert _carried(d, TRAINED_RANDOM_BACKWARD_INDEPENDENCE) == set()
    assert _carried(d, SUMMED_BACKWARD_NONCANCELLATION) == set()


def test_random_backward_independence_passes_a_frozen_parameter():
    """A frozen W still reads W^T g on V's gradient path; it carries nothing itself."""
    from tensor_engine import ADAM, derive_for
    d = derive_for(_readout_chain("frozen W"), ADAM)
    assert_carriers(_carried(d, TRAINED_RANDOM_BACKWARD_INDEPENDENCE), {"V"}, ("frozen W chain", "random"))
    assert_carriers(_carried(d, SUMMED_BACKWARD_NONCANCELLATION), {"V"}, ("frozen W chain", "summed"))


@pytest.mark.parametrize("optimizer, sign", [("SGD", False), ("ADAM", True), ("MUON", False)])
def test_backward_alignment_rests_on_the_parameters_upstream_of_a_grown_part(optimizer, sign):
    """R's grown part acts on g with the fans swapped, with the optimizer's update structure (aligned: SGD,
    claims.LINEAR_BACKWARD_ALIGNED; sign: Adam, with its tested-use conditions; flat: Muon): V's and W's gradients pass
    it when R's fan-out grows. A fixed readout sums a fixed number of terms: every structure reads the same, so R
    states it for neither (V still passes W's own grown part; the tested-use conditions are each use's own forward ones
    too)."""
    import tensor_engine
    from tensor_engine.assumptions import BACKWARD_ALIGNMENT
    opt = getattr(tensor_engine, optimizer)
    assert_carriers(_carriers(_readout_chain(out_width=1), BACKWARD_ALIGNMENT, opt), {"V", "W"},
                    ("grown part", optimizer, "wide"))
    d = tensor_engine.derive_for(_readout_chain(), opt)
    assert_carriers(_carried(d, BACKWARD_ALIGNMENT), {"V"}, ("grown part", optimizer, "narrow"))
    for tested_use in (TESTED_USE_NONCANCELLATION, declared_positions(Mono())):
        assert _carried(d, tested_use) == ({"V", "W", "R"} if sign else set())


def test_backward_alignment_rests_on_the_parameters_upstream_with_independent_updates():
    """The independent structure (no optimizer: `derive`) reads the grown part's W^T g too, as a CLT action."""
    from tensor_engine import derive
    from tensor_engine.assumptions import BACKWARD_ALIGNMENT
    d = derive(_readout_chain(out_width=1), Assumptions(update_alignment="independent"))
    assert BACKWARD_ALIGNMENT in d.stated
    carried = {name for name, found in d.param_stated.items() if BACKWARD_ALIGNMENT in found}
    assert_carriers(carried, {"V", "W"}, ("grown part", "independent"))
    assert TESTED_USE_NONCANCELLATION not in d.stated


def test_backward_regimes_are_read_from_the_claims(monkeypatch):
    """The aligned grown part's regime is its claim's (`Claim.regime`): replacing it moves what V's gradient rests
    on."""
    from dataclasses import replace

    from tensor_engine import SGD, claims, derive_for
    from tensor_engine.assumptions import BACKWARD_ALIGNMENT, Stated
    from tests.patching import patch_claim
    other = Stated("other alignment", "a replaced regime")
    patch_claim(monkeypatch, claims, "LINEAR_BACKWARD_ALIGNED", replace(claims.LINEAR_BACKWARD_ALIGNED, regime=other))
    d = derive_for(_readout_chain(out_width=1), SGD)
    assert_carriers(_carried(d, other), {"V", "W"}, ("replaced alignment", "SGD"))
    assert _carried(d, BACKWARD_ALIGNMENT) == set()


@pytest.mark.parametrize("out_width, carriers", [(0, {"V"}), (1, {"V", "W"})])
def test_a_regime_about_a_growing_sum_is_stated_only_where_the_sum_grows(out_width, carriers):
    """A random R: its grown part's backward (`rulelang.Under` over the swapped fan-in, with the tested-use conditions)
    sums over R's fan-out, so W rests on it only when it grows; V always does, through W's own (its fan-out grows). Its
    random backward rests on g's dependence on R0, not on a growing sum (claims.LINEAR_BACKWARD_RANDOM has no
    `Claim.over`): both rest on it at any fan-out."""
    from tensor_engine import ADAM, derive_for
    from tensor_engine.assumptions import BACKWARD_ALIGNMENT
    from tensor_engine.provenance import backward_regimes
    graph = _readout_chain(out_width=out_width, zero_init=False)
    d = derive_for(graph, ADAM)
    regimes = backward_regimes(graph, d.assumptions, d.scales)
    for stated in (BACKWARD_ALIGNMENT, TESTED_USE_NONCANCELLATION):
        assert {name for name, found in regimes.items() if stated in found} == carriers, stated.name
    random = {name for name, found in regimes.items() if TRAINED_RANDOM_BACKWARD_INDEPENDENCE in found}
    assert random == {"V", "W"}
    assert {name for name, found in regimes.items() if SUMMED_BACKWARD_NONCANCELLATION in found} == random


@pytest.mark.parametrize("grows", [True, False], ids=["growing_fan_in", "fixed_fan_in"])
def test_tested_use_conditions_are_stated_only_over_a_growing_fan_in(grows):
    """A sign update's action on its tested input sums over its fan-in (`rules.tested_use_stated`): non-cancellation and
    the declared P_eff are stated, by the forward use (`Linear.stated`) and the backward (`OnTestedInput`) alike, only
    where the fan-in grows. V reads a fixed or growing input, R the growing hidden width (a fixed fan-out: V's gradient
    through R^T reads no tested use)."""
    from tensor_engine import ADAM, Graph, derive_for
    g = Graph()
    d_in, n, out = g.dim("in", **({"width": 1} if grows else {})), g.dim("hidden", width=1), g.dim("out")
    g.loss(g.linear(g.act(g.linear(g.input("x", d_in, encoding="dense"), n, "V"), "relu", "h"), out, "R"))
    d = derive_for(g, ADAM)
    for op in (op for op in g.ops if op.param is not None):
        stated = primitives.of(op).stated(op, d.assumptions)
        assert (TESTED_USE_NONCANCELLATION in stated) == (grows or op.param.name == "R")
    found = {"V"} & {name for name, s in d.param_stated.items() if TESTED_USE_NONCANCELLATION in s}
    assert_carriers(found, {"V"} if grows else set(), ("tested use", "growing_fan_in" if grows else "fixed_fan_in"))


@pytest.mark.parametrize("grows", [True, False], ids=["growing_fan_out", "fixed_fan_out"])
def test_tested_use_conditions_reach_upstream_only_through_a_growing_swapped_fan_in(grows):
    """x -> V -> W -> relu -> R, V's and W's forward fan-ins fixed: V rests on the tested-use conditions only through W's
    backward (`OnTestedInput`, the fans swapped), where W's fan-out grows."""
    from tensor_engine import ADAM, Graph, derive_for
    g = Graph()
    d_in, mid, out = g.dim("in"), g.dim("mid"), g.dim("out")
    n = g.dim("hidden", **({"width": 1} if grows else {}))
    h = g.linear(g.input("x", d_in, encoding="dense"), mid, "V")
    g.loss(g.linear(g.act(g.linear(h, n, "W"), "relu", "h"), out, "R"))
    d = derive_for(g, ADAM)
    forward = {op.param.name for op in g.ops
               if op.param is not None and TESTED_USE_NONCANCELLATION in primitives.of(op).stated(op, d.assumptions)}
    assert forward == ({"R"} if grows else set())
    assert_carriers({name for name, found in d.param_stated.items() if TESTED_USE_NONCANCELLATION in found},
                    {"V", "R"} if grows else set(),
                    ("tested use swapped", "growing_fan_out" if grows else "fixed_fan_out"))


@pytest.mark.parametrize("between", ["plain", "tanh"])
@pytest.mark.parametrize("grows,positions", [(True, True), (False, True), (True, False)],
                         ids=["growing_member_fan_out", "fixed_member_fan_out", "fixed_M"])
def test_routed_sign_coherence_reaches_upstream_through_a_routed_backward(grows, positions, between):
    """x -> B -> routed W -> R: W's backward reads a routed member's M (`BACKWARD_READS_M`), so B, unrouted, rests on
    ROUTED_SIGN_COHERENCE through it where W's member fan-out (the swapped fan-in) grows, and not where it is fixed; W
    carries its own forward's (growing fan-in). The coherence is over M positions, so where M is fixed (a graph with no
    positions axis) nothing carries it. Plain, W's inputs lie in B's column span of fixed rank (x's fixed dim,
    `linear.span_rank`): its P_eff is that rank, not M, and nothing carries it either; a tanh between spans no rank."""
    from tensor_engine import ADAM, Graph, derive_for
    from tensor_engine.assumptions import SPAN_RANK_POSITIONS
    g = Graph(positions=Mono.of(positions=1) if positions else ONE)
    d_in, d, out = g.dim("in"), g.dim("d", width=1), g.dim("out")
    h = g.dim("h", **({"width": 1} if grows else {}))
    experts, top = g.dim("experts", base_size=8, experts=1, top=1), g.dim("top", base_size=2, top=1)
    x = g.input("x", d_in, encoding="dense")
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "scores")
    b = g.linear(x, d, "B")
    values = g.linear(b if between == "plain" else g.act(b, "tanh"), (experts, h), "W")
    g.loss(g.linear(g.route(scores, values, experts, top, "routed"), out, "R"))
    d = derive_for(g, ADAM)
    carrying = {name for name, found in d.param_stated.items() if ROUTED_SIGN_COHERENCE in found}
    forward = {op.param.name for op in d.graph.ops
               if op.param is not None and ROUTED_SIGN_COHERENCE in primitives.of(op).stated(op, d.assumptions)}
    capped = positions and between == "plain"
    w = d.graph.tensors[values.name].producer
    assert (w.attrs["positions"] == ONE and SPAN_RANK_POSITIONS in d.param_stated["W"]) == capped
    if not positions or capped:
        assert forward == carrying == set()
        return
    assert forward == {"W"}
    assert_carriers(carrying, {"B", "W"} if grows else {"W"},
                    ("routed", "growing_member_fan_out" if grows else "fixed_member_fan_out"))


def test_a_gated_claim_reads_its_regime_only_at_a_growing_count():
    """`Claim.over`: claims.CONTRACT_BACKWARD_KEYS's regime is about its sum over the keys: logged at a growing count,
    not at a fixed one; its terms' moments (dS against the keys' noise) at both; a coefficient read, with no count,
    fails closed; ``over`` names an exponent argument."""
    from dataclasses import replace

    from tensor_engine.assumptions import SUM_TERM_MOMENTS
    from tensor_engine.claims import CONTRACT_BACKWARD_KEYS
    from tensor_engine.claims.core import regimes_read
    for count, logged in ((ONE, [(0, SUM_TERM_MOMENTS)]),
                          (Mono.of(seq=1), [(0, CONTRACT_BACKWARD_KEYS.regime), (0, SUM_TERM_MOMENTS)])):
        with regimes_read(1) as log:
            CONTRACT_BACKWARD_KEYS.exponent(grad=ONE, factor=ONE, count=count, mean=ONE, noise=ONE)
        assert log == logged
    with regimes_read(1), pytest.raises(ValueError, match="gives no 'count' to gate"):
        CONTRACT_BACKWARD_KEYS.coef(0, "count")
    with pytest.raises(ValueError, match="over='keys' is not one of its exponent arguments"):
        replace(CONTRACT_BACKWARD_KEYS, over="keys")


def test_backward_regimes_skip_uses_the_loss_gradient_does_not_reach():
    """x -> V -> W -> stop_gradient -> tanh -> R and V -> zero-init Q, both to the loss: W^T g is never formed, so V
    rests only on Q's grown part."""
    from tensor_engine import ADAM, Graph, derive_for
    from tensor_engine.assumptions import BACKWARD_ALIGNMENT, SUM_TERM_MOMENTS
    from tensor_engine.provenance import backward_regimes
    g = Graph()
    d_in, n, out = g.dim("in"), g.dim("hidden", width=1), g.dim("out", width=1)       # Q's fan-out grows
    h = g.linear(g.input("x", d_in, encoding="dense"), n, "V")
    w = g.stop_gradient(g.linear(h, n, "W"), "w_detached")
    g.loss(g.add(g.linear(g.act(w, "tanh", "t"), out, "R"), g.linear(h, out, "Q", zero_init=True), "sum"),
           CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert backward_regimes(g, d.assumptions, d.scales) == {
        "V": (BACKWARD_ALIGNMENT, SUM_TERM_MOMENTS, TESTED_USE_NONCANCELLATION, declared_positions(Mono()))}
    assert _carried(d, TRAINED_RANDOM_BACKWARD_INDEPENDENCE) == set()


@pytest.mark.parametrize("gradient_scale", ["init", "training"])
def test_a_parameters_own_gradient_uses_its_regimes_trained_reading(monkeypatch, gradient_scale):
    """A regime on the parameter's own reading follows the same scale switch as a backward-path regime."""
    from tensor_engine import ADAM, derive_for
    from tensor_engine.assumptions import Stated
    from tensor_engine.claims.core import read_under
    from tensor_engine.primitives.linear import Linear
    from tensor_engine.provenance import _gradient_flow

    graph = _readout_chain()
    d = derive_for(graph, ADAM, Assumptions(gradient_scale=gradient_scale))
    trained = Stated("trained own reading", "a trained parameter-gradient premise")
    init = Stated("init own reading", "an init parameter-gradient premise", trained=trained)
    original, stated = Linear.param_activation, Linear.stated

    def reading(self, op, xs, a, factor=ONE):
        read_under(init)
        return original(self, op, xs, a, factor)

    monkeypatch.setattr(Linear, "param_activation", reading)
    monkeypatch.setattr(Linear, "stated", lambda self, op, a: stated(self, op, a) + (init,))
    _, own, _, _, _ = _gradient_flow(graph, d.assumptions, d.scales)
    expected, other = (init, trained) if gradient_scale == "init" else (trained, init)
    assert own
    assert all(expected in regimes and other not in regimes for regimes in own.values())


@pytest.mark.parametrize("graph", [M.deep_transformer(), M.deep_transformer(stream="normalized"), M.hdit_graph()],
                         ids=["prenorm", "normalized", "hdit"])
def test_backward_regimes_do_not_depend_on_the_tensor_scales(monkeypatch, graph):
    """`backward_regimes` reads each backward rule at unit tensor scales: the regimes and the gradient flow it reads
    are those of the rules at the derived forward and gradient scales."""
    from tensor_engine import ADAM, derive_for, rules
    from tensor_engine.exponents import ONE
    from tensor_engine.provenance import backward_regimes
    d = derive_for(graph, ADAM)
    flows, original = {"unit": [], "derived": []}, rules.backward

    def recording(mode):
        def backward(op, xs, g, p, factor, a):
            if mode == "derived":
                xs = [d.forward[t.name] for t in op.inputs]
                g = ONE if d.grad[op.output.name] is None else d.grad[op.output.name]
            grads = original(op, xs, g, p, factor, a)
            flows[mode].append((op.output.name, [x is not None for x in grads]))
            return grads
        return backward

    results = {}
    for mode in ("unit", "derived"):
        monkeypatch.setattr(rules, "backward", recording(mode))
        results[mode] = backward_regimes(graph, d.assumptions, d.scales)
    assert results["unit"] and results["unit"] == results["derived"]
    assert flows["unit"] == flows["derived"] and any(any(flow) for _, flow in flows["unit"])


def test_random_backward_independence_follows_a_grouped_broadcast_backward():
    """A broadcast group's input gradient sums its members' W_g^T dy_g: one stacked random backward
    (`grouped.BROADCAST_BACKWARD`), whatever the group's axis."""
    from tensor_engine import Graph
    g = Graph()
    d_in, n, experts, out = g.dim("in"), g.dim("hidden", width=1), g.dim("experts", experts=1), g.dim("out")
    h = g.linear(g.input("x", d_in, encoding="dense"), n, "V")
    g.loss(g.grouped(h, experts, out, "W_e"), CROSS_ENTROPY)
    assert_carriers(_carriers(g), {"V"}, ("grouped broadcast",))


def test_random_backward_independence_reaches_a_repeated_block_through_its_stream():
    """Layer l's W1 reads the stream that layer l-1's W1 and W2 wrote: their gradients pass through W1^T g, though in
    the representative block only the embedding is upstream of W1."""
    from tensor_engine import Graph, Mono
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.act(g.linear(h, d, "W1"), "relu", "a"), d, "W2"), "res")
    g.loss(g.linear(h, vocab, "R", zero_init=True))
    assert_carriers(_carriers(g), {"embed", "W1", "W2"}, ("repeated block",))


def test_tied_transformer_states_random_backward_independence_at_init():
    """The tied head's embed^T g over the fixed vocabulary rests on g's dependence on embed like any random backward
    (embed, tied, is never certified): ln_f, upstream of the head only, rests on it with every other trained
    parameter."""
    g = M.deep_transformer(tied=True)
    trained = {name for name, p in g.params.items() if p.trainable}
    assert _carriers(g, assumptions=Assumptions(gradient_scale="init")) == trained


@pytest.mark.parametrize("vocab_grows", [True, False], ids=["growing_vocab", "fixed_vocab"])
def test_a_tied_head_states_random_backward_independence_at_any_vocabulary(vocab_grows):
    """embed -> W -> relu -> ln_f -> the tied head embed^T: ln_f, W and embed rest on the head's random backward at a
    growing or fixed vocabulary alike."""
    from tensor_engine import Graph
    g = Graph()
    vocab, d = g.dim("vocab", **({"width": 1} if vocab_grows else {})), g.dim("d_model", width=1)
    h = g.act(g.linear(g.linear(g.input("tokens", vocab), d, "embed"), d, "W"), "relu", "a")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed", shared="embed", scale=None, free_axes=("width",)),
           CROSS_ENTROPY)
    assert _carriers(g, assumptions=Assumptions(gradient_scale="init")) == {"embed", "W", "ln_f"}


@pytest.mark.parametrize("taps", [0, 1], ids=["fixed_kernel", "growing_kernel"])
@pytest.mark.parametrize("zero_init", [False, True])
def test_short_convolution_backward_regimes_reach_upstream(zero_init, taps):
    """Random taps read their transposed convolution under tap independence, grown taps aligned with g: V's gradient
    passes the one the taps have, S's own gradient neither; both are about the sum over the taps, so a fixed kernel
    (every real one) states neither. At the init gradient scale, so the random readout R's grown part does not act;
    Adam's eps onset reading at the training scale (`solve.eps_readings`) states its alignment on V too."""
    from tensor_engine import ADAM, Graph, derive_for
    from tensor_engine.assumptions import BACKWARD_ALIGNMENT
    from tensor_engine.primitives.shortconv import TAP_INDEPENDENCE
    g = Graph()
    d_in, n, out, kernel = g.dim("in"), g.dim("hidden", width=1), g.dim("out"), g.dim("kernel", taps=taps)
    h = g.linear(g.input("x", d_in, encoding="dense"), n, "V")
    g.loss(g.linear(g.shortconv(h, kernel, "S", zero_init=zero_init), out, "R"))
    d = derive_for(g, ADAM, Assumptions(gradient_scale="init"))
    reached = {"V"} if taps else set()
    assert_carriers(_carried(d, TAP_INDEPENDENCE), set() if zero_init else reached,
                    ("short convolution", "tap", zero_init, taps))
    assert_carriers(_carried(d, BACKWARD_ALIGNMENT), reached, ("short convolution", "alignment", zero_init, taps))


class _ShortConvContext:
    """A forward / delta context in the shared channel that discards what the rule emits and requires."""

    def __init__(self, assumptions):
        from tensor_engine import rules
        self.assumptions, self.channel = assumptions, rules.Channel.SHARED

    def factor(self, op):
        return ONE

    def emit(self, channel, term):
        pass

    def require_le(self, expr, bound, why):
        pass


@pytest.mark.parametrize("structure", ["aligned", "sign"])
@pytest.mark.parametrize("alignment", ["aligned", "independent"])
@pytest.mark.parametrize("reading", ["forward_grown", "forward_random", "update", "grown_on_change",
                                     "init_on_change"])
@pytest.mark.parametrize("taps", [0, 1], ids=["fixed_kernel", "growing_kernel"])
def test_shortconv_states_the_premise_of_each_window_reading(taps, reading, alignment, structure):
    """Each window reading alone, at its rule: a coherent reading of taps built by updates (zero-init grown taps in the
    forward, the update under aligned activations) states its tested-use premise at the parameter's structure (an
    aligned update's alignment; a sign update's noncancellation and declared P_eff); a CLT one (random taps) none; a
    reading at activation_alignment (the update, the grown taps on the window's change) `ACTIVATION_ALIGNMENT`. Over a
    fixed kernel only an aligned update's alignment (a width-free pairing's nonzero limit, `rules.tested_use_stated`).
    A reading at activation_alignment, a sum over the taps, states its terms' moments over either kernel."""
    from tensor_engine import Graph, rules
    from tensor_engine.assumptions import ACTIVATION_ALIGNMENT, SUM_TERM_MOMENTS, UPDATE_INPUT_ALIGNMENT, Structure
    from tensor_engine.claims.core import regimes_read
    g = Graph()
    x = g.input("x", g.dim("hidden"), encoding="dense")
    op = g.shortconv(x, g.dim("kernel", taps=taps), "S").producer
    ctx = _ShortConvContext(Assumptions(activation_alignment=alignment, structures=(("S", Structure(structure)),)))
    sigma, mu, grown, change = Mono.of(width=-1), Mono.of(width=-2), Mono.of(width=-3), Mono.of(width=-4)
    with regimes_read(None) as log:
        if reading.startswith("forward"):
            rules.forward(op, [ONE], rules.ParamScales(None if reading == "forward_grown" else sigma, mu, grown), ctx)
        else:
            p = {"update": rules.ParamScales(None, mu, None), "grown_on_change": rules.ParamScales(None, None, grown),
                 "init_on_change": rules.ParamScales(sigma, None, None)}[reading]
            rules.delta(op, [ONE], [None if reading == "update" else change], p, ctx)
    tested = [UPDATE_INPUT_ALIGNMENT] if structure == "aligned" else [TESTED_USE_NONCANCELLATION,
                                                                      declared_positions(ONE)]
    expected = {"forward_grown": tested, "forward_random": [], "init_on_change": [],
                "update": [ACTIVATION_ALIGNMENT, *(tested if alignment == "aligned" else [])],
                "grown_on_change": [ACTIVATION_ALIGNMENT]}[reading]
    read = [r for _, r in log]
    assert [r for r in read if r is not SUM_TERM_MOMENTS] == (
        expected if taps else [r for r in expected if r == UPDATE_INPUT_ALIGNMENT])
    assert (SUM_TERM_MOMENTS in read) == (ACTIVATION_ALIGNMENT in expected)


def test_contract_gradient_independence_rests_on_the_parameters_upstream_of_the_scores():
    """dS treated as independent of the operands' noise (claims.CONTRACT_BACKWARD_KEYS / _QUERIES' regime): the
    query and key paths' parameters, not the value path's or those after attention; with all of them frozen no
    parameter carries it (still stated: the score gradient's mean rows read conditional on it,
    `positivity.ALIGNED_MEAN_READINGS`, charged per op kind)."""
    from tensor_engine import derive
    from tensor_engine.assumptions import CONTRACT_GRADIENT_INDEPENDENCE
    assert_carriers(_carriers(M.attention_block(), CONTRACT_GRADIENT_INDEPENDENCE), {"embed", "ln", "W_q", "W_k"},
                    ("block", "contract"))
    g = M.attention_block()
    for name in ("embed", "ln", "W_q", "W_k"):
        g.freeze(name)
    assert CONTRACT_GRADIENT_INDEPENDENCE in derive(g).stated
    assert _carriers(g, CONTRACT_GRADIENT_INDEPENDENCE) == set()


@pytest.mark.parametrize("graph", ["completep_transformer", "deep_transformer", "gpt", "hdit_graph", "transformer"])
def test_fixed_sequence_attention_states_no_gradient_regime_over_positions(graph):
    """The attention gradients' sums over the keys (da) and the queries (db, dv) are over a fixed count when the
    sequence is fixed: no regime about a growing sum is stated, but the score gradient's terms' moments (dS against
    the operands' noise) still bind on the query and key paths."""
    from tensor_engine import ADAM, derive_for
    from tensor_engine.assumptions import (CONTRACT_GRADIENT_INDEPENDENCE, SUM_TERM_MOMENTS,
                                           VALUES_GRADIENT_INDEPENDENCE)
    from tensor_engine.solve import upstream_params
    d = derive_for(getattr(M, graph)(), ADAM)
    assert _carried(d, CONTRACT_GRADIENT_INDEPENDENCE) == set()
    assert _carried(d, VALUES_GRADIENT_INDEPENDENCE) == set()
    scored = {name for name in upstream_params([t for op in d.graph.ops if op.kind == "contract" for t in op.inputs])
              if name in d.params and d.params[name].grad is not None}      # a key bias has none (softmax shift)
    assert scored and scored <= _carried(d, SUM_TERM_MOMENTS)


ATTENTION_COUNT_CASES = {
    # case: (sequence grows, contract / softmax counts, probabilities from the scores, carriers of the two regimes)
    "self_attention": (True, {}, lambda g, s: g.softmax(s, "probs", mask="none"), {"W_q", "W_k"}, {"W_v"}),
    "causal": (True, {}, lambda g, s: g.softmax(s, "probs"), {"W_q", "W_k"}, {"W_v"}),
    "cross_attention": (True, {"keys": ONE}, None, {"W_k"}, {"W_v"}),
    "fixed_queries": (False, {"keys": Mono.of(seq=1)}, None, {"W_q"}, set()),
    "growing_window": (True, {}, lambda g, s: g.softmax(g.keymask(s, "m", "window", count=g.dim("w", seq=1)),
                                                       "probs", mask="none"), {"W_q", "W_k"}, {"W_v"}),
    "fixed_window": (True, {}, lambda g, s: g.softmax(g.keymask(s, "m", "window", count=4), "probs", mask="none"),
                     set(), set()),
    "window_over_fixed_queries": (False, {"keys": Mono.of(seq=1)}, lambda g, s: g.softmax(
        g.keymask(s, "m", "window", count=g.dim("w", seq=1)), "probs", mask="none"), {"W_q"}, set()),
    "blocks": (True, {}, lambda g, s: g.softmax(g.keymask(s, "m", "blocks", block=g.dim("block")), "probs",
                                                mask="none"), {"W_q", "W_k"}, {"W_v"}),
    "growing_topk": (True, {}, lambda g, s: g.softmax(g.keymask(s, "m", "topk", selector=_selector(g),
                                                                count=g.dim("k", seq=1)), "probs", mask="none"),
                     {"W_q", "W_k"}, {"W_v"}),
    "fixed_topk": (True, {}, lambda g, s: g.softmax(g.keymask(s, "m", "topk", selector=_selector(g), count=2),
                                                    "probs", mask="none"), set(), set()),
}


def _selector(g):
    """A parameter-free top-k selector over the graph's input (its own scores)."""
    x = g.tensors["x"]
    return g.contract(x, x, over=x.dims, name="selector")


@pytest.mark.parametrize("case", ATTENTION_COUNT_CASES)
def test_attention_gradient_regimes_are_gated_on_the_count_each_gradient_sums(case):
    """The queries' gradient da_q = sum_k dS_qk b_k sums over the keys each query sees, the keys' db_k = sum_q dS_qk a_q
    and the values' dv_k = sum_q p_qk g_q over the queries that see key k (claims.CONTRACT_BACKWARD_KEYS / _QUERIES,
    ATTEND_BACKWARD_VALUES): each regime is stated exactly where its own count grows. Cross-attention to a fixed source
    puts it on W_k / W_v only, fixed queries over growing keys on W_q only; a fixed window shows a key to O(1) queries
    (claims.KEYMASK_ATTENDING_COUNTS), a fixed top-k over growing keys to max(1, Q k / K) = O(1) under balanced exposure
    (claims.ROUTED_EFFECTIVE_POSITIONS)."""
    from tensor_engine import ADAM, Graph, derive_for
    from tensor_engine.assumptions import CONTRACT_GRADIENT_INDEPENDENCE, VALUES_GRADIENT_INDEPENDENCE
    seq_grows, counts, probabilities, contract_carriers, values_carriers = ATTENTION_COUNT_CASES[case]
    g = Graph(seq=Mono.of(seq=1) if seq_grows else ONE)
    d_in, heads, head_dim, out = g.dim("in"), g.dim("heads"), g.dim("head_dim", width=1), g.dim("out")
    x = g.input("x", d_in, encoding="dense")
    q, k = (g.linear(x, (heads, head_dim), name) for name in ("W_q", "W_k"))
    # values of their own input (of the scores' fixed-size input they refuse, `test_lineage`)
    v = g.linear(g.input("values", d_in, encoding="dense"), (heads, head_dim), "W_v")
    scores = g.contract(q, k, over=head_dim, name="scores", **counts)
    probs = (probabilities or (lambda g, s: g.softmax(s, "probs", mask="none", **counts)))(g, scores)
    g.loss(g.linear(g.attend(probs, v, "attn"), out, "R"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert_carriers(_carried(d, CONTRACT_GRADIENT_INDEPENDENCE), contract_carriers, ("attention", case, "contract"))
    assert_carriers(_carried(d, VALUES_GRADIENT_INDEPENDENCE), values_carriers, ("attention", case, "values"))


def _scan_graph():
    """x -> V -> L2-normalised q (Q), k (frozen K); x -> U -> stop_gradient -> values (Wv); a delta-rule scan, R."""
    from tensor_engine import Graph
    g = Graph()
    d_in, n, heads, out = g.dim("in"), g.dim("hidden", width=1), g.dim("heads"), g.dim("out")
    dk, dv, merged = g.dim("dk", width=1), g.dim("dv", width=1), g.dim("merged", width=1)
    x = g.input("x", d_in, encoding="dense")
    h = g.linear(x, n, "V")
    q = g.norm(g.linear(h, (heads, dk), "Q"), "q", gain=False, over=(dk,), kind="l2")
    k = g.norm(g.linear(h, (heads, dk), "K"), "k", gain=False, over=(dk,), kind="l2")
    v = g.linear(g.stop_gradient(g.linear(x, n, "U"), "u_detached"), (heads, dv), "Wv")
    g.loss(g.linear(g.reshape(g.delta_rule(q, k, v, None, None, "o"), (merged,), "merge"), out, "R"))
    g.freeze("K")
    return g


@pytest.mark.parametrize("gradient_scale", ["init", "training"])
def test_scan_gradient_independence_rests_on_the_parameters_upstream_of_the_scan(gradient_scale):
    """The delta rule's backward sums are read as CLT sums at init and aligned in training: in both the trained
    parameters upstream of q, k, v carry it, not the frozen K, U behind a stop_gradient or the readout R."""
    from tensor_engine.primitives.delta_rule import DeltaRule, GRADIENT_INDEPENDENCE
    assert GRADIENT_INDEPENDENCE not in DeltaRule.assumes
    assumptions = Assumptions(gradient_scale=gradient_scale)
    assert_carriers(_carriers(_scan_graph(), GRADIENT_INDEPENDENCE, assumptions=assumptions), {"V", "Q", "Wv"},
                    ("scan", gradient_scale))


def _mix_graph(cut=None, targets=False, grown=True):
    """x -> V -> sigmoid(Ww h) weights and Wx h values (n of them) -> mix -> R. ``cut``: Ww frozen, or V's output
    detached. ``targets``: one weight per (value, hidden coordinate), mixing the values into n targets. ``grown``:
    whether n grows with the width (else the sums over it are over a fixed count)."""
    from tensor_engine import Graph
    g = Graph()
    growth = {"width": 1} if grown else {}
    d_in, n, streams, out = g.dim("in"), g.dim("hidden", **growth), g.dim("streams"), g.dim("out")
    h = g.linear(g.input("x", d_in, encoding="dense"), n, "V")
    if cut == "stop_gradient":
        h = g.stop_gradient(h, "h_detached")
    w = g.act(g.linear(h, (streams, n) if targets else (streams,), "Ww"), "sigmoid", "w")
    g.loss(g.linear(g.mix(w, g.linear(h, (streams, n), "Wx"), streams, "read"), out, "R"))
    if cut == "frozen":
        g.freeze("Ww")
    return g


@pytest.mark.parametrize("gradient_scale", ["init", "training"])
@pytest.mark.parametrize("targets,expected", [(True, {"V", "Wx"}), (False, set())])
def test_mix_values_gradient_rests_on_its_target_sum(gradient_scale, targets, expected):
    """The values' gradient sum_k w_ik g_k over a growing target count (CLT at init, aligned in training): the
    parameters upstream of the values carry it at both gradient scales, not the weights' Ww; no growing targets (the
    plain stream read) states nothing."""
    from tensor_engine.assumptions import VALUES_GRADIENT_INDEPENDENCE
    assumptions = Assumptions(gradient_scale=gradient_scale)
    found = _carriers(_mix_graph(targets=targets), VALUES_GRADIENT_INDEPENDENCE, assumptions=assumptions)
    assert_carriers(found, expected, ("mix values", targets))


@pytest.mark.parametrize("cut,expected", [(None, {"V", "Ww"}), ("frozen", {"V"}), ("stop_gradient", {"Ww"})])
def test_coefficient_gradient_independence_rests_on_the_parameters_upstream_of_the_weights(cut, expected):
    """The mix weights' gradient (a coefficient's, over a growing sum) on the parameters upstream of the weights, not
    the values' Wx (its gradient w g reads no coefficient gradient) or the readout R."""
    from tensor_engine.assumptions import COEFFICIENT_GRADIENT_INDEPENDENCE
    from tensor_engine.primitives.mix import Mix
    assert COEFFICIENT_GRADIENT_INDEPENDENCE not in Mix.assumes
    assert_carriers(_carriers(_mix_graph(cut), COEFFICIENT_GRADIENT_INDEPENDENCE), expected, ("mix coefficient", cut))


@pytest.mark.parametrize("values,expected", [("shared", {"V", "Ww"}), ("centred", {"V", "Ww"}), ("projection", set())])
def test_mix_init_weight_gradient_states_uncorrelated_values_unless_decided(values, expected):
    """The mix weights' init gradient sum_r g_r x_ir reads count/2 only for values uncorrelated across r: decided for
    a projection's output (`measurable.uncorrelated_over`); stated on the parameters upstream of the weights for one
    random scalar per stream broadcast across r or a LayerNorm-centred row (measured: count, and exactly 0 under a
    gradient constant across r, `experiments/premises/coefficient_gradient_noise`)."""
    from tensor_engine import Graph
    from tensor_engine.assumptions import UNCORRELATED_SUMMED_COORDINATES
    g = Graph()
    d_in, n, streams = g.dim("in"), g.dim("hidden", width=1), g.dim("streams")
    h = g.linear(g.input("x", d_in, encoding="dense"), n, "V")
    w = g.act(g.linear(h, (streams,), "Ww"), "sigmoid", "w")
    if values == "shared":
        x = g.expand(g.linear(h, (streams,), "Ws"), (streams, n), "values", new=(1,))
    else:
        x = g.linear(h, (streams, n), "Wx")
        if values == "centred":
            x = g.norm(x, "values", gain=False, over=(n,), kind="layer")
    g.loss(g.mix(w, x, streams, "read"), Objective("value", "sum", "mean", "mean"))
    assert_carriers(_carriers(g, UNCORRELATED_SUMMED_COORDINATES), expected, ("mix weights", values))


@pytest.mark.parametrize("grown,expected", [(True, {"V", "Ww"}), (False, set())])
def test_coefficient_gradient_independence_is_stated_only_for_a_growing_sum(grown, expected):
    """The mix weights' gradient is a sum over the values' other coordinates: a statement about a growing sum, so a
    fixed count states nothing (as attend's, route's and the multi-stream residual's coefficient gradients)."""
    from tensor_engine.assumptions import COEFFICIENT_GRADIENT_INDEPENDENCE
    found = _carriers(_mix_graph(grown=grown), COEFFICIENT_GRADIENT_INDEPENDENCE)
    assert_carriers(found, expected, ("mix coefficient", None, grown))


def test_attention_backward_regimes_rest_on_the_parameters_upstream_of_their_input():
    """attend's probabilities' gradient sum_c g_c v_kc (a coefficient's) and its values' gradient sum_q p_qk g_q: each
    on the parameters upstream of its own input only, and only where its sum grows (a fixed head dim: no
    coefficient-gradient regime)."""
    from tensor_engine.assumptions import COEFFICIENT_GRADIENT_INDEPENDENCE, VALUES_GRADIENT_INDEPENDENCE
    from tensor_engine import ADAM, derive_for
    grown, fixed = derive_for(M.attention_block(grow="head_dim"), ADAM), derive_for(M.attention_block(), ADAM)
    assert_carriers(_carried(grown, COEFFICIENT_GRADIENT_INDEPENDENCE), {"embed", "ln", "W_q", "W_k"},
                    ("block", "grown", "coefficient"))
    assert_carriers(_carried(grown, VALUES_GRADIENT_INDEPENDENCE), {"embed", "ln", "W_v"}, ("block", "grown", "values"))
    assert_carriers(_carried(fixed, COEFFICIENT_GRADIENT_INDEPENDENCE), set(), ("block", "fixed", "coefficient"))
    assert_carriers(_carried(fixed, VALUES_GRADIENT_INDEPENDENCE), {"embed", "ln", "W_v"}, ("block", "fixed", "values"))


@pytest.mark.parametrize("shared,expected", [(True, {"embed", "ln", "W_q", "W_k"}), (False, set())])
def test_attention_init_probability_gradient_states_uncorrelated_values_unless_decided(shared, expected):
    """The probabilities' init gradient sum_c g_c v_kc reads count/2 only for values uncorrelated across c: decided
    for a value projection's output (`measurable.uncorrelated_over`); stated on the parameters upstream of the
    probabilities for one random scalar broadcast across c (measured: count, `experiments/premises/attend_probs_noise`)."""
    from tensor_engine import Graph
    from tensor_engine.assumptions import UNCORRELATED_SUMMED_COORDINATES
    g = Graph(seq=Mono())
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    a = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    q, k = (g.linear(a, (d,), f"W_{c}") for c in "qk")
    probs = g.softmax(g.contract(q, k, over=d, name="scores"), "probs")
    v = g.expand(g.linear(a, (), "W_s"), (d,), "v", new=(0,)) if shared else g.linear(a, (d,), "W_v")
    g.loss(g.attend(probs, v, "attn"), Objective("value", "sum", "mean", "mean"))
    assert_carriers(_carriers(g, UNCORRELATED_SUMMED_COORDINATES), expected, ("attend probs", shared))


def _hyper_residual_graph(branch_shared):
    from tensor_engine import Graph
    g = Graph()
    vocab, n, copies = g.dim("vocab"), g.dim("n", width=1), g.dim("copies", base_size=2)
    x = g.linear(g.input("tokens", vocab), n, "embed")
    stream = g.stream(g.expand(x, (copies, n), "spread", new=(0,)), "stream", depth=Mono.of(depth=1))
    mixing = g.sinkhorn(g.linear(x, (copies, copies), "W_res"), copies, copies, "mixing")
    write = g.act(g.linear(x, (copies,), "W_post"), "sigmoid", name="write")
    branch = g.expand(g.linear(x, (), "W_s"), (n,), "shared", new=(0,)) if branch_shared else g.linear(x, (n,), "B")
    g.loss(g.linear(g.hyper_residual(stream, mixing, write, branch, "res"), g.dim("out", base_size=8), "head"))
    return g


@pytest.mark.parametrize("shared,expected", [(True, {"W"}), (False, set())])
def test_copy_axis_mix_states_uncorrelated_values_where_broadcast_across_the_summed_coordinates(shared, expected):
    """A mix over a copy axis reads its weights' centred gradient (`Mix.copy_backward`) at the same count/2 as its
    backward: the premise is stated on the weights' parameters for a scalar per copy broadcast across the summed
    coordinates, decided for a projection's output."""
    from tensor_engine import Graph
    from tensor_engine.assumptions import UNCORRELATED_SUMMED_COORDINATES
    g = Graph()
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", width=1, base_size=16)
    copies, out = g.dim("copies", width=1, base_size=2), g.dim("out", base_size=8)
    if shared:
        x = g.expand(g.linear(g.input("tok", vocab), (copies,), "S"), (copies, n), "x_c", new=(1,))
    else:
        x = g.expand(g.linear(g.input("tok", vocab), n, "E"), (copies, n), "x_c", new=(0,))
    w = g.act(g.linear(g.input("other", vocab), copies, "W"), "sigmoid", name="w")
    g.loss(g.linear(g.mix(w, x, copies, "sum"), out, "W_out"))
    assert_carriers(_carriers(g, UNCORRELATED_SUMMED_COORDINATES), expected, ("copy-axis mix", shared))


@pytest.mark.parametrize("branch_shared", [False, True])
def test_hyper_residual_states_uncorrelated_features(branch_shared):
    """The mixing's and the write's init gradients sum the stream's features, which carry every layer's write
    (`measurable._sweep`: no entry flips alone): the premise is stated, a projection branch included."""
    from tensor_engine import ADAM, derive_for
    from tensor_engine.assumptions import UNCORRELATED_SUMMED_COORDINATES
    g = _hyper_residual_graph(branch_shared)
    assert UNCORRELATED_SUMMED_COORDINATES in derive_for(g, ADAM).stated


@pytest.mark.parametrize("grown,expected", [(True, {"V", "W_r"}), (False, set())])
def test_route_score_gradient_regime_rests_on_the_parameters_upstream_of_the_scores(grown, expected):
    """The route's score gradient c <g, v_e - u> / S (a coefficient's, a sum over the value coordinates): the router
    W_r and V upstream of the scores, not the members W_e, whose gradient (the weights times g) reads none; a fixed
    value width states nothing."""
    from tensor_engine import Graph
    from tensor_engine.assumptions import COEFFICIENT_GRADIENT_INDEPENDENCE
    g = Graph(positions=Mono.of(positions=1))
    d_in, n, out = g.dim("in"), g.dim("hidden", **({"width": 1} if grown else {})), g.dim("out")
    group, top = g.dim("experts", base_size=8, experts=1, top=1), g.dim("top", base_size=2, top=1)
    h = g.linear(g.input("x", d_in, encoding="dense"), n, "V")
    scores = g.act(g.linear(h, group, "W_r"), "sigmoid", "scores")
    g.loss(g.linear(g.route(scores, g.grouped(h, group, n, "W_e"), group, top, "routed"), out, "R"))
    assert_carriers(_carriers(g, COEFFICIENT_GRADIENT_INDEPENDENCE), expected, ("route score", grown))


@pytest.fixture
def ungated(monkeypatch):
    """Regimes declared at every count, a fixed one too (`claims.core.growing` off): what each
    reading rests on wherever its sum grows."""
    from tensor_engine.claims import core
    monkeypatch.setattr(core, "growing", lambda count: True)


def _regimes_by_input(op, assumptions, xs=None, g=ONE, p=None, factor=ONE):
    """{input index: the regimes ``op``'s backward reads for it} (`claims.core.regimes_read`), and its
    gradients (unit scales by default)."""
    from tensor_engine import rules
    from tensor_engine.claims.core import regimes_read
    with regimes_read(len(op.inputs)) as log:
        grads = rules.backward(op, [ONE] * len(op.inputs) if xs is None else xs, g, p,
                               factor if op.has_factor else None, assumptions)
    out: dict = {}
    for index, regime in log:
        out.setdefault(index, set()).add(regime)
    return out, grads


def test_hyper_residual_backward_regimes_belong_to_their_own_gradient(ungated):
    """The stream's gradient M g reads no regime, the mixing's and the write's the coefficient gradient's, the
    branch's sum_k c_k g_k the stream gradient's; at init the coefficients' also uncorrelated summed coordinates and
    the branch's its terms' orthogonality; each, a counted sum, its terms' moments (`claims.core.gradient_of`; the
    conformance graph's streams are fixed, so the gate is off)."""
    from tensor_engine.assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, ORTHOGONAL_TERMS, SUM_TERM_MOMENTS,
                                           UNCORRELATED_SUMMED_COORDINATES)
    from tensor_engine.primitives import hyper_residual
    from tensor_engine.primitives.hyper_residual import STREAM_GRADIENT_INDEPENDENCE
    op = next(o for o in hyper_residual.conformance_graph().ops if o.kind == "hyper_residual")
    for scale, init in ((GradientScale.TRAINING, False), (GradientScale.INIT, True)):
        coefficient = {COEFFICIENT_GRADIENT_INDEPENDENCE, SUM_TERM_MOMENTS, *(UNCORRELATED_SUMMED_COORDINATES,) * init}
        assert _regimes_by_input(op, Assumptions(gradient_scale=scale))[0] == {
            1: coefficient, 2: coefficient,
            3: {STREAM_GRADIENT_INDEPENDENCE, SUM_TERM_MOMENTS, *(ORTHOGONAL_TERMS,) * init}}


def test_a_regime_read_in_a_multi_input_backward_must_name_its_gradient():
    """`read_under` fails closed: in the backward of an op with several inputs, a regime read outside `gradient_of`
    raises; a single input needs no name."""
    from tensor_engine.claims.core import gradient_of, read_under, regimes_read
    with regimes_read(2) as log:
        with pytest.raises(RuntimeError, match="outside `gradient_of`"):
            read_under(RANDOM_BACKWARD_INDEPENDENCE)
        with gradient_of(1):
            read_under(RANDOM_BACKWARD_INDEPENDENCE)
        with pytest.raises(IndexError, match="gradient_of"), gradient_of(2):
            read_under(RANDOM_BACKWARD_INDEPENDENCE)
    assert log == [(1, RANDOM_BACKWARD_INDEPENDENCE)]
    with regimes_read(1) as log:
        read_under(RANDOM_BACKWARD_INDEPENDENCE)
    assert log == [(0, RANDOM_BACKWARD_INDEPENDENCE)]


def _backward_corpus():
    """Graphs that together use every primitive, with growing sums (heads, head dims, positions, members)."""
    from tensor_engine import Graph
    from tensor_engine.primitives import conformance_cases
    from tests import models_coverage as C
    yield from (case.graph() for case in conformance_cases().values())
    yield from (C.shared_qk_attention(), M.deep_transformer(), M.completep_transformer(), M.hdit_graph(),
                M.dropout_mlp(), C.rope_on_fixed_input())
    g = Graph()
    g.loss(g.scale(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("out"), "W"), name="scaled"))
    yield g


def _symbolic_backward(op, scale):
    """`_regimes_by_input` at generic symbolic scales (no two readings coincide by accident) and the gradient scale
    ``scale``."""
    from tensor_engine import rules
    p = None if op.param is None else rules.ParamScales(Mono.of(sigma=1), Mono.of(mu=1), Mono.of(grown=1))
    return _regimes_by_input(op, Assumptions(gradient_scale=scale), [Mono.of(**{f"x{i}": 1}) for i in
                             range(len(op.inputs))], Mono.of(g=1), p, Mono.of(factor=1))


def _backward_switches():
    """(op, input index, init gradient, training gradient, whether a regime is declared for it at both gradient scales)
    for every backward reading in `_backward_corpus` that differs between the init and the training gradient scale,
    and the kinds seen. The terms' moments, stated at every counted read, declare no regime."""
    from tensor_engine.assumptions import SUM_TERM_MOMENTS
    seen, switches = set(), []
    for graph in _backward_corpus():
        for op in graph.ops:
            seen.add(op.kind)
            (init_read, init), (training_read, training) = (_symbolic_backward(op, s) for s in ("init", "training"))
            switches += [(op, i, a, b, all(read.get(i, set()) - {SUM_TERM_MOMENTS}
                                           for read in (init_read, training_read)))
                         for i, (a, b) in enumerate(zip(init, training)) if a != b]
    return switches, seen


def test_every_backward_reading_that_changes_in_training_declares_its_regime(ungated):
    """A backward rule whose gradient to an input differs between the init and the training gradient scale (an
    independent sum read aligned in training) rests on a regime it declares for that input's gradient, at both
    gradient scales (a claim's `Claim.regime` or `read_under`, under `gradient_of`), which
    `provenance.backward_regimes` gives the parameters upstream of it. Declared at every count: at a fixed one the
    regime says nothing and is not stated (`test_an_undeclared_backward_switch_only_adds_terms`)."""
    switches, seen = _backward_switches()
    assert seen == primitives.KINDS
    assert {"attend", "contract", "delta_rule", "hyper_residual", "linear", "mix", "route", "shortconv"} <= {
        op.kind for op, *_ in switches}
    assert not [(op.kind, op.output.name, i) for op, i, _, _, declared in switches if not declared]


def _rereads():
    """The undeclared switches whose init terms are not all among the training ones: a sum read differently, not a
    term added."""
    def groups(x):
        return set(x.groups) if isinstance(x, Envelope) else {(x,)}
    switches, _ = _backward_switches()
    return [(op.kind, op.output.name, i, str(a), str(b)) for op, i, a, b, declared in switches
            if not declared and not groups(a) <= groups(b)]


def test_an_undeclared_backward_switch_only_adds_terms(monkeypatch):
    """With the shipped gate a switch at a fixed count declares no regime; it may then only add terms (the grown part's
    reading, present in training only), never read a sum differently: a gate keyed on a count other than the summed
    one leaves a re-read sum undeclared. The check can fire: with every gate closed the re-read sums surface."""
    from tensor_engine.claims import core
    assert not _rereads()
    monkeypatch.setattr(core, "growing", lambda count: False)
    assert {kind for kind, *_ in _rereads()} == {"attend", "contract", "delta_rule", "hyper_residual", "mix", "route"}


def test_backward_regimes_belong_to_the_gradient_that_reads_them(monkeypatch):
    """Soundness of the per-input tags. The readings (a claim's `Claim.exponent`, a sum's gain) made under
    `gradient_of(i)` of an input with a regime reach that input's gradient and no other, and one of them reaches it (a
    reading may only size a statement, e.g. a declared P_eff). Each reading adds a fresh axis to
    all its terms (no term's dominance changes); the gradients that carry it are the ones it computes."""
    from tensor_engine import rules
    from tensor_engine.claims import core
    made, claims = [], set()

    def probe(fn):
        def probed(*args, **kwargs):
            if args and isinstance(args[0], core.Claim):
                claims.add(args[0].name)
            axis = f"probe{len(made)}"
            made.append((core._GRADIENT_OF.get(), axis))
            out = fn(*args, **kwargs)
            fresh = Mono.of(**{axis: 1})
            return out + fresh if isinstance(out, Mono) else [t + fresh for t in out]
        return probed

    for owner, name in ((core.Claim, "exponent"), (rules, "aligned_gain"), (rules, "sum_gains")):
        monkeypatch.setattr(owner, name, probe(getattr(owner, name)))
    checked, wrong = set(), []
    for graph in _backward_corpus():
        for op in graph.ops:
            for scale in ("init", "training"):
                made.clear()
                read, grads = _symbolic_backward(op, scale)
                carriers = [j for j, grad in enumerate(grads) if grad is not None]
                reached = {}                        # tagged input -> the gradients its readings reach
                for index, axis in made:
                    if isinstance(index, int) and read.get(index):
                        hit = {j for j in carriers if axis in grads[j].axes}
                        reached.setdefault(index, set()).update(hit)
                if reached:
                    checked.add(op.kind)
                wrong += [(op.kind, op.output.name, scale, i, sorted(r)) for i, r in reached.items() if r != {i}]
    assert "delta_rule_readout_moment" in claims     # the memory gain is a term of this claim
    assert {"attend", "contract", "delta_rule", "hyper_residual", "linear", "mix", "route"} <= checked
    assert not wrong


def _hyper_graph(width=False, streams=False):
    """tokens -> embed -> n stream copies -> one multi-stream residual block (pre / post gates, a Sinkhorn mixing, an
    MLP branch) -> collapse -> head; ``width`` / ``streams``: whether the features / the streams grow."""
    from tensor_engine import Graph
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", **({"streams": 1} if streams else {}))
    growth = {"width": 1} if width else {}
    d, d_ff = g.dim("d", **growth), g.dim("d_ff", **growth)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    X = g.stream(g.expand(x, (n, d), "copies", new=(0,)), "stream", depth=Mono.of(depth=1))
    xh = g.norm(X, "xh", gain=False)
    A, C = (g.act(g.linear(xh, (n,), "W_" + name), "sigmoid", name=name) for name in ("pre", "post"))
    B = g.sinkhorn(g.linear(xh, (n, n), "W_res"), n, n, "B")
    h = g.norm(g.mix(A, X, n, "read"), "ln")
    branch = g.linear(g.act(g.linear(h, d_ff, "W_up"), "relu", name="act"), d, "W_down")
    X = g.hyper_residual(X, B, C, branch, "res")
    g.loss(g.linear(g.norm(g.mix(A, X, n, "collapse"), "ln_f"), vocab, "head"))
    return g


@pytest.mark.parametrize("grown,expected", [(True, {"embed", "ln", "W_pre", "W_post", "W_res", "W_up", "W_down"}),
                                            (False, set())])
def test_hyper_residual_coefficient_gradients_are_stated_only_for_a_growing_feature_sum(grown, expected):
    """The mixing's and the write's gradients sum over the stream's feature coordinates (a coefficient's): a fixed
    feature width states nothing."""
    from tensor_engine.assumptions import COEFFICIENT_GRADIENT_INDEPENDENCE
    found = _carriers(_hyper_graph(width=grown), COEFFICIENT_GRADIENT_INDEPENDENCE)
    assert_carriers(found, expected, ("hyper coefficient", grown))


@pytest.mark.parametrize("streams", [0, 1], ids=["fixed_streams", "growing_streams"])
def test_hyper_residual_stream_gradient_regime_is_gated_on_the_stream_count(streams):
    """The branch's gradient sum_k c_k g_k sums over the streams (`STREAM_GRADIENT_INDEPENDENCE`, gated on their
    count): the backward reads it for growing streams only, and its init reading the terms' orthogonality
    (`ORTHOGONAL_TERMS`: the identity's lower side) at any count. The builder rejects a growing stream axis, so the rule is read on the
    conformance op with its stream dim replaced (and the copy axis the builder records with it); a derivation meets
    fixed streams only, stating none."""
    from tensor_engine import Graph
    from tensor_engine.assumptions import ORTHOGONAL_TERMS
    from tensor_engine.graph import Op, Tensor
    from tensor_engine.primitives import hyper_residual
    from tensor_engine.primitives.hyper_residual import STREAM_GRADIENT_INDEPENDENCE
    op = next(o for o in hyper_residual.conformance_graph().ops if o.kind == "hyper_residual")
    stream = op.inputs[0]
    n = Graph().dim(stream.dims[0].name, **({"streams": 1} if streams else {}))
    resized = Op(op.kind, (Tensor(stream.name, (n, *stream.dims[1:])), *op.inputs[1:]), op.output, op.param,
                 {**op.attrs, "copy_axis": n})
    read, _ = _regimes_by_input(resized, Assumptions())
    assert (STREAM_GRADIENT_INDEPENDENCE in read.get(3, set())) == bool(streams)
    assert ORTHOGONAL_TERMS in _regimes_by_input(resized, Assumptions(gradient_scale=GradientScale.INIT))[0][3]
    if streams:
        with pytest.raises(DerivationError, match="growing stream axis"):
            _hyper_graph(streams=True)
    else:
        assert _carriers(_hyper_graph(), STREAM_GRADIENT_INDEPENDENCE) == set()


def test_stream_gradient_independence_rests_on_the_parameters_upstream_of_the_branch(ungated):
    """The multi-stream residual's branch gradient sum_k c_k g_k: the block's parameters and the embedding (upstream
    through the stream), not the head's collapse gate or readout, which carry only the coefficient gradients' regime
    (the collapse mix's weights); frozen block parameters carry neither. The conformance graph's streams are fixed, so
    the gate is off."""
    from tensor_engine import ADAM, derive_for
    from tensor_engine.assumptions import COEFFICIENT_GRADIENT_INDEPENDENCE
    from tensor_engine.primitives import hyper_residual
    from tensor_engine.primitives.hyper_residual import HyperResidual, STREAM_GRADIENT_INDEPENDENCE
    assert STREAM_GRADIENT_INDEPENDENCE not in HyperResidual.assumes
    block = {"embed", "ln", "W_pre", "S_pre", "W_post", "S_post", "W_res", "S_res", "W_up", "W_down"}
    g = hyper_residual.conformance_graph()
    d = derive_for(g, ADAM)
    head = {STREAM_GRADIENT_INDEPENDENCE: set(), COEFFICIENT_GRADIENT_INDEPENDENCE: {"W_head_pre", "S_head_pre"}}
    for stated, extra in head.items():
        assert_carriers(_carried(d, stated), block | extra, ("hyper stream", stated.name, False))
    g.freeze("W_up", "W_down")
    d = derive_for(g, ADAM)
    for stated, extra in head.items():
        assert_carriers(_carried(d, stated), block - {"W_up", "W_down"} | extra, ("hyper stream", stated.name, True))


def _routed_experts(cut=None):
    """x -> A -> router (a linear map on the routed experts dim); x -> B -> broadcast experts -> batched experts C; a
    top-k route -> R. ``cut``: A frozen, or B's output detached before the experts (B then reaches the loss through a
    dense readout D only)."""
    from tensor_engine import Graph, Mono
    g = Graph(positions=Mono.of(positions=1))
    d_in, d, out = g.dim("in"), g.dim("d", width=1), g.dim("out")
    experts, top = g.dim("experts", base_size=8, experts=1, top=1), g.dim("top", base_size=2, top=1)
    x = g.input("x", d_in, encoding="dense")
    a, b = g.linear(x, d, "A"), g.linear(x, d, "B")
    scores = g.act(g.linear(a, experts, "router"), "sigmoid", "scores")
    member_in = g.stop_gradient(b, "b_detached") if cut == "stop_gradient" else b
    values = g.grouped(g.act(g.grouped(member_in, experts, d, "expert"), "relu", "hidden"), experts, d, "C")
    y = g.linear(g.route(scores, values, experts, top, "routed"), out, "R")
    g.loss(g.add(y, g.linear(b, out, "D"), "sum") if cut == "stop_gradient" else y)
    if cut == "frozen":
        g.freeze("A")
    return g


@pytest.mark.parametrize("cut,expected", [(None, {"A", "B"}), ("frozen", {"B"}), ("stop_gradient", {"A"})])
def test_aligned_members_rest_on_the_parameters_upstream_of_the_grown_blocks(cut, expected):
    """claims.SPARSE_ALIGNED_SUM's regime: the routed router's and the broadcast experts' grown blocks summed over the
    active ones (A, B), not the batched experts' input (expert: C sums no members) or the readouts; at the init
    gradient scale only Adam's eps onset reading at the training scale (`solve.eps_readings`) reads the grown parts, so
    the same parameters rest on it."""
    from tensor_engine.assumptions import ALIGNED_MEMBERS
    assert_carriers(_carriers(_routed_experts(cut), ALIGNED_MEMBERS), expected, ("routed experts", cut))
    init = Assumptions(gradient_scale="init")
    assert_carriers(_carriers(_routed_experts(cut), ALIGNED_MEMBERS, assumptions=init), expected,
                    ("routed experts", cut))


@pytest.mark.parametrize("optimizer,experts_axes,top_axes,per_block,aligned", [
    ("adam", {"experts": 1, "top": 1}, {"top": 1}, {"A", "B"}, {"A", "B"}),
    ("adam", {"experts": 1, "top": 1}, {}, {"A", "B"}, set()),
    ("adam", {}, {}, set(), set()),
    ("adam", {"top": 1}, {"top": 1}, set(), {"A", "B"}),
    ("muon", {"experts": 1, "top": 1}, {"top": 1}, set(), set()),
], ids=["growing_top", "fixed_top", "fixed_experts_and_top", "fixed_experts_per_top", "flat"])
def test_routed_grown_block_statements(optimizer, experts_axes, top_axes, per_block, aligned):
    """W's grown part acts on a gradient on top of the experts' blocks (`defn.matrix.routed_grown`): read block by block
    (`PER_BLOCK_ACTION`) where N / k grows, not where N and k grow together; the blocks' coherent sum
    (`ALIGNED_MEMBERS`) is about the active blocks, so a fixed top states nothing. A flat (Muon) update is read whole,
    at its operator norm, and rests on neither."""
    from tensor_engine import ADAM, MUON, Graph
    from tensor_engine.assumptions import ALIGNED_MEMBERS, PER_BLOCK_ACTION
    g = Graph(positions=Mono.of(positions=1))
    d_in, d, out = g.dim("in"), g.dim("d", width=1), g.dim("out")
    experts = g.dim("experts", base_size=8, **experts_axes)
    top = g.dim("top", base_size=2, **top_axes)
    x = g.input("x", d_in, encoding="dense")
    scores = g.act(g.linear(g.linear(x, d, "A"), experts, "router"), "sigmoid", "scores")
    values = g.linear(g.linear(x, d, "B"), (experts, d), "W")
    g.loss(g.linear(g.route(scores, values, experts, top, "routed"), out, "R"))
    from tensor_engine import derive_for
    d = derive_for(g, {"adam": ADAM, "muon": MUON}[optimizer], Assumptions())
    case = (optimizer, tuple(experts_axes), tuple(top_axes))
    assert_carriers(_carried(d, PER_BLOCK_ACTION), per_block, ("routed grown", "per block", case))
    assert_carriers(_carried(d, ALIGNED_MEMBERS), aligned, ("routed grown", "aligned", case))


def test_aligned_members_are_read_from_the_shared_claim(monkeypatch):
    """Replacing claims.SPARSE_ALIGNED_SUM's regime moves what both readers' upstream parameters rest on."""
    from dataclasses import replace

    from tensor_engine import ADAM, claims, derive_for
    from tensor_engine.assumptions import ALIGNED_MEMBERS, Stated
    from tests.patching import patch_claim
    other = Stated("other members", "a replaced regime")
    patch_claim(monkeypatch, claims, "SPARSE_ALIGNED_SUM", replace(claims.SPARSE_ALIGNED_SUM, regime=other))
    d = derive_for(_routed_experts(), ADAM)
    assert_carriers(_carried(d, other), {"A", "B"}, ("routed experts", None))
    assert _carried(d, ALIGNED_MEMBERS) == set()


def _stream_graph(normalized):
    """tokens -> embedding -> a stream with one block (a linear layer) -> readout; no norm op: only the residual
    renormalises, when ``normalized``."""
    from tensor_engine import Graph, Mono
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(h, d, "W_block"), "res", normalized="step" if normalized else None)
    g.loss(g.linear(h, vocab, "unembed"))
    return g


def test_a_floored_divisors_lower_side_is_stated_by_everything_that_normalises_with_an_eps():
    """The eps-aware rules are upper bounds under every row law: where a consumer reads the output's scale, or the
    gradient passes the divisor, the derivation states that side attained, per op (here behind a dense data input and
    a depth-growing stream, where no init certificate is derived: `test_norm_init_certificate`); an eps-free norm
    states neither."""
    from tensor_engine import ADAM, Graph, derive_for
    from tensor_engine.assumptions import FLOOR_SIDES, floor_attained

    def norm_graph(**kwargs):
        g = Graph()
        d_in, width, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
        h = g.norm(g.linear(g.input("x", d_in, encoding="dense"), width, "W_in"), "ln", **kwargs)
        g.loss(g.linear(h, d_out, "W_out"))
        return g

    def stated(graph, name):
        found = derive_for(graph, ADAM).stated
        return [side for side in FLOOR_SIDES
                if {floor_attained(side, name), floor_attained(side, name).remainder} <= set(found)]

    for kwargs in ({}, {"gain": False}, {"kind": "l2"}, {"kind": "l2", "gain": False}):
        assert stated(norm_graph(**kwargs), "ln") == list(FLOOR_SIDES), kwargs
        assert stated(norm_graph(eps=0.0, **kwargs), "ln") == [], kwargs
    normalized = _stream_graph(normalized=True)                 # nGPT's renormalisation
    residuals = [op.output.name for op in normalized.ops if op.kind == "residual"]
    assert residuals and all(stated(normalized, name) == list(FLOOR_SIDES) for name in residuals)
    for g in (M.mlp(2), _stream_graph(normalized=False)):
        assert not [s for s in derive_for(g, ADAM).stated if s.name.startswith("floored divisor")]


def test_graph_builders_are_the_primitives():
    from tensor_engine.graph import Graph
    for primitive in primitives.PRIMITIVES.values():
        for name in primitive.builders:
            assert getattr(Graph, name) is getattr(type(primitive), name)


def test_per_op_keys_and_positions_override_the_graph_defaults():
    from tensor_engine import Graph, Mono
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(positions=1))
    d = g.dim("d", width=1)
    x = g.stream(g.linear(g.input("x", g.dim("in")), d, "embed"), "s", depth=Mono.of(depth=1))
    q = g.linear(x, d, "W_q", positions=Mono.of(batch=1))
    scores = g.contract(q, q, over=d, name="scores", keys=Mono.of(window=1))
    with pytest.raises(DerivationError, match="causal key count grows differently by direction"):
        g.softmax(scores, "causal_probs")   # cb7da2fc: a causal softmax reads min(queries, keys) of the contract's pairs
    g.softmax(scores, "probs", mask="none")
    g.softmax(scores, "causal_probs", keys=Mono.of(window=1))
    g.linear(x, d, "W_v")
    ops = {op.output.name: op for op in g.ops}
    assert ops["W_q"].attrs["positions"] == Mono.of(batch=1) and ops["W_v"].attrs["positions"] == g.positions
    assert all(ops[name].attrs["keys"] == Mono.of(window=1) for name in ("scores", "probs", "causal_probs"))
    assert ops["embed"].attrs["positions"] == g.positions


def test_conformance_measures_a_graph_without_token_inputs():
    """validate.measure builds every input from its encoding and the targets from the loss input: no tokens needed."""
    from tensor_engine import ADAM, Graph
    from tensor_engine.validate import measure
    g = Graph()
    h = g.act(g.linear(g.input("x", g.dim("feats"), encoding="dense"), g.dim("hidden", width=1), "W_in"), "relu")
    g.loss(g.linear(h, g.dim("classes"), "W_out"), CROSS_ENTROPY)
    _, _, data, _ = measure(g, ADAM, "width", (1, 2), {"feats": 8, "hidden": 16, "classes": 5}, {}, seq=2, batch=2,
                         seeds=1)
    assert {("forward", "W_out"), ("delta", "W_in"), ("param", "W_in")} <= set(data[2])


@pytest.mark.parametrize("fn", sorted(activations.ACTIVATIONS))
def test_declared_zero_facts_match_the_executed_function(fn):
    a = activations.ACTIVATIONS[fn]
    assert activations.at_zero(fn) == (a.zero_at_zero, a.derivative_at_zero == 0)


@pytest.mark.parametrize("fn", sorted(activations.ACTIVATIONS))
def test_declared_flat_pieces_match_the_executed_function(fn):
    """Each piece between breakpoints is declared `flat` iff the executed derivative is 0 at every sample inside it."""
    import torch
    a = activations.ACTIVATIONS[fn]
    ends = (-math.inf, *a.breakpoints, math.inf)
    assert set(a.flat) <= set(zip(ends, ends[1:]))
    for low, high in zip(ends, ends[1:]):
        lo = low if math.isfinite(low) else high - 8.0 if math.isfinite(high) else -4.0
        hi = high if math.isfinite(high) else lo + 8.0
        x = torch.linspace(lo, hi, 66, dtype=torch.float64)[1:-1].requires_grad_()
        (dy,) = torch.autograd.grad(activations.resolve(a.torch)(x).sum(), x)
        assert bool((dy == 0).all()) == ((low, high) in a.flat), (low, high)
        if (low, high) in a.flat:           # phi is that constant on the closed piece (`Activation.flat_value`)
            closed = torch.tensor([e for e in (low, high) if math.isfinite(e)], dtype=torch.float64)
            values = {float(v) for v in activations.resolve(a.torch)(torch.cat([x.detach(), closed]))}
            assert len(values) == 1 and a.flat_value(lo) in values


def test_a_derivation_through_an_activation_at_an_exact_zero_needs_no_torch():
    """The structural-zero analysis reads the declared activation facts, so deriving a graph whose activation's input
    is identically zero at init (a zero-initialised linear before it) does not import torch."""
    import subprocess
    import sys
    code = ("import sys; from tensor_engine import Graph, derive_for, ADAM; g = Graph(); "
            "h = g.act(g.linear(g.input('x', g.dim('i')), g.dim('h', width=1), 'W1', zero_init=True), 'gelu'); "
            "g.loss(g.linear(h, g.dim('o'), 'W2')); derive_for(g, ADAM); print('torch' in sys.modules)")
    from pathlib import Path
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert (out.returncode, out.stdout.strip()) == (0, "False"), out.stderr


def test_scheduling_runs_with_torch_unavailable():
    """Core coefficient derivation needs no torch, including the conditional Adam clock-bound reading."""
    import subprocess
    import sys
    from pathlib import Path

    code = ("import sys; sys.modules['torch'] = None; "
            "from tensor_engine.calculus import Elementwise, Identity; "
            "from fractions import Fraction; "
            "from tensor_engine.sde import TrainingScale, schedule; "
            "scale = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2)); "
            "from tensor_engine.assumptions import REPRESENTABLE_SECOND_MOMENT; "
            "schedule(Identity(), scale); "
            "schedule(Elementwise(), scale); "
            "s = schedule(Elementwise(), scale, betas=(0.5, 0.75), eps=2**-60); "
            "assert REPRESENTABLE_SECOND_MOMENT in s.assumes; "
            "assert sys.modules['torch'] is None; print('ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert (out.returncode, out.stdout.strip()) == (0, "ok"), out.stderr


def test_a_family_endpoint_is_its_equal_activation_and_outside_the_range_is_refused():
    """leaky_relu at slope 0 is relu and at 1 the identity (as the frontend reads them); beyond [0, 1] or an
    unknown option is a ValueError, never a registry KeyError."""
    from tensor_engine.graph import Graph

    g = Graph()
    x = g.linear(g.input("x", g.dim("in")), g.dim("d", width=1), "W")
    assert g.act(x, "leaky_relu", "r", negative_slope=0.0).producer.attrs["fn"] == "relu"
    assert g.act(x, "leaky_relu", "i", negative_slope=1.0).producer.attrs["fn"] == "identity"
    assert g.act(x, "leaky_relu", "l", negative_slope=0.3).producer.attrs["negative_slope"] == 0.3
    with pytest.raises(DerivationError, match="negative_slope in"):
        g.act(x, "leaky_relu", "bad", negative_slope=2.0)
    with pytest.raises(ValueError, match="not its parameter"):
        g.act(x, "relu", "bad2", negative_slope=0.3)


def _normed_axes(over_of, dims_of):
    """The axes an RMS norm over ``over_of(g, d)`` of a lookup shaped ``dims_of(d, h)`` declares it renormalises
    (`Primitive.overlap_carry`), None where it declares no carry."""
    from tensor_engine import Graph
    g = Graph()
    d, h = g.dim("d", width=1), g.dim("h", width=1)
    out = g.norm(g.linear(g.input("tokens", g.dim("vocab")), dims_of(d, h), "embed"), "ln", over=over_of(g, d))
    carry = primitives.of(out.producer).overlap_carry(out.producer, 0)
    return None if carry is None else carry.axes


def test_the_norm_carry_follows_the_normed_axis_and_declines_where_dims_repeat():
    """A norm over one of two distinct dims names its axis; over one axis of (d, d) the Dim does not say which, so no
    carry (the maps contracting the other axis would otherwise gain an overlap); groups name no one statistic."""
    from tensor_engine.graph import Reduction
    assert _normed_axes(lambda g, d: (d,), lambda d, h: (h, d)) == (1,)
    assert _normed_axes(lambda g, d: Reduction.of(g, (d,), "ln", ((3,), 4)), lambda d, h: (d, d)) is None
    assert _normed_axes(lambda g, d: Reduction.of(g, (d,), "ln", None, groups=2), lambda d, h: (h, d)) is None


def test_overlap_carries_only_position_preserving_sums():
    # test_primitive_hooks guards the absence of overrides; here check the theorem domain.
    from tensor_engine.overlap import Carry, Role
    g = _stream_graph(normalized=False)
    summed = g.add(g.tensors["res"], g.tensors["res"], "twice").producer
    width = g.dim("w", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    spread = g.add(h, g.slice(h, (width,), "token", position_index=(1, slice(0, 1))), "spread").producer
    table, rows = g.input("table", width, encoding="dense"), g.input("rows", width, encoding="dense")
    table.layout, rows.layout = (g.counts.seq, width), ("batch", g.counts.seq, width)
    shared = g.add(table, rows, "shared").producer           # the table broadcast over the batch
    for op in (summed, shared):
        assert [primitives.of(op).overlap_carry(op, i) for i in range(2)] == [Carry(Role.SUM)] * 2
    assert [primitives.of(spread).overlap_carry(spread, i) for i in range(2)] == [None, None]    # over the positions
    res = _stream_graph(normalized=True).tensors["res"].producer
    assert [primitives.of(res).overlap_carry(res, i) for i in range(2)] == [None, None]


def _padded_pool_op():
    """A dilated, padded max pool over a 1x1 map: each window holds only padding."""
    from tensor_engine.graph import Graph
    g = Graph()
    width = g.dim("width", width=1)
    x = g.reshape(g.input("x", width, encoding="dense"), (width,), "spatial")
    x.producer.attrs.update(physical_shape=("batch", width, 1, 1), source_batch_axis=0)
    config = {"kind": "max", "kernel_size": 2, "stride": 2, "padding": 1, "dilation": 2}
    return g.spatial_pool(x, "pooled", config, input_shape=x.physical_layout).producer


def test_a_max_pool_whose_window_can_lie_in_padding_is_not_forward_zero():
    """Such a window pools to -inf, not to zero of a zero input."""
    import torch
    import torch.nn.functional as F
    assert F.max_pool2d(torch.zeros(1, 1, 1, 1), 2, 2, 1, 2).isinf().all()
    op = _padded_pool_op()
    assert not primitives.PRIMITIVES["spatial_pool"].forward_zero(op, [True], None)


def test_a_positions_concat_on_unplaced_parts_links_every_axis_of_its_parts():
    """The frontend's torch.cat along a recorded axis of parts without a layout: each part's dims link to the output's."""
    from tensor_engine.graph import Graph
    g = Graph()
    d = g.dim("d", width=1)
    parts = [g.input(name, d, encoding="dense") for name in "ab"]
    for part in parts:
        part.layout = part.placement = None
    op = g.concat(parts, (d,), "joined", along="positions", physical_axis=1).producer
    links = primitives.PRIMITIVES["concat"].axis_links(op)
    assert links == [[("out", 0), ("in", 0, 0), ("in", 1, 0)]]


def test_without_the_core_a_relu_stays_kinked(monkeypatch):
    from tensor_engine import Graph, core, onset
    from tensor_engine.jets import Jet

    g = Graph()
    x = g.input("x", g.dim("d"), encoding="dense")
    op = g.act(x, "relu").producer
    scale = g.scale(op.output, ONE).producer
    norm = g.norm(scale.output, "n", kind="l2", clamp=True, eps=1e-5, gain=False).producer
    assert primitives.of(norm).kinked(norm) and primitives.of(norm).scalar_function(norm) is None
    assert onset._singular_kinks(g) == [x.name]  # the floor is a kink in the norm, not in each scalar input
    monkeypatch.setattr(core, "_LIB", None)
    assert primitives.of(op).kinked(op)
    assert {x.name, scale.output.name} <= set(onset._singular_kinks(g))
    p = primitives.of(scale)
    assert p.scalar_function(scale) is None and p.jet(scale, [Jet.source()]) is None
    assert p.scalar_multiplier(scale) is None and not p.output_factor(scale)


def test_sinkhorn_scalar_map_finishes_on_the_shared_iteration_dag(tmp_path):
    """The native call cannot be interrupted by a Python alarm. Bound a fresh process, including startup."""
    import os
    import subprocess
    import sys

    log = tmp_path / "queries"
    subprocess.run([sys.executable, "-c", """
from tensor_engine import Graph
from tensor_engine.primitives import of
g = Graph()
r, c = g.dim("r", base_size=4), g.dim("c", base_size=4)
x = g.input("logits", (r, c), encoding="dense")
op = g.sinkhorn(x, r, c, "mixing", iters=20).producer
assert of(op).scalar_function(op) is None
"""], check=True, timeout=60, env={**os.environ, "TE_CORE_LOG": str(log)})
    assert any(line.startswith("scalar.map ") and line.endswith("\tok 0 0 0 _") for line in log.read_text().splitlines())
