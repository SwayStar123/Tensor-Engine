"""Area Attention: the rules for contract / softmax / attend compute what their claims (tensor_engine/claims/attention.py)
say.

(a) ``test_*_matches_rule``: the claim's exponent reading reproduces what the current rule computes (passes with or
    without the routing change).
(b) ``test_*_drives_rule``: changing the claim's coefficient changes the rule's output, i.e. the rule computes from
    the claim (no literal of its own). These need the rule routing reported with the claims (rules.py importing and
    using the claims) and fail until it is integrated.
"""
from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.attend import attend

from fractions import Fraction as F

import pytest

from tensor_engine import Mono, claims, rules
from tensor_engine.assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, CONTRACT_GRADIENT_INDEPENDENCE,
                                       VALUES_GRADIENT_INDEPENDENCE)
from tensor_engine.claims import (ATTEND_BACKWARD_PROBS, ATTEND_BACKWARD_PROBS_ALIGNED, ATTEND_BACKWARD_VALUES,
                                  ATTEND_BACKWARD_VALUES_ALIGNED, ATTENTION_SCORE_SCALE_MOMENT, CONTRACT_BACKWARD_KEYS,
                                  CONTRACT_BACKWARD_KEYS_ALIGNED, CONTRACT_BACKWARD_QUERIES,
                                  CONTRACT_BACKWARD_QUERIES_ALIGNED, CONTRACT_INIT_FORWARD, CONTRACT_SELF_DIAGONAL,
                                  SOFTMAX_DERIVATIVE, SOFTMAX_UNIFORM_INIT)
from tensor_engine.claims.core import claims_used, growing, regimes_read
from tensor_engine.exponents import ONE, mono_max
from tensor_engine.graph import Graph, total_size
from tests import bands
from tests.patching import patch_claim, with_constants
from tests.coherence import coherent

N = Mono.of(width=1)
X_A, X_B = Mono.of(width=F(1, 2)), Mono.of(width=F(-1, 2))    # distinct input scales, so a and b are told apart
G = Mono.of(width=F(-1))                                         # an output-gradient scale
FACTOR = Mono.of(width=F(-1))

ASSUMPTIONS = [rules.Assumptions(), rules.Assumptions(gradient_scale="init"),
               rules.Assumptions(gradient_scale="init", value_independence="1/2"),
               rules.Assumptions(gradient_scale="init", value_independence="0"),
               rules.Assumptions(value_independence="1/2")]


class _Ctx:
    """Minimal evaluation context for calling a forward/delta rule directly."""
    channel = "shared"

    def __init__(self, assumptions=rules.Assumptions()):
        self.assumptions = assumptions

    def factor(self, op):
        return FACTOR

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass

    def emit(self, *args):
        pass


def _op(graph, kind):
    return next(op for op in graph.ops if op.kind == kind)


def _patch(monkeypatch, claim, value):
    """Read ``value`` in place of the claim object ``claim`` (found in `tensor_engine.claims` by identity)."""
    name = next(k for k, v in vars(claims).items() if v is claim)
    patch_claim(monkeypatch, claims, name, value)


def _with_terms(claim, terms):
    return claim.__class__(**{**claim.__dict__, "terms": terms})


POSITIONS = {"growing": Mono.of(seq=1), "fixed": ONE, "shrinking": Mono.of(seq=1, nheads=-1)}


def _block(self_contract: bool = False, positions: str = "growing") -> Graph:
    """One attention block over a growing number of positions (seq axis) with a width-scaled head_dim, so every
    count the rules use is nontrivial (``positions``: how their number grows, `POSITIONS`; "shrinking" also shrinks
    along an axis the head dim shrinks along); ``self_contract``: scores = q . q (a self-contraction)."""
    g = Graph(seq=POSITIONS[positions])
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads = g.dim("heads", nheads=1) if positions == "shrinking" else g.dim("heads")
    head_dim = g.dim("head_dim", width=1, **({"nheads": -1} if positions == "shrinking" else {}))
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, q if self_contract else k, over=head_dim, name="scores", scale=None)
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    h = g.add(h, g.linear(o, d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def _common(count, a, coherent_otherwise):
    """Relative size (exponent) of the part of a summed operand aligned with the fixed factor, as the rules
    take it: all of it in training, else 1/sqrt(K_eff)."""
    how = "aligned" if a.gradient_scale == "training" else coherent_otherwise
    return -rules._effective_count(count, how) / 2


# ----- (a) the claims reproduce the current rules ------------------------------------------------------------------

def test_contract_forward_matches_rule():
    op = _op(_block(), "contract")
    size = total_size(op.attrs["over"])
    assert size == N
    (claimed,) = CONTRACT_INIT_FORWARD.exponent(a=X_A, b=X_B, size=size, factor=FACTOR)
    assert rules.forward(op, [X_A, X_B], None, _Ctx()) == [claimed]
    assert claimed == X_A + X_B + rules.init_gain(size) + FACTOR


@pytest.mark.parametrize("n", [2, 3])
def test_a_contract_of_one_source_keeps_its_unproved_moments_stated(n):
    """Execute z . (z sum(z)); integrate its Gaussian moments exactly despite noncoherent parity. The lineage reads it
    coherent (z sum(z) reads z's source at every coordinate), the true 3/2; read CLT, it rests on its premises."""
    from itertools import product
    from math import prod
    from types import SimpleNamespace

    import torch

    from tensor_engine import claim_readers, measurable, provenance
    from tensor_engine.assumptions import CONTRACT_FORWARD_MOMENTS, CONTRACT_FORWARD_PRODUCT_LAW
    from tensor_engine.primitives import of
    from tools import formalization_map as fm

    graph = Graph()
    one, width = graph.dim("one", base_size=1), graph.dim("width", base_size=n, width=1)
    source = graph.input("constant", one, encoding="dense")
    z = graph.linear(source, width, "projection")
    total = graph.feature_reduce(z, width, (), "total", "sum", (-1,), False)
    copied = graph.expand(total, (width,), "copied", new=(0,))
    b = graph.mul(z, copied, "b")
    score = graph.contract(z, b, width, "score")
    graph.loss(score)
    verdict = next(c for c in provenance.init_coherence(graph) if c.op == score.name)
    assert verdict.coherent == verdict.over == (width,)
    for tensor in (z, total, copied, b):
        assert tensor.physical_layout == ("batch", graph.seq, *tensor.dims)
    reading_ctx = _Ctx(rules.Assumptions(init_coherent=()))
    reading_ctx.factor = lambda op: Mono()
    with claims_used() as used:
        reading = rules.forward(score.producer, [Mono(), N / 2], None, reading_ctx)
    assert CONTRACT_INIT_FORWARD in used and CONTRACT_SELF_DIAGONAL not in used
    assert reading == [N]                       # the true RMS exponent is 3/2, so this reading needs its premises

    # This positive quadrature matches Gaussian moments through degree six, with rational weights and integer nodes.
    quadrature = {0: F(7, 18), -1: F(1, 4), 1: F(1, 4), -2: F(1, 20), 2: F(1, 20),
                  -3: F(1, 180), 3: F(1, 180)}
    assert [sum(p * x ** k for x, p in quadrature.items()) for k in range(7)] == [1, 0, 1, 0, 3, 0, 15]
    ctx = SimpleNamespace(factor=lambda op: 1.0, ratios={"width": 1}, size=lambda dim: dim.base_size,
                          numel=lambda dims: prod(dim.base_size for dim in dims))
    input_ms = output_ms = F(0)
    for coordinates in product(quadrature, repeat=n):
        probability = prod(quadrature[x] for x in coordinates)
        weight = torch.tensor(coordinates, dtype=torch.float64).reshape(n, 1)
        values = {source.name: torch.ones(1, 1, 1, dtype=torch.float64)}
        for tensor in (z, total, copied, b, score):
            op = tensor.producer
            values[tensor.name] = of(op).run(op, [values[t.name] for t in op.inputs], weight, ctx)
        assert values[score.name].shape == (1, 1, 1)
        input_ms += probability * F(values[b.name][0, 0, 0].item()) ** 2
        output_ms += probability * F(values[score.name].item()) ** 2
    assert input_ms == n + 2
    assert output_ms == n * (n + 2) * (n + 4)
    assert output_ms == (n + 4) * (n * input_ms)   # the prediction misses a growing factor
    # no weight is the operands' own (both read z), so the product law holds and is derived; the conditional moments
    # fail (given z both rows are fixed) and stay stated
    op, facts, plain = score.producer, measurable.analyse(graph), rules.Assumptions(init_coherent=())
    assert CONTRACT_FORWARD_MOMENTS in measurable.stated(op, facts, plain)
    assert CONTRACT_FORWARD_PRODUCT_LAW not in measurable.stated(op, facts, plain)
    assert [d.name for d in measurable.decided(op, facts, plain)] == [CONTRACT_FORWARD_PRODUCT_LAW.name]
    assert {s.name for s in (CONTRACT_FORWARD_PRODUCT_LAW, CONTRACT_FORWARD_MOMENTS)} <= set(
        fm.conditions(CONTRACT_INIT_FORWARD))
    assert fm.claim_category(CONTRACT_INIT_FORWARD, "Attention",
                             claim_readers.readers()[CONTRACT_INIT_FORWARD.name], total=frozenset()) == fm.CONDITIONAL


def test_contraction_forward_premises_reach_only_the_reading_that_uses_them():
    from tensor_engine import ADAM, derive_for
    from tensor_engine.assumptions import CONTRACT_FORWARD_MOMENTS, CONTRACT_FORWARD_PRODUCT_LAW
    from tensor_engine.primitives import of

    from tensor_engine.model_zoo.models import deep_transformer
    premises = {CONTRACT_FORWARD_PRODUCT_LAW, CONTRACT_FORWARD_MOMENTS}
    ordinary = derive_for(_block(), ADAM)       # q and k from distinct, independent weights: the law is derived
    assert CONTRACT_FORWARD_MOMENTS in ordinary.stated and CONTRACT_FORWARD_PRODUCT_LAW not in ordinary.stated
    assert {(d.name, d.outcome) for d in ordinary.decided} >= {(CONTRACT_FORWARD_PRODUCT_LAW.name, "derived")}
    tied = derive_for(deep_transformer(tied_depth=True), ADAM)    # each layer's q reads the stream W_q wrote
    assert premises <= set(tied.stated)
    for graph in (_block(self_contract=True), _shared_block()):
        derived = derive_for(graph, ADAM)
        op = _op(graph, "contract")
        assert not premises.intersection(of(op).stated(op, derived.assumptions))
        assert not premises.intersection(derived.stated)


def test_contract_self_forward_matches_rule():
    op = _op(_block(self_contract=True), "contract")
    a, b = op.inputs
    assert a is b
    size = total_size(op.attrs["over"])
    assert size == N
    (claimed,) = CONTRACT_SELF_DIAGONAL.exponent(a=X_A, b=X_A, size=size, factor=FACTOR)
    assert rules.forward(op, [X_A, X_A], None, _Ctx()) == [claimed]
    assert claimed == X_A * 2 + N + FACTOR


def test_softmax_forward_and_delta_match_rule():
    op = _op(_block(), "softmax")
    keys = op.attrs["keys"]
    assert keys == Mono.of(seq=1)
    assert rules.forward(op, [Mono()], None, _Ctx()) == SOFTMAX_UNIFORM_INIT.exponent(keys=keys) == [-keys]
    dx = Mono.of(width=F(-1, 2))
    assert rules.delta(op, [Mono()], [dx], None, _Ctx()) == SOFTMAX_DERIVATIVE.exponent(v=dx, keys=keys)
    assert rules.delta(op, [Mono()], [None], None, _Ctx()) == []


@pytest.mark.parametrize("a", ASSUMPTIONS, ids=lambda a: f"{a.gradient_scale}-beta{a.value_independence}")
def test_softmax_backward_matches_rule(a):
    op = _op(_block(), "softmax")
    assert rules.backward(op, [Mono()], G, None, None, a) == SOFTMAX_DERIVATIVE.exponent(v=G, keys=op.attrs["keys"])


@pytest.mark.parametrize("positions", ["growing", "fixed"])
@pytest.mark.parametrize("a", ASSUMPTIONS, ids=lambda a: f"{a.gradient_scale}-beta{a.value_independence}")
def test_contract_backward_matches_rule(a, positions):
    op = _op(_block(positions=positions), "contract")
    expected = [mono_max(claim.exponent(grad=G, factor=FACTOR, count=count,
                                        mean=other + _common(count, a, a.value_independence), noise=other))
                for claim, other, count in ((CONTRACT_BACKWARD_KEYS, X_B, op.attrs["keys"]),
                                            (CONTRACT_BACKWARD_QUERIES, X_A, op.attrs["queries"]))]
    assert rules.backward(op, [X_A, X_B], G, None, FACTOR, a) == expected


@pytest.mark.parametrize("positions", ["growing", "fixed"])
@pytest.mark.parametrize("a", ASSUMPTIONS, ids=lambda a: f"{a.gradient_scale}-beta{a.value_independence}")
def test_attend_backward_matches_rule(a, positions):
    op = _op(_block(positions=positions), "attend")
    probs, v = op.inputs
    queries, summed = op.attrs["queries"], v.size - probs.size
    d_probs = ATTEND_BACKWARD_PROBS.exponent(grad=G, count=summed, mean=X_B + _common(summed, a, "independent"),
                                             noise=X_B)
    d_values = ATTEND_BACKWARD_VALUES.exponent(weight=X_A, count=queries,
                                               mean=G + _common(queries, a, a.value_independence), noise=G)
    assert rules.backward(op, [X_A, X_B], G, None, None, a) == [mono_max(d_probs), mono_max(d_values)]


def test_backward_regimes():
    """The readings reproduce the rules' two regimes: coherent (training, + count) and independent (init with
    beta = 1, + count/2)."""
    op = _op(_block(), "contract")
    keys = op.attrs["keys"]
    da_train, _ = rules.backward(op, [X_A, X_B], G, None, FACTOR, rules.Assumptions())
    da_init, _ = rules.backward(op, [X_A, X_B], G, None, FACTOR, rules.Assumptions(gradient_scale="init"))
    assert da_train == G + FACTOR + X_B + keys
    assert da_init == G + FACTOR + X_B + keys / 2


# ----- (b) the rules compute from the claims (need the routing in rules.py) -----------------------------------------

# needs rule integration
def test_contract_forward_drives_rule(monkeypatch):
    op = _op(_block(), "contract")
    size = total_size(op.attrs["over"])
    patch_claim(monkeypatch, rules, "CONTRACT_INIT_FORWARD", _with_terms(
        CONTRACT_INIT_FORWARD, ((("a", F(1)), ("b", F(1)), ("size", F(1, 3)), ("factor", F(1))),)))
    assert rules.forward(op, [X_A, X_B], None, _Ctx()) == [X_A + X_B + size / 3 + FACTOR]
    self_op = _op(_block(self_contract=True), "contract")
    patch_claim(monkeypatch, rules, "CONTRACT_SELF_DIAGONAL", _with_terms(
        CONTRACT_SELF_DIAGONAL, ((("a", F(1)), ("b", F(1)), ("size", F(2)), ("factor", F(1))),)))
    assert rules.forward(self_op, [X_A, X_A], None, _Ctx()) == [X_A * 2 + N * 2 + FACTOR]


# needs rule integration
def test_softmax_drives_rule(monkeypatch):
    op = _op(_block(), "softmax")
    keys = op.attrs["keys"]
    dx = Mono.of(width=F(-1, 2))
    patch_claim(monkeypatch, rules, "SOFTMAX_UNIFORM_INIT", _with_terms(SOFTMAX_UNIFORM_INIT, ((("keys", F(-2)),),)))
    patch_claim(monkeypatch, rules, "SOFTMAX_DERIVATIVE", _with_terms(SOFTMAX_DERIVATIVE,
                                                                      ((("v", F(1)), ("keys", F(-3))),)))
    assert rules.forward(op, [Mono()], None, _Ctx()) == [keys * -2]
    assert rules.delta(op, [Mono()], [dx], None, _Ctx()) == [dx - keys * 3]
    assert rules.backward(op, [Mono()], G, None, None, rules.Assumptions()) == [G - keys * 3]


# needs rule integration
def test_contract_backward_drives_rule(monkeypatch):
    op = _op(_block(), "contract")
    keys, queries = op.attrs["keys"], op.attrs["queries"]
    init, trained = rules.Assumptions(gradient_scale="init"), rules.Assumptions()

    def doubled(claim):          # the count coefficient of the first term 1 -> 2
        return _with_terms(claim, ((*claim.terms[0][:2], ("count", F(2)), claim.terms[0][3]), *claim.terms[1:]))
    for old, aligned, other, count, index in (
            (CONTRACT_BACKWARD_KEYS, CONTRACT_BACKWARD_KEYS_ALIGNED, X_B, keys, 0),
            (CONTRACT_BACKWARD_QUERIES, CONTRACT_BACKWARD_QUERIES_ALIGNED, X_A, queries, 1)):
        before_old = rules.backward(op, [X_A, X_B], G, None, FACTOR, init)[index]
        before_aligned = rules.backward(op, [X_A, X_B], G, None, FACTOR, trained)[index]
        _patch(monkeypatch, old, doubled(old))
        assert rules.backward(op, [X_A, X_B], G, None, FACTOR, trained)[index] == before_aligned
        read = mono_max(doubled(old).exponent(grad=G, factor=FACTOR, count=count, noise=other,
                                              mean=other + _common(count, init, init.value_independence)))
        assert rules.backward(op, [X_A, X_B], G, None, FACTOR, init)[index] == read != before_old
        _patch(monkeypatch, aligned, doubled(aligned))
        (claimed,) = doubled(aligned).exponent(grad=G, factor=FACTOR, count=count, operand=other)
        assert rules.backward(op, [X_A, X_B], G, None, FACTOR, trained)[index] == claimed != before_aligned
        assert rules.backward(op, [X_A, X_B], G, None, FACTOR, init)[index] == read


# needs rule integration
def test_attend_backward_drives_rule(monkeypatch):
    op = _op(_block(), "attend")
    probs, v = op.inputs
    queries, summed = op.attrs["queries"], v.size - probs.size
    init = rules.Assumptions(gradient_scale="init")
    patch_claim(monkeypatch, rules, "ATTEND_BACKWARD_PROBS", _with_terms(
        ATTEND_BACKWARD_PROBS, ((("grad", F(1)), ("count", F(1)), ("mean", F(1))),
                                (("grad", F(1)), ("count", F(3, 4)), ("noise", F(1))))))
    values = _with_terms(ATTEND_BACKWARD_VALUES, ((("weight", F(1)), ("count", F(2)), ("mean", F(1))),
                                                  (("weight", F(1)), ("count", F(1, 2)), ("noise", F(1)))))
    patch_claim(monkeypatch, rules, "ATTEND_BACKWARD_VALUES", values)
    patch_claim(monkeypatch, rules, "ATTEND_BACKWARD_VALUES_ALIGNED", _with_terms(
        ATTEND_BACKWARD_VALUES_ALIGNED, ((("weight", F(1)), ("count", F(3)), ("grad", F(1))),)))
    dp, dv_init = rules.backward(op, [X_A, X_B], G, None, None, init)
    assert dp == G + X_B + summed * F(3, 4)    # init: the noise term (count 3/4) now dominates the rule's 1/2
    _, dv = rules.backward(op, [X_A, X_B], G, None, None, rules.Assumptions())
    assert dv == G + X_A + queries * 3         # training: the aligned claim
    assert dv_init == mono_max(values.exponent(weight=X_A, count=queries, noise=G,
                                               mean=G + _common(queries, init, init.value_independence)))
    patch_claim(monkeypatch, rules, "ATTEND_BACKWARD_PROBS_ALIGNED", _with_terms(
        ATTEND_BACKWARD_PROBS_ALIGNED, ((("grad", F(1)), ("count", F(5)), ("values", F(1))),)))
    dp, _ = rules.backward(op, [X_A, X_B], G, None, None, rules.Assumptions())
    assert dp == G + X_B + summed * 5


def test_the_training_routing_computes_from_the_aligned_fraction_constant(monkeypatch):
    """In training the sum is read aligned because `EQUICORRELATED_SUM`'s aligned_fraction makes K_eff one: with a
    nonzero constant a growing count has K_eff > 1 and the rule reads the two-term claims."""
    from tensor_engine.claims import EQUICORRELATED_SUM
    graph = _block()
    two_term = {c.name for c in (CONTRACT_BACKWARD_KEYS, CONTRACT_BACKWARD_QUERIES, ATTEND_BACKWARD_PROBS,
                                 ATTEND_BACKWARD_VALUES)}
    aligned = {c.name for c in (CONTRACT_BACKWARD_KEYS_ALIGNED, CONTRACT_BACKWARD_QUERIES_ALIGNED,
                                ATTEND_BACKWARD_PROBS_ALIGNED, ATTEND_BACKWARD_VALUES_ALIGNED)}

    def read():
        return set().union(*(_reads(_op(graph, kind), rules.Assumptions(), [X_A, X_B])[1]
                             for kind in ("contract", "attend"))) & (two_term | aligned)
    assert read() == aligned
    _patch(monkeypatch, EQUICORRELATED_SUM, with_constants(EQUICORRELATED_SUM, aligned_fraction=F(1, 2)))
    assert read() == two_term


@pytest.mark.parametrize("a", [rules.Assumptions(), rules.Assumptions(gradient_scale="init", value_independence="0")],
                         ids=["training", "init-beta0"])
def test_backward_keeps_the_two_term_claim_for_a_count_that_shrinks_along_an_axis(a):
    """K_eff is one here, but the counts (positions over heads, the head dim over heads) shrink along one axis while
    growing along another: the noise term (count/2) beats the aligned one (count) on that ray, so the rule reads the
    two-term claims and returns what they gave."""
    graph = _block(positions="shrinking")
    contract, attend = _op(graph, "contract"), _op(graph, "attend")
    probs, v = attend.inputs
    keys, queries, summed = contract.attrs["keys"], contract.attrs["queries"], v.size - probs.size
    assert not ONE.le(keys) and not ONE.le(summed)
    expected = {
        contract: [mono_max(CONTRACT_BACKWARD_KEYS.exponent(grad=G, factor=FACTOR, count=keys, noise=X_B, mean=X_B)),
                   mono_max(CONTRACT_BACKWARD_QUERIES.exponent(grad=G, factor=FACTOR, count=queries, noise=X_A,
                                                               mean=X_A))],
        attend: [mono_max(ATTEND_BACKWARD_PROBS.exponent(grad=G, count=summed, noise=X_B,
                                                         mean=X_B + _common(summed, a, "independent"))),
                 mono_max(ATTEND_BACKWARD_VALUES.exponent(weight=X_A, count=queries, noise=G, mean=G))]}
    aligned_probs = ATTEND_BACKWARD_PROBS_ALIGNED.exponent(grad=G, count=summed, values=X_B)
    assert aligned_probs != [expected[attend][0]]
    for op, want in expected.items():
        out, read = _reads(op, a, [X_A, X_B])
        assert out == want
        assert not read & {c.name for c in (CONTRACT_BACKWARD_KEYS_ALIGNED, CONTRACT_BACKWARD_QUERIES_ALIGNED,
                                            ATTEND_BACKWARD_PROBS_ALIGNED, ATTEND_BACKWARD_VALUES_ALIGNED)}
    _, read = _reads(contract, a, [X_A, X_B])
    assert {CONTRACT_BACKWARD_KEYS.name, CONTRACT_BACKWARD_QUERIES.name} <= read


def _reads(op, a, scales):
    """The backward's values and the claims it read."""
    with claims_used() as used:
        out = rules.backward(op, scales, G, None, FACTOR, a)
    return out, {c.name for c in used}


@pytest.mark.parametrize("positions", ["growing", "fixed"])
@pytest.mark.parametrize("a", ASSUMPTIONS, ids=lambda a: f"{a.gradient_scale}-beta{a.value_independence}")
def test_backward_reads_only_the_aligned_claim_where_the_sum_is_aligned(a, positions):
    """Where a sum's common part is zero (training, a count that does not grow, beta = 0) the rule reads the `_ALIGNED`
    claim alone, else the two-term claim alone."""
    graph = _block(positions=positions)
    contract, attend = _op(graph, "contract"), _op(graph, "attend")
    probs, v = attend.inputs
    rows = ((contract, CONTRACT_BACKWARD_KEYS, CONTRACT_BACKWARD_KEYS_ALIGNED, contract.attrs["keys"],
             a.value_independence),
            (contract, CONTRACT_BACKWARD_QUERIES, CONTRACT_BACKWARD_QUERIES_ALIGNED, contract.attrs["queries"],
             a.value_independence),
            (attend, ATTEND_BACKWARD_PROBS, ATTEND_BACKWARD_PROBS_ALIGNED, v.size - probs.size, "independent"),
            (attend, ATTEND_BACKWARD_VALUES, ATTEND_BACKWARD_VALUES_ALIGNED, attend.attrs["queries"],
             a.value_independence))
    for op, old, aligned, count, how in rows:
        _, read = _reads(op, a, [X_A, X_B])
        assert read & {old.name, aligned.name} == (
            {aligned.name} if _common(count, a, how) == ONE else {old.name}), (old.name, count)


@pytest.mark.parametrize("positions", ["growing", "fixed"])
@pytest.mark.parametrize("a", ASSUMPTIONS, ids=lambda a: f"{a.gradient_scale}-beta{a.value_independence}")
def test_backward_states_each_regime_where_its_count_grows_whichever_claim_is_read(a, positions):
    """The gradient-independence regimes are stated by the count each backward sums, not by the reading (the `_ALIGNED`
    claims are read under the same regimes as the two-term ones)."""
    graph = _block(positions=positions)
    contract, attend = _op(graph, "contract"), _op(graph, "attend")
    probs, v = attend.inputs
    rows = ((contract, 0, CONTRACT_GRADIENT_INDEPENDENCE, contract.attrs["keys"]),
            (contract, 1, CONTRACT_GRADIENT_INDEPENDENCE, contract.attrs["queries"]),
            (attend, 0, COEFFICIENT_GRADIENT_INDEPENDENCE, v.size - probs.size),
            (attend, 1, VALUES_GRADIENT_INDEPENDENCE, attend.attrs["queries"]))
    for op in (contract, attend):
        with regimes_read(2) as log:
            rules.backward(op, [X_A, X_B], G, None, FACTOR, a)
        assert set(log) == {(index, regime) for o, index, regime, count in rows if o is op and growing(count)}


def test_attention_score_scale_drives_attend(monkeypatch):
    """attend's overlap read computes from claims.ATTENTION_SCORE_SCALE_MOMENT: doubling its overlap coefficient moves
    the derived read exactly as doubling the overlap derived from structure (`provenance.across_overlaps`) does (a
    vocabulary growing like width squared: the mean collision floor does not hide this mutation)."""
    from tensor_engine import Assumptions, derive
    from tensor_engine.model_zoo.models import attention_block
    from tensor_engine.provenance import across_overlaps

    def read(d):
        return d.forward["attn"] - d.forward["W_v"]

    vocab = Mono.of(width=2)
    base = Assumptions(value_independence="1")
    before = derive(attention_block(vocab=vocab), base)
    (overlap,) = [m for name, m in across_overlaps(attention_block(vocab=vocab)) if name == "attn"]
    doubled = derive(attention_block(vocab=vocab),
                     Assumptions(value_independence="1", across_overlaps=(("attn", overlap * 2),)))
    patch_claim(monkeypatch, rules, "ATTENTION_SCORE_SCALE_MOMENT", _with_terms(
        ATTENTION_SCORE_SCALE_MOMENT, (ATTENTION_SCORE_SCALE_MOMENT.terms[0], (("logits", F(1)), ("overlap", F(2))))))
    patched = derive(attention_block(vocab=vocab), base)
    assert patched.assumptions.across_overlaps == before.assumptions.across_overlaps == (("attn", overlap),)
    assert read(patched) == read(doubled) != read(before)


def test_mean_plus_noise_claims_need_only_uncorrelated_terms():
    """The mean-plus-noise identities (attend forward, contract / attend backward) assume pairwise uncorrelated terms,
    not independent ones: on values xi_1 = Z, xi_2 = S Z, xi_3 = T Z (Z uniform on {-2, -1, 1, 2}, S, T independent
    signs; uncorrelated but dependent) the attend identity E[(sum_k p_k (mu_k + xi_k))^2] = (sum p mu)^2 +
    (sum p^2) s^2 holds exactly, through the executed attend."""
    import itertools
    import torch
    outcomes = [(z, s, t) for z in (-2, -1, 1, 2) for s in (-1, 1) for t in (-1, 1)]
    p = torch.tensor([[0.5, 0.3, 0.2]], dtype=torch.float64)
    mu = torch.tensor([0.7, -1.1, 0.4], dtype=torch.float64)
    s2 = sum(z * z for z, _, _ in outcomes) / len(outcomes)
    second = 0.0
    for z, s, t in outcomes:
        v = (mu + torch.tensor([z, s * z, t * z], dtype=torch.float64))[None, :, None]   # (batch, keys, dims)
        second += attend(p[None], v).item() ** 2 / len(outcomes)
    xis = [[z, s * z, t * z] for z, s, t in outcomes]
    for i, j in itertools.combinations(range(3), 2):
        assert sum(x[i] * x[j] for x in xis) == 0
    assert second == pytest.approx((p[0] @ mu).item() ** 2 + (p[0] ** 2).sum().item() * s2, rel=1e-12)


def test_softmax_spread_bounds_on_executed_softmax():
    """softmax_uniform_init (spread attention) and softmax_derivative (two-sided bounds), on the executed
    causal_softmax and torch autograd of it: scores of range <= 2M on each row's unmasked keys give
    every unmasked weight in [e^{-2M}/K, e^{2M}/K], and sum_k dS_k^2 between e^{-4M} sum (v - mean v)^2 / K^2 and
    e^{4M} sum v^2 / K^2 (K = q + 1). Also the pmax / pmin forms with the row's own largest / smallest weight."""
    import math
    import torch
    T = 40
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    for seed, spread in enumerate([0.0, 0.3, 1.0, 2.5]):
        g = torch.Generator().manual_seed(seed)
        s = (torch.rand(T, T, generator=g, dtype=torch.float64) * 2 - 1) * spread + 5.0   # offset: shift invariance
        v = torch.randn(T, T, generator=g, dtype=torch.float64)
        sr = s.clone().view(1, T, T).requires_grad_(True)
        p = causal_softmax(sr)
        (ds,) = torch.autograd.grad(p, sr, v.view(1, T, T))
        p, ds = p[0].detach(), ds[0]
        for q in range(T):
            K = q + 1
            row, vq = s[q, :K], v[q, :K]
            M = (row.max() - row.min()).item() / 2            # the smallest M with s_j - s_k <= 2M
            w = p[q, :K]
            assert torch.all(p[q, K:] == 0)
            assert torch.all(w >= math.exp(-2 * M) / K * (1 - 1e-12))
            assert torch.all(w <= math.exp(2 * M) / K * (1 + 1e-12))
            total = ds[q].pow(2).sum().item()
            assert torch.all(ds[q, K:] == 0)                    # masked keys get no gradient
            centred = (vq - vq.mean()).pow(2).sum().item()
            assert total <= w.max().item() ** 2 * vq.pow(2).sum().item() * (1 + 1e-12)
            assert total >= w.min().item() ** 2 * centred * (1 - 1e-12)
            assert total <= math.exp(4 * M) / K ** 2 * vq.pow(2).sum().item() * (1 + 1e-12)
            assert total >= math.exp(-4 * M) / K ** 2 * centred * (1 - 1e-12)
        if spread == 0.0:                                     # constant scores: uniform weights, equality in (2)
            assert torch.allclose(p[mask], (1.0 / mask.sum(1, keepdim=True).double()).expand(T, T)[mask])



# ----- init coherence under weight reuse: shared query / key projections (`contract_self_diagonal`, second part) ------

def test_coherent_contract_identity_on_the_executed_contract():
    """Second part of `contract_self_diagonal` on torch_ops.contract, Monte Carlo: shared projection q = W x, k = W x'
    with x' = x (the same position: the diagonal) and separate deterministic gains: E[a_c b_c] = rho for every c
    gives E[S] = factor d rho, and E[S^2] >= (factor d rho)^2."""
    import torch
    from tensor_engine.torch_ops import contract
    gen = torch.Generator().manual_seed(3)
    S, d, din, factor, s = 200_000, 5, 4, 0.6, 0.9
    W = s * torch.randn(S, d, din, generator=gen, dtype=torch.float64)
    x = torch.randn(S, din, generator=gen, dtype=torch.float64)
    q = torch.einsum("scj,sj->sc", W, x)
    gq, gk = 1.5, 0.7                                       # deterministic gains (e.g. separate qk-norm gains)
    a, b = gq * q, gk * q
    scores = contract(a[:, None, :], b[:, None, :], 1, factor)[:, 0, 0]
    assert torch.allclose(scores, factor * (a * b).sum(-1), rtol=1e-12)
    rho = gq * gk * s ** 2 * din                            # E[a_c b_c] = gq gk s^2 E||x||^2
    mean = factor * d * rho
    assert abs(scores.mean().item() / mean - 1) < bands.mean_rel(scores.numpy(), mean)
    assert (scores ** 2).mean().item() >= mean ** 2


def _shared_block() -> Graph:
    """`_block` with keys from the query projection (shared W_q = W_k): q and k are different tensors, same values."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q = g.linear(a, (heads, head_dim), "W_q")
    k = g.linear(a, (heads, head_dim), "W_k", shared="W_q")
    v = g.linear(a, (heads, head_dim), "W_v")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None)
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    h = g.add(h, g.linear(o, d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def test_shared_projection_scores_are_derived_coherent():
    from tensor_engine.provenance import init_coherence
    assert {c.op for c in init_coherence(_shared_block()) if c.coherent == c.over} == {"scores"}
    assert not any(c.coherent for c in init_coherence(_block()))


# needs rule integration
def test_coherent_contract_uses_the_diagonal_claim(monkeypatch):
    op = _op(_shared_block(), "contract")
    a, b = op.inputs
    assert a is not b
    size = total_size(op.attrs["over"])
    ctx = _Ctx(rules.Assumptions(init_coherent=((op.output, tuple(d.name for d in op.attrs["over"])),)))
    (claimed,) = CONTRACT_SELF_DIAGONAL.exponent(a=X_A, b=X_B, size=size, factor=FACTOR)
    assert rules.forward(op, [X_A, X_B], None, ctx) == [claimed] == [X_A + X_B + N + FACTOR]
    assert rules.forward(op, [X_A, X_B], None, _Ctx(rules.Assumptions(init_coherent=()))) ==         CONTRACT_INIT_FORWARD.exponent(a=X_A, b=X_B, size=size, factor=FACTOR)
    patch_claim(monkeypatch, rules, "CONTRACT_SELF_DIAGONAL", _with_terms(
        CONTRACT_SELF_DIAGONAL, ((("a", F(1)), ("b", F(1)), ("size", F(2)), ("factor", F(1))),)))
    assert rules.forward(op, [X_A, X_B], None, ctx) == [X_A + X_B + N * 2 + FACTOR]


# needs rule integration
def test_shared_projection_derivation():
    """Derived end to end: shared-projection scores are a coherent sum at init, so unit scores need a 1/n multiplier
    (the CLT reading gave n^-1/2, and the scores then grew like n^1/2; Tensor Programs limit: agrees with 1/n)."""
    from tensor_engine import SGD, derive_for
    from tests.tp_models import attention_graph, unit
    d = derive_for(unit(lambda: attention_graph(shared_qk=True, scale_heads=False), "scores")(), SGD)
    assert d.assumptions.init_coherent == coherent(d.graph, "scores")
    assert d.factors["scores"] == Mono.of(width=-1)
    assert d.forward["scores"] == Mono()


def test_softmax_derivative_any_scores_on_executed_softmax():
    """softmax_derivative, any scores (round 3), on torch autograd of the executed causal_softmax, from spread
    to sharp rows: exact sum dS^2 = sum P^2 (v - <P, v>)^2; <= 1/4 sum v^2; <= 8 (1 - P_k0)^2 sum v^2 for every key;
    <= 32 (P_top (1 - P_top))^2 sum v^2 for the top key; a unit gradient on a key k0 gives >= (P_k0 (1 - P_k0))^2;
    two tied top keys with v = (1, -1) on them attain P_top^2 sum v^2. Sharp rows break the rule's reading
    sum dS^2 <~ sum v^2 / K^2 (the lower bound exceeds it by (K P (1 - P))^2)."""
    import torch

    def backward(s, v):
        sr = s.clone().view(1, *s.shape).requires_grad_(True)
        p = causal_softmax(sr)
        (ds,) = torch.autograd.grad(p, sr, v.view(1, *v.shape))
        return p[0].detach(), ds[0]

    T = 48
    worst = 0.0
    for seed, sigma in enumerate([0.0, 0.5, 3.0, 10.0, 40.0]):
        g = torch.Generator().manual_seed(100 + seed)
        s = torch.randn(T, T, generator=g, dtype=torch.float64) * sigma
        v = torch.randn(T, T, generator=g, dtype=torch.float64)
        p, ds = backward(s, v)
        for q in range(T):
            K = q + 1
            w, vq = p[q, :K], v[q, :K]
            total = ds[q].pow(2).sum().item()
            exact = (w.pow(2) * (vq - (w * vq).sum()).pow(2)).sum().item()
            assert abs(total - exact) <= 1e-12 * max(1.0, exact)
            sv = vq.pow(2).sum().item()
            assert total <= sv / 4 * (1 + 1e-12)
            for k0 in range(K):
                assert total <= 8 * (1 - w[k0].item()) ** 2 * sv * (1 + 1e-12) + 1e-24 * sv
            top = w.max().item()
            assert total <= 32 * (top * (1 - top)) ** 2 * sv * (1 + 1e-12) + 1e-24 * sv
        # unit gradient on each row's top key
        e = torch.zeros(T, T, dtype=torch.float64)
        e[torch.arange(T), p.argmax(1)] = 1.0
        _, ds_e = backward(s, e)
        for q in range(1, T):
            K = q + 1
            top = p[q, :K].max().item()
            lower = (top * (1 - top)) ** 2
            got = ds_e[q].pow(2).sum().item()
            assert got >= lower * (1 - 1e-12)
            worst = max(worst, got * K ** 2)                 # vs the reading's sum v^2 / K^2 = 1 / K^2
    assert worst > 50.0                                       # sharp rows: far above the v - keys reading
    # attainment: two tied top keys (weight c each), v = (1, -1) on them, 0 elsewhere
    K = 9
    s = torch.zeros(K, K, dtype=torch.float64)
    s[K - 1, :] = torch.tensor([3.0, 3.0] + [0.0] * (K - 2), dtype=torch.float64)
    v = torch.zeros(K, K, dtype=torch.float64)
    v[K - 1, 0], v[K - 1, 1] = 1.0, -1.0
    p, ds = backward(s, v)
    c = p[K - 1, 0].item()
    assert abs(ds[K - 1].pow(2).sum().item() - c ** 2 * 2.0) <= 1e-14
    # best constant 1/4: K = 2, constant scores, v = (1, -1)
    zeros = torch.zeros(2, 2, dtype=torch.float64)
    p, ds = backward(zeros, torch.tensor([[0.0, 0.0], [1.0, -1.0]], dtype=torch.float64))
    assert abs(ds[1].pow(2).sum().item() - 0.25 * 2.0) <= 1e-15


def test_self_contraction_second_moment_and_cauchy_schwarz():
    """contract_self_diagonal (round 3) on the executed torch_ops.contract: |S_qk| <= sqrt(S_qq S_kk) for any rows
    (factor >= 0); for i.i.d. coordinates with kurtosis kappa, E[S_qq^2] = factor^2 (d^2 s^4 + d (kappa - 1) s^4)
    (Monte Carlo, Gaussian kappa = 3 and Rademacher kappa = 1)."""
    import math
    import torch
    from tensor_engine.torch_ops import contract
    gen = torch.Generator().manual_seed(34)
    B, T, d, factor = 3, 9, 6, 0.4
    x = torch.randn(B, T, d, generator=gen, dtype=torch.float64) * torch.rand(B, T, 1, generator=gen, dtype=torch.float64)
    S = contract(x, x, 1, factor)
    diag = torch.diagonal(S, dim1=1, dim2=2)
    assert torch.all(diag >= 0)
    assert torch.all(S.abs() <= (diag[:, :, None] * diag[:, None, :]).sqrt() * (1 + 1e-12) + 1e-15)
    N, d, s = 400000, 8, 1.3
    for kind, kappa in (("gauss", 3.0), ("rademacher", 1.0)):
        if kind == "gauss":
            z = torch.randn(N, 1, d, generator=gen, dtype=torch.float64) * s
        else:
            z = (torch.randint(0, 2, (N, 1, d), generator=gen).double() * 2 - 1) * s
        Sqq = contract(z, z, 1, factor)[:, 0, 0]
        exact = factor ** 2 * (d ** 2 * s ** 4 + d * (kappa - 1) * s ** 4)
        sq = Sqq.pow(2)
        rounding = N * torch.finfo(sq.dtype).eps        # the constant Rademacher square has no sampling spread
        assert math.isclose(sq.mean().item(), exact, rel_tol=bands.mean_rel(sq.numpy(), exact, tests=2) + rounding), kind


# ----- `contract_init_forward`, conditional on the block's input (T14 part C) --------------------------------------
# The claim holds for independent W_q, W_k GIVEN the input, so it covers the self score (q = W_q x, k = W_k x of the
# same token). The round-1 hypothesis (the query row independent of the key row) fails there.

BATCHES = 20


def _mean_and_se(values):
    """Mean of i.i.d. draws and its standard error (from batch means)."""
    chunks = values.reshape(BATCHES, -1).mean(1)
    return chunks.mean().item(), (chunks.std() / BATCHES ** 0.5).item()


def _band(se):
    """Half-width of one mean from its batch-means standard error, estimated on BATCHES - 1 degrees of freedom."""
    return bands.t(BATCHES - 1) * se


def _correlation(u, v):
    return (((u - u.mean()) * (v - v.mean())).mean() / (u.std(unbiased=False) * v.std(unbiased=False))).item()


def _correlation_band(u, v, tests):
    """Half-width of the sample correlation from its influence function on the iid pairs (no Gaussian assumption)."""
    u, v = (u - u.mean()) / u.std(unbiased=False), (v - v.mean()) / v.std(unbiased=False)
    r = (u * v).mean()
    return bands.mean((u * v - r * (u * u + v * v) / 2).tolist(), tests)


def _gaussian_scores(n, d, seed, draws=160_000, chunk=20_000, f=0.7, same_input=True):
    """Executed `torch_ops.contract` on q = W_q x, k = W_k x' (Gaussian W_q, W_k, one fresh pair of matrices per draw,
    x ~ N(0, I_n); x' = x for the self score, else an independent input). Returns the scores and the squared norms of
    the two rows."""
    import torch
    from tensor_engine.torch_ops import contract
    gen = torch.Generator().manual_seed(seed)
    scores, nq, nk = [], [], []
    for _ in range(draws // chunk):
        x = torch.randn(chunk, n, generator=gen, dtype=torch.float64)
        x2 = x if same_input else torch.randn(chunk, n, generator=gen, dtype=torch.float64)
        wq = torch.randn(chunk, d, n, generator=gen, dtype=torch.float64)
        wk = torch.randn(chunk, d, n, generator=gen, dtype=torch.float64)
        q, k = torch.einsum("scj,sj->sc", wq, x), torch.einsum("scj,sj->sc", wk, x2)
        scores.append(contract(q[:, None, :], k[:, None, :], 1, f)[:, 0, 0])
        nq.append(q.pow(2).sum(-1))
        nk.append(k.pow(2).sum(-1))
    return torch.cat(scores), torch.cat(nq), torch.cat(nk)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("n,d", [(8, 4), (16, 8), (32, 16)])
def test_conditional_contract_identity_self_score_of_gaussian_projections(n, d, seed):
    """The self score of Gaussian q = W_q x, k = W_k x: E[S^2] = f^2 d E|x|^4 = f^2 d (n^2 + 2 n) (conditional claim,
    sa^2 = sb^2 = |x|^2), NOT f^2 d n^2 = f^2 d E|x|^2 E|x|^2 (what the independent-rows formula would give): measured
    on the executed contract, three seeds, within the band of the first and far from the second. The old
    hypothesis fails: q and k of the same token are dependent (their squared norms are correlated across draws of x,
    exactly 2 n d^2 / ((n^2 + 2 n)(d^2 + 2 d) - n^2 d^2) for Gaussian x)."""
    f = 0.7
    S, nq, nk = _gaussian_scores(n, d, seed, f=f)
    mean, se = _mean_and_se(S ** 2)
    conditional, unconditional = f ** 2 * d * (n ** 2 + 2 * n), f ** 2 * d * n ** 2
    assert abs(mean - conditional) < _band(se), (mean, conditional, se)
    assert abs(mean - unconditional) > 8 * se, (mean, unconditional, se)       # the restatement is not cosmetic
    exact = 2 * n * d ** 2 / ((n ** 2 + 2 * n) * (d ** 2 + 2 * d) - n ** 2 * d ** 2)
    corr, band = _correlation(nq, nk), _correlation_band(nq, nk, tests=3)
    assert abs(corr - exact) < band, (corr, exact, band)
    assert corr > band, (corr, band)                                          # the dependence is resolved


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_conditional_contract_identity_reduces_to_independent_rows(seed):
    """Control: for rows reading INDEPENDENT inputs the conditional claim gives the round-1 value f^2 d E|x|^2 E|x'|^2
    (the unconditional corollary): measured, and the rows' squared norms are uncorrelated."""
    n, d, f = 16, 8, 0.7
    S, nq, nk = _gaussian_scores(n, d, seed, f=f, same_input=False)
    mean, se = _mean_and_se(S ** 2)
    assert abs(mean - f ** 2 * d * n ** 2) < _band(se)
    assert abs(_correlation(nq, nk)) < bands.correlation(nq.numel(), 0.0)[1]


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("n,d", [(8, 4), (16, 8)])
def test_conditional_contract_identity_after_qk_norm_and_rope(n, d, seed):
    """With an RMS norm (uniform gain, as the claim's rule uses) on both rows and then RoPE at two different
    positions, the self score keeps both conditional hypotheses: every row has |q'|^2 = d whatever the input's scale,
    the second-moment matrix given x is the identity (rotation invariance of the Gaussian row, preserved by the
    equivariant norm and by the orthogonal RoPE), so E[S^2] = f^2 d (sa = sb = 1). Executed `torch_ops.norm`,
    `torch_ops.rope`, `torch_ops.contract`."""
    import torch
    from tensor_engine.torch_ops import contract, norm, rope
    f, T, tq, tk = 0.7, 8, 5, 2
    gen = torch.Generator().manual_seed(seed)
    draws, chunk = 160_000, 20_000
    scores = []
    for _ in range(draws // chunk):
        scale = torch.rand(chunk, 1, generator=gen, dtype=torch.float64) * 3                 # a random input scale
        x = torch.randn(chunk, n, generator=gen, dtype=torch.float64) * scale
        wq = torch.randn(chunk, d, n, generator=gen, dtype=torch.float64)
        wk = torch.randn(chunk, d, n, generator=gen, dtype=torch.float64)
        q, k = (norm(torch.einsum("scj,sj->sc", w, x), (-1,)) for w in (wq, wk))
        # the same token at every position, then RoPE (angle = position x frequency)
        qs, ks = (rope(v[:, None, :].expand(chunk, T, d).contiguous(), 0) for v in (q, k))
        scores.append(contract(qs[:, tq:tq + 1], ks[:, tk:tk + 1], 1, f)[:, 0, 0])
    mean, se = _mean_and_se(torch.cat(scores) ** 2)
    assert abs(mean - f ** 2 * d) < _band(se), (mean, f ** 2 * d, se)
    # the second-moment matrix of one row given one input is the identity (sample covariance over 200k weight draws)
    x0 = torch.randn(n, generator=gen, dtype=torch.float64) * 2.5
    z = norm(torch.einsum("scj,j->sc", torch.randn(200_000, d, n, generator=gen, dtype=torch.float64), x0), (-1,))
    z = rope(z[:, None, :], 0)[:, 0]
    cov = z.T @ z / z.shape[0]
    assert (cov - torch.eye(d, dtype=torch.float64)).abs().max().item() < 0.03


def test_conditional_contract_identity_exact_on_a_finite_product_space():
    """The first part of the claim on the executed `torch_ops.contract`, EXACTLY (full enumeration, no sampling): the
    input x takes 4 values, the query randomness p and the key randomness w range over {-1, 1}^d (d = 3). The query
    row is A(x, p) = sa(x) p (second-moment matrix sa(x)^2 I), the key row a non-centred row with a non-uniform
    profile B(x, w) = m(x) + sigma(x) * w, sum_c E_w B_c^2 = d sb(x)^2. Then E[S^2] = f^2 d E_x[sa^2 sb^2]."""
    import itertools
    import torch
    from tensor_engine.torch_ops import contract
    d, f = 3, 0.8
    signs = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=d)), dtype=torch.float64)       # (8, d)
    sa = torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=torch.float64)
    m = torch.tensor([[0.3, -1.0, 0.2], [1.0, 0.0, 0.5], [-0.4, 0.4, 0.4], [0.0, 0.0, 2.0]], dtype=torch.float64)
    sig = torch.tensor([[1.0, 0.5, 2.0], [0.3, 0.3, 0.3], [1.0, 1.0, 0.0], [0.5, 0.0, 0.1]], dtype=torch.float64)
    total, expected = 0.0, 0.0
    for x in range(4):
        a = (sa[x] * signs)[:, None, :].expand(8, 8, d).reshape(64, 1, d)                  # every (p, w) pair
        b = (m[x] + sig[x] * signs)[None, :, :].expand(8, 8, d).reshape(64, 1, d)
        S = contract(a, b, 1, f)[:, 0, 0]
        total += (S ** 2).mean().item() / 4                                                # uniform over (p, w), then x
        sb2 = ((m[x] ** 2 + sig[x] ** 2).sum() / d).item()
        expected += f ** 2 * d * sa[x].item() ** 2 * sb2 / 4
    assert abs(total - expected) < 1e-12 * max(1.0, expected)


def test_contract_init_forward_statement_is_conditional():
    """The generated Lean statement is the conditional one (a product space with the input as a factor); its
    unconditional special case and the Gaussian / RoPE instantiations are theorems whose axioms are checked."""
    from tensor_engine.claims import attention
    assert "IndepFun" not in CONTRACT_INIT_FORWARD.lean_identity
    assert "μX.prod (μP.prod μQ)" in CONTRACT_INIT_FORWARD.lean_identity
    for name in ("contract_init_forward_unconditional", "rope_isotropy", "rope_trace", "contract_init_forward_gaussian",
                 "contract_init_forward_gaussian_scale", "contract_gaussian_rows_not_independent",
                 "gaussian_equivariant_isotropy", "rmsnormGain_equivariant", "rms_gaussian_row_isotropy",
                 "qknorm_row_isotropy"):
        assert name in attention.EXTRA_THEOREMS
    # the exponent reading is unchanged by the restatement
    assert CONTRACT_INIT_FORWARD.terms == ((("a", F(1)), ("b", F(1)), ("size", F(1, 2)), ("factor", F(1))),)


@pytest.mark.parametrize("tied", [False, True])
def test_a_weight_reaching_the_other_operand_through_the_stream_keeps_the_product_law_stated(tied):
    """k = Wk x is one operand's own; the layer writes Wwrite k into the stream the query reads. Depth-tied, the query
    depends on Wk itself (an E[s^2] twice the product law's at width 1), so the law stays stated; untied, it reads the
    other layers' copies (separate draws) and the law is derived."""
    from tensor_engine import measurable
    from tensor_engine.assumptions import CONTRACT_FORWARD_PRODUCT_LAW
    graph = Graph()
    d, k = graph.dim("d", base_size=2, width=1), graph.dim("k", base_size=2, width=1)
    x = graph.input("x", d, encoding="dense")
    h = graph.stream(graph.linear(x, d, "embed"), "stream", depth=Mono.of(depth=1))
    keys = graph.linear(x, k, "Wk")
    score = graph.contract(graph.linear(graph.norm(h, "ln"), k, "Wq"), keys, k, "score", scale=None)
    out = graph.residual(h, graph.linear(keys, d, "Wwrite"), "res", scale=None)
    graph.loss(graph.linear(graph.norm(out, "lnf"), d, "head"), CROSS_ENTROPY)
    graph.loss(score)
    if tied:
        graph.tie_depth("Wk", "Wq", "Wwrite", "ln")
    facts = measurable.analyse(graph)
    assert ("Wk" in facts.atoms["Wq"]) == tied
    assert (CONTRACT_FORWARD_PRODUCT_LAW in measurable.stated(score.producer, facts)) == tied
