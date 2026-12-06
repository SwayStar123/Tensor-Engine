"""Area Attention: the rules for contract / softmax / attend compute what their claims (tensor_engine/claims/attention.py)
say.

(a) ``test_*_matches_rule``: the claim's exponent reading reproduces what the current rule computes (passes with or
    without the routing change).
(b) ``test_*_drives_rule``: changing the claim's coefficient changes the rule's output, i.e. the rule computes from
    the claim (no literal of its own). These need the rule routing reported with the claims (rules.py importing and
    using the claims) and fail until it is integrated.
"""
from tensor_engine.primitives import of
from tensor_engine.primitives.softmax import ROW_LAW, causal_softmax
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.attend import attend

from fractions import Fraction as F

import pytest

from tensor_engine import Mono, claims, rules
from tensor_engine.assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, CONTRACT_GRADIENT_INDEPENDENCE,
                                       NO_LOCAL_CONCENTRATION, VALUES_GRADIENT_INDEPENDENCE)
from tensor_engine.claims import (ATTEND_BACKWARD_PROBS, ATTEND_BACKWARD_PROBS_ALIGNED, ATTEND_BACKWARD_VALUES,
                                  ATTEND_BACKWARD_VALUES_ALIGNED, ATTENTION_SCORE_SCALE_MOMENT, CONTRACT_BACKWARD_KEYS,
                                  CONTRACT_BACKWARD_KEYS_ALIGNED, CONTRACT_BACKWARD_QUERIES,
                                  CONTRACT_BACKWARD_QUERIES_ALIGNED, CONTRACT_INIT_FORWARD, CONTRACT_SELF_DIAGONAL,
                                  SOFTMAX_DERIVATIVE, SOFTMAX_UNIFORM_INIT)
from tensor_engine.claims.core import claims_used, growing, regimes_read
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE, mono_max
from tensor_engine.graph import Graph, Tensor, total_size
from tensor_engine.primitives.base import whole_pairs
from tensor_engine.primitives.reshape import Reshape
from tensor_engine.solve import unstepped_graph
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


def _block(self_contract: bool = False, positions: str = "growing", grow_heads: bool = False,
           window: int | None = None, split_heads: bool = False, mask: str = "causal") -> Graph:
    """One attention block over a growing number of positions (seq axis) with a width-scaled head_dim, so every
    count the rules use is nontrivial (``positions``: how their number grows, `POSITIONS`; "shrinking" also shrinks
    along an axis the head dim and model dim shrink along); ``self_contract``: scores = q . q (a self-contraction);
    ``grow_heads``: the number of heads grows at a fixed head dim (the slices the operands share grow); ``window``: a
    causal window of that many keys over the scores (a mask narrower than the positions); ``split_heads``: the model
    dim split over a growing number of heads, so the head dim shrinks along heads; ``mask``: the softmax's own."""
    g = Graph(seq=POSITIONS[positions])
    shrink = {"nheads": -1} if positions == "shrinking" else {}
    vocab = g.dim("vocab")
    d = g.dim("d_model", nheads=1) if grow_heads else g.dim("d_model", width=1, **shrink)
    heads = g.dim("heads", nheads=1) if grow_heads or split_heads else g.dim("heads")
    head_dim = g.dim("head_dim") if grow_heads else g.dim("head_dim", width=1, **(
        {"nheads": -1} if split_heads else shrink))
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, q if self_contract else k, over=head_dim, name="scores", scale=None)
    if window is not None:
        scores = g.keymask(scores, "window", "window", count=window)
    probs = g.softmax(scores, "probs", mask=mask if window is None else "none")
    o = g.reshape(g.attend(probs, v, "attn"), (d,), "merge")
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
    op = _op(_block(mask="none"), "contract")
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
    op = _op(_block(mask="none"), "attend")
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
    graph = _block(mask="none")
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
    expected = _no_concentration(_rows(graph, a), a)         # K_eff one on some rows: their aligned term wins on a ray
    for op in (contract, attend):
        assert {(i, r) for i, r in _stated(op, a) if r is NO_LOCAL_CONCENTRATION} == {
            (index, NO_LOCAL_CONCENTRATION) for o, index in expected if o is op}


ALIGNED_CLAIMS = {c.name for c in (CONTRACT_BACKWARD_KEYS_ALIGNED, CONTRACT_BACKWARD_QUERIES_ALIGNED,
                                   ATTEND_BACKWARD_PROBS_ALIGNED, ATTEND_BACKWARD_VALUES_ALIGNED)}


@pytest.mark.parametrize("a", ASSUMPTIONS, ids=lambda a: f"{a.gradient_scale}-beta{a.value_independence}")
@pytest.mark.parametrize("case", ["growing heads", "window"])
def test_backward_reads_the_two_term_claim_where_the_whole_tensor_bound_is_not_law_free(a, case):
    """Counts that stay O(1), but the heads the operands share grow, or a key window narrower than the positions
    hides pairs of the whole tensor: the whole-tensor Cauchy-Schwarz bound then needs the operand's energy spread over
    heads / windows, which nothing states, so the rule reads the two-term claims (what they give) and no `_ALIGNED`
    one; where the rule's sum is not over positions (the weights' gradient) a window does not matter."""
    window = case == "window"
    graph = _block(positions="growing" if window else "fixed", grow_heads=not window, window=2 if window else None)
    contract, attend = _op(graph, "contract"), _op(graph, "attend")
    probs, v = attend.inputs
    keys, queries, summed = contract.attrs["keys"], contract.attrs["queries"], v.size - probs.size
    assert (keys, queries) == (ONE, ONE) and whole_pairs(contract) != window
    d_keys = CONTRACT_BACKWARD_KEYS.exponent(grad=G, factor=FACTOR, count=keys, noise=X_B,
                                             mean=X_B + _common(keys, a, a.value_independence))
    d_queries = CONTRACT_BACKWARD_QUERIES.exponent(grad=G, factor=FACTOR, count=queries, noise=X_A,
                                                   mean=X_A + _common(queries, a, a.value_independence))
    d_probs = ATTEND_BACKWARD_PROBS.exponent(grad=G, count=summed, noise=X_B,
                                             mean=X_B + _common(summed, a, "independent"))
    d_values = ATTEND_BACKWARD_VALUES.exponent(weight=X_A, count=queries, noise=G,
                                               mean=G + _common(queries, a, a.value_independence))
    out, read = _reads(contract, a, [X_A, X_B])
    assert out == [mono_max(d_keys), mono_max(d_queries)]
    assert {CONTRACT_BACKWARD_KEYS.name, CONTRACT_BACKWARD_QUERIES.name} <= read
    out, read = _reads(attend, a, [X_A, X_B])
    assert out[1] == mono_max(d_values)
    assert ATTEND_BACKWARD_VALUES.name in read
    assert not read & ALIGNED_CLAIMS - ({ATTEND_BACKWARD_PROBS_ALIGNED.name} if window else set())
    if window:
        plain = _op(_block(positions="growing"), "attend")
        assert out[0] == _reads(plain, a, [X_A, X_B])[0][0]       # the position-free sum ignores the mask
    else:
        assert out[0] == mono_max(d_probs) and ATTEND_BACKWARD_PROBS.name in read
    assert not _reads(contract, a, [X_A, X_B])[1] & ALIGNED_CLAIMS
    rows = _rows(graph, a)
    expected = _no_concentration(rows, a)
    for op in (contract, attend):
        assert {(i, r) for i, r in _stated(op, a) if r is NO_LOCAL_CONCENTRATION} == {
            (index, NO_LOCAL_CONCENTRATION) for o, index in expected if o is op}


def _assert_whole(graph, whole: bool) -> None:
    """Whether the block's contraction and its attend are whole."""
    assert (whole_pairs(_op(graph, "contract")), whole_pairs(_op(graph, "attend"))) == (whole, whole)


def _two_reads(second: str) -> Graph:
    """One contraction read through a window mask of 2 keys and by ``second`` ("mask": a window of 4; "plain": causal
    softmax directly), each into an attend."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None)
    narrow = g.softmax(g.keymask(scores, "w2", "window", count=2), "probs_narrow", mask="none")
    other = g.keymask(scores, "w4", "window", count=4) if second == "mask" else scores
    wide = g.softmax(other, "probs_other", mask="none" if second == "mask" else "causal")
    o = g.add(g.attend(narrow, v, "attn_narrow"), g.attend(wide, v, "attn_other"), "sum")
    h = g.add(h, g.linear(g.reshape(o, (d,), "merge"), d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def test_whole_pairs_holds_where_no_mask_or_read_narrowed_the_pairs():
    """An unmasked attention, a causal one (its rows' aggregate, `softmax.ROW_LAW`) and a fixed-source cross attention
    show every pair; a key window, a contraction read through masks, or one a masked reader narrowed and another reads
    in full (the record is sticky), leaves neither."""
    from tensor_engine.model_zoo.models import attention_block
    _assert_whole(_block(mask="none"), True)
    _assert_whole(_block(positions="fixed"), True)
    for causal in (attention_block(), _block()):
        _assert_whole(causal, True)
    _assert_whole(_block(window=2), False)
    for second in ("mask", "plain"):
        ops = [op for op in _two_reads(second).ops if op.kind in ("contract", "attend")]
        assert not any(whole_pairs(op) for op in ops), second
    assert not whole_pairs(next(op for op in _block().ops if op.kind == "linear"))


def _cross_attention(source: bool, counted: bool = False) -> Graph:
    """Attention of the sequence's queries over keys ``keys=ONE`` declared: ``source``: of a separate memory input of a
    fixed 6 positions, recorded in its layout (its finite count given too, as `tests/step_constants_cases.py` does);
    else of keys computed from the sequence itself, whose declared count is then not the derived one (``counted``: the
    memory's count declared for them all the same)."""
    g = Graph(seq=Mono.of(seq=1))
    width, head, classes = g.dim("width"), g.dim("head"), g.dim("classes")
    x = g.input("query", width, encoding="dense")
    memory, given = x, dict(keys=ONE)
    if source or counted:
        memory = g.input("memory", width, encoding="dense")
        g.position_extents[("memory", 1)] = (6, Mono())
        memory.layout = ("batch", ("input", "memory", 1), *memory.dims)     # its fixed position axis, as traced
        given = dict(keys=ONE, key_count=("input", "memory", 1))
        memory = memory if source else x
    scores = g.contract(g.linear(x, head, "W_q"), g.linear(memory, head, "W_k"), over=head, name="scores", **given)
    probs = g.softmax(scores, "probs", mask="none", **given)
    g.loss(g.linear(g.attend(probs, g.linear(memory, head, "W_v"), "attended", **given), classes, "W_out"),
           CROSS_ENTROPY)
    return g


def test_whole_pairs_of_a_cross_attention_to_a_fixed_source():
    """Keys of a memory input whose layout records a fixed position axis (as a traced input's does): the declared key
    count (O(1)) is the derived one (`counts.position_scale`)."""
    g = _cross_attention(source=True)
    assert (_op(g, "contract").attrs["keys"], _op(g, "contract").attrs["queries"]) == (ONE, Mono.of(seq=1))
    _assert_whole(g, True)


@pytest.mark.parametrize("counted", [False, True])
def test_whole_pairs_fails_where_the_declared_key_count_is_not_the_executed_one(counted):
    """A contraction declared over ``keys=ONE`` whose keys are computed from the sequence sums over every position
    (``counted``: even with another input's finite count declared for them): the flag is false and the rule reads the
    two-term claims."""
    g = _cross_attention(source=False, counted=counted)
    assert _op(g, "contract").attrs["keys"] == ONE
    _assert_whole(g, False)
    a = rules.Assumptions()
    read = set().union(*(_reads(_op(g, kind), a, [X_A, X_B])[1] for kind in ("contract", "attend")))
    assert not read & ALIGNED_CLAIMS - {ATTEND_BACKWARD_PROBS_ALIGNED.name}       # the value-dim sum has no positions
    assert {CONTRACT_BACKWARD_KEYS.name, CONTRACT_BACKWARD_QUERIES.name, ATTEND_BACKWARD_VALUES.name} <= read


@pytest.mark.parametrize("case", ["keys", "queries", "axis", "sequence"])
def test_whole_pairs_checks_a_recorded_input_extent_against_the_declared_count(case):
    """A memory input of a recorded fixed extent: its positions declared at the sequence's count (as keys or as
    queries, no ``key_count``), or counted on another recorded axis, fail the flag; an input whose recorded extent is
    the sequence's passes."""
    g = Graph(seq=Mono.of(seq=1))
    width, head = g.dim("width"), g.dim("head")
    x, memory = g.input("query", width, encoding="dense"), g.input("memory", width, encoding="dense")
    g.position_extents[("memory", 1)] = (6, Mono())
    q, k, given = {"keys": (x, memory, {}), "queries": (memory, x, {}), "sequence": (x, x, {}),
                   "axis": (x, memory, dict(keys=ONE, key_count=("input", "memory", 2)))}[case]
    if case == "axis":
        g.position_extents[("memory", 2)] = (6, Mono())
    if case == "sequence":
        g.position_extents[("query", 1)] = (32, Mono.of(seq=1))
    scores = g.contract(g.linear(q, head, "W_q"), g.linear(k, head, "W_k"), over=head, name="scores", **given)
    assert whole_pairs(scores.producer) == (case == "sequence")


def _rms(x) -> float:
    return float(x.pow(2).mean().sqrt())


def _slope(xs, ys) -> float:
    import numpy as np
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def _window_case(N):
    """The executed 2-key window: keys +-sqrt(N/2) at the last two positions and 0 elsewhere, a uniform window row
    (queries 0) given the incoming pair (2, -2) on the last query. The shipped contract, keymask and softmax run under
    autograd; returns (dS, dq, keys, visible pairs)."""
    import torch
    from tensor_engine import torch_ops
    from tensor_engine.primitives import keymask, softmax
    q = torch.zeros(1, N, 1, dtype=torch.float64, requires_grad=True)
    k = torch.zeros(1, N, 1, dtype=torch.float64)
    k[0, -2:, 0] = torch.tensor([1.0, -1.0], dtype=torch.float64) * (N / 2) ** 0.5
    scores = torch_ops.contract(q, k, 1, 1.0)
    probs = softmax.softmax(keymask.keymask(scores, "window", count=2), "none")
    incoming = torch.zeros_like(probs)
    incoming[0, -1, -2:] = torch.tensor([2.0, -2.0], dtype=torch.float64)
    dS, dq = torch.autograd.grad(probs, (scores, q), incoming)
    return dS, dq, k, int(keymask.visible("window", N, N, 2).sum())


def test_a_window_narrower_than_the_positions_breaks_the_one_term_reading_of_the_queries_gradient():
    """Negative control of `CONTRACT_BACKWARD_KEYS_ALIGNED` read as `count * rms(grad) * rms(keys)` (the rule's one
    term, grad over the visible pairs) with a mask narrower than the positions: the keys' whole-tensor RMS is 1, the
    visible score gradient (1, -1) on the last window has RMS (2N - 1)^-1/2 * sqrt 2, yet the executed query gradient
    has RMS sqrt 2 whatever N: the one-term reading falls short by sqrt(2N - 1) / 2 ~ N^1/2 (exact, the tensors are
    deterministic, float64). The whole-tensor bound ms(da) <= f^2 S Tk^2 ms(dS) ms(b) holds with equality."""
    sizes, ratios = [32, 128, 512, 1024], []
    for N in sizes:
        dS, dq, k, visible = _window_case(N)
        assert dS[0, -1, -2:].tolist() == pytest.approx([1.0, -1.0], abs=1e-12) and dS.abs().sum() == pytest.approx(2)
        rms_dS, rms_keys, rms_dq = (dS.pow(2).sum() / visible).sqrt(), _rms(k), _rms(dq)
        assert rms_keys == pytest.approx(1, rel=1e-12) and rms_dq == pytest.approx(2 ** 0.5, rel=1e-12)
        ratios.append(rms_dq / (2 * float(rms_dS) * rms_keys))
        assert ratios[-1] == pytest.approx((2 * N - 1) ** 0.5 / 2, rel=1e-12)
        bound = float(dS.pow(2).mean()) * N ** 2 * rms_keys ** 2             # f^2 S Tk^2 ms(dS) ms(b), S = f = 1
        assert rms_dq ** 2 == pytest.approx(bound, rel=1e-12)
    predicted = _slope(sizes, [(2 * N - 1) ** 0.5 / 2 for N in sizes])
    assert _slope(sizes, ratios) == pytest.approx(predicted, rel=1e-9)
    assert abs(_slope(sizes, ratios) - 0.5) < 0.01          # (2N - 1) / 2N is within 1.6% of 1 from N = 32


def test_growing_heads_break_the_one_term_reading_of_the_weights_gradient():
    """Negative control of `ATTEND_BACKWARD_PROBS_ALIGNED` read as `count * rms(g) * rms(v)` with H heads (one value
    coordinate each) growing at fixed positions: g and v entirely in one head at magnitude sqrt H have whole-tensor
    RMS 1, yet the executed dp has RMS sqrt H (the one-term reading is 1): short by H^1/2, exactly. The whole-tensor
    bound ms(dp) <= S D^2 ms(g) ms(v) (S = H head slices, D = 1) holds with equality."""
    import torch
    from tensor_engine.primitives.attend import attend
    sizes, ratios, Tq, Tk, D = [4, 16, 64, 256], [], 3, 5, 1
    for H in sizes:
        p = torch.full((1, Tq, Tk, H), 1 / Tk, dtype=torch.float64, requires_grad=True)
        g = torch.zeros(1, Tq, H, D, dtype=torch.float64)
        v = torch.zeros(1, Tk, H, D, dtype=torch.float64)
        g[:, :, 0], v[:, :, 0] = H ** 0.5, H ** 0.5
        (dp,) = torch.autograd.grad(attend(p, v), p, g)
        assert _rms(g) == pytest.approx(1, rel=1e-12) and _rms(v) == pytest.approx(1, rel=1e-12)
        ratios.append(_rms(dp) / (D * _rms(g) * _rms(v)))
        assert ratios[-1] == pytest.approx(H ** 0.5, rel=1e-12)
        assert _rms(dp) ** 2 == pytest.approx(H * D ** 2 * _rms(g) ** 2 * _rms(v) ** 2, rel=1e-12)
    assert _slope(sizes, ratios) == pytest.approx(0.5, rel=1e-12)


def test_a_declared_key_count_below_the_executed_one_breaks_the_one_term_reading():
    """Negative control of `CONTRACT_BACKWARD_KEYS_ALIGNED` read with a declared key count (ONE) below the T keys the
    shipped contract sums over: a score gradient 1/T on every pair and keys all 1 (Cauchy-Schwarz attained) give the
    executed query gradient RMS 1, the one-term reading `count * rms(dS) * rms(keys)` 1/T: short by T, exactly. The
    whole-tensor bound ms(da) <= S Tk^2 ms(dS) ms(b) holds with equality."""
    import torch
    from tensor_engine import torch_ops
    sizes, ratios = [16, 64, 256, 1024], []
    for T in sizes:
        q = torch.zeros(1, T, 1, dtype=torch.float64, requires_grad=True)
        k = torch.ones(1, T, 1, dtype=torch.float64)
        scores = torch_ops.contract(q, k, 1, 1.0)
        incoming = torch.full_like(scores, 1 / T)
        (dq,) = torch.autograd.grad(scores, q, incoming)
        ratios.append(_rms(dq) / (1 * _rms(incoming) * _rms(k)))
        assert _rms(dq) == pytest.approx(1, rel=1e-12) and ratios[-1] == pytest.approx(T, rel=1e-12)
        assert _rms(dq) ** 2 == pytest.approx(T ** 2 * float(incoming.pow(2).mean()) * _rms(k) ** 2, rel=1e-12)
    assert _slope(sizes, ratios) == pytest.approx(1, rel=1e-12)


def test_a_stale_key_count_over_reshaped_memory_breaks_the_one_term_reading():
    """Negative control of `CONTRACT_BACKWARD_KEYS_ALIGNED` read at a count taken from a stale declaration: a memory of
    shape (1, 1, N, 1) with a recorded fixed position axis reshaped to the keys (1, N, 1) is summed over N keys by the
    shipped contract. Unit keys and a score gradient 1/N on every pair give the executed query gradient RMS 1 and the
    reading at count ONE 1/N: short by N, exactly; the whole-tensor bound is attained. The engine derives the keys'
    positions from the input's layout (its recorded fixed axis times N), never from the declared count, and refuses
    the contraction: N positions lie beyond the one on its keys axis (the frontend refuses the reshape of a traced
    extent-1 axis)."""
    import torch
    from tensor_engine import torch_ops
    sizes, ratios = [16, 64, 256, 1024], []
    for N in sizes:
        q = torch.zeros(1, 1, 1, dtype=torch.float64, requires_grad=True)
        keys = torch.ones(1, 1, N, 1, dtype=torch.float64).reshape(1, N, 1)
        scores = torch_ops.contract(q, keys, 1, 1.0)
        incoming = torch.full_like(scores, 1 / N)
        (dq,) = torch.autograd.grad(scores, q, incoming)
        ratios.append(_rms(dq) / (_rms(incoming) * _rms(keys)))
        assert _rms(dq) == pytest.approx(1, rel=1e-12) and ratios[-1] == pytest.approx(N, rel=1e-12)
        assert _rms(dq) ** 2 == pytest.approx(N * float(incoming.pow(2).mean()) * N * _rms(keys) ** 2, rel=1e-12)
    assert _slope(sizes, ratios) == pytest.approx(1, rel=1e-12)
    g = Graph()
    width, head, n = g.dim("width"), g.dim("head"), g.dim("n", n=1)
    x, memory = g.input("query", width, encoding="dense"), g.input("memory", width, encoding="dense")
    g.position_extents[("memory", 1)] = (1, Mono())
    memory.layout = ("batch", ("input", "memory", 1), n, *memory.dims)       # the fixed axis times N positions
    with pytest.raises(DerivationError, match="W_k has n positions, 1 of them along its keys axis"):
        g.contract(g.linear(x, head, "W_q"), g.linear(memory, head, "W_k"), over=head, name="scores", keys=ONE,
                   key_count=("input", "memory", 1))


def _rectangular(mask: str = "causal", counts: bool = True, extra_reader: bool = False,
                 between: str | None = None, queries: Mono = ONE) -> Graph:
    """``queries`` query positions (default: two fixed ones; recorded in the queries' layout) over the sequence's keys,
    softmax ``mask`` (its counts declared as the contraction's unless ``counts`` is False, which leaves them at the
    graph's sequence);
    ``extra_reader``: a second, unmasked softmax and attend of the same scores; ``between``: an op the softmax reads
    the scores through ("stop_gradient", "norm" over the heads, or a per-head "bias")."""
    g = Graph(seq=Mono.of(seq=1))
    width, heads, head, classes = g.dim("width"), g.dim("heads", base_size=4), g.dim("head"), g.dim("classes")
    x, memory = g.input("query", width, encoding="dense"), g.input("keys", width, encoding="dense")
    g.position_extents[("query", 1)] = (2, queries)
    x.layout = ("batch", ("input", "query", 1), *x.dims)
    given = dict(queries=queries)
    scores = g.contract(g.linear(x, (heads, head), "W_q"), g.linear(memory, (heads, head), "W_k"), over=head,
                        name="scores", **given)
    values = g.linear(memory, (heads, head), "W_v")
    logits = {None: lambda: scores, "stop_gradient": lambda: g.stop_gradient(scores),
              "norm": lambda: g.norm(scores, "normed", gain=False),
              "bias": lambda: g.bias(scores, "shift", dims=(heads,))}[between]()
    out = g.attend(g.softmax(logits, "probs", mask=mask, **(given if counts else {})), values, "attended", **given)
    if extra_reader:
        out = g.add(out, g.attend(g.softmax(scores, "all_probs", mask="none", **given), values, "all_attended",
                                  **given), "total")
    g.loss(g.linear(g.reshape(out, (g.dim("merged"),), "merge"), classes, "W_out"), CROSS_ENTROPY)
    return g


def _laid_out(g: Graph, name: str, how: str) -> Tensor:
    """A dense input ``name`` of ``g`` with its own position axes: one of an extent "unrecorded" or recorded as "one"
    position; "split" (one position, then the sequence's); the sequence's, then one more: a "grid" (the sequence's
    again), "open" (of no recorded extent), "fixed" (4) or "thin" (1); "shared": the sequence's and no example axis."""
    t = g.input(name, g.dims["width"], encoding="dense")
    own = ("input", name, 1)
    lead = {"unrecorded": (own,), "one": (own,), "split": (1, g.seq), "grid": (g.seq, g.seq),
            "open": (g.seq, ("input", name, 2)), "fixed": (g.seq, 4), "thin": (g.seq, 1), "shared": (g.seq,)}[how]
    t.layout = (*(() if how == "shared" else ("batch",)), *lead, *t.dims)
    if how == "one":
        g.position_extents[(name, 1)] = (1, Mono())
    return t


def _sequence_attention(softmax_keys: Mono | None = None, mask: str = "none", sink: bool = False,
                        seq: Mono = Mono.of(seq=1), values: str | None = None, queries: str | None = None,
                        keys: str | None = None) -> Graph:
    """Self-attention over ``seq`` positions whose softmax (``sink``: sink softmax) under ``mask`` declares
    ``softmax_keys`` keys per query (default: the sequence's). ``queries``, ``keys``, ``values``: that operand is not
    the tokens' but a separate input's (`_laid_out`), or for the values the sequence's first position as a "slice"
    or a "pick"."""
    g = Graph(seq=seq)
    width, head, classes = g.dim("width"), g.dim("head"), g.dim("classes")
    x = g.input("tokens", width, encoding="dense")
    q, k = (x if how is None else _laid_out(g, name, how) for name, how in (("query", queries), ("key", keys)))
    if values in ("slice", "pick"):
        source = g.slice(x, x.dims, "first", position_index=(1, {"slice": slice(0, 1), "pick": 0}[values]))
    else:
        source = x if values is None else _laid_out(g, "value", values)
    scores = g.contract(g.linear(q, head, "W_q"), g.linear(k, head, "W_k"), over=head, name="scores")
    probs = (g.sink_softmax if sink else g.softmax)(scores, "probs", mask=mask, **(
        {} if softmax_keys is None else {"keys": softmax_keys}))
    g.loss(g.linear(g.attend(probs, g.linear(source, head, "W_v"), "attended"), classes, "W_out"), CROSS_ENTROPY)
    return g


# the aligned claims of the sums over positions
POSITION_SUMS = ALIGNED_CLAIMS - {ATTEND_BACKWARD_PROBS_ALIGNED.name}


def _position_sums_read(graph: Graph) -> set:
    """The aligned position-sum claims the backward of every contract and attend of ``graph`` reads (training)."""
    return set().union(*(_reads(op, rules.Assumptions(), [X_A, X_B])[1] for op in graph.ops
                         if op.kind in ("contract", "attend"))) & POSITION_SUMS


def _assert_credit_withheld(graph: Graph) -> None:
    """Neither the contraction nor any attend is whole and no aligned position-sum claim is read."""
    assert not any(whole_pairs(op) for op in graph.ops if op.kind in ("contract", "attend"))
    assert not _position_sums_read(graph)


def _assert_credit_given(graph: Graph) -> None:
    """The positive control: the contraction and every attend are whole and the position-sum claims are read."""
    assert all(whole_pairs(op) for op in graph.ops if op.kind in ("contract", "attend"))
    assert _position_sums_read(graph) == POSITION_SUMS


def _assert_causal_shortfall() -> None:
    """2 queries over N keys through the shipped causal softmax and attend at zero logits, unit incoming gradients: the
    probabilities' whole-tensor RMS sqrt(3 / 4N), the value gradient's sqrt(5 / 2N), against the reading
    N^-1 * count (2) * rms(g) (1): short by sqrt(5N / 8), slope 1/2; the whole-tensor bound 3 / N holds."""
    import torch
    from tensor_engine.primitives.attend import attend
    from tensor_engine.primitives.softmax import softmax
    sizes, ratios = [32, 128, 512, 2048], []
    for N in sizes:
        probs = softmax(torch.zeros(1, 2, N, dtype=torch.float64), "causal")
        v = torch.zeros(1, N, 1, dtype=torch.float64, requires_grad=True)
        out = attend(probs, v)
        (dv,) = torch.autograd.grad(out, v, torch.ones_like(out), retain_graph=True)
        assert _rms(probs) == pytest.approx((3 / (4 * N)) ** 0.5, rel=1e-12)
        assert _rms(dv) == pytest.approx((5 / (2 * N)) ** 0.5, rel=1e-12)
        ratios.append(_rms(dv) / (2 / N))
        assert ratios[-1] == pytest.approx((5 * N / 8) ** 0.5, rel=1e-12)
        assert _rms(dv) ** 2 <= 4 * _rms(probs) ** 2 * (1 + 1e-12) and _rms(dv) ** 2 == pytest.approx(5 / (2 * N))
        assert float((probs ** 2).sum()) / 3 == pytest.approx(1 / 2, rel=1e-12)       # per visible pair: 3 of them
    assert _slope(sizes, ratios) == pytest.approx(0.5, abs=1e-3)       # sqrt(5N / 8) is exactly N^1/2 times a constant


def test_a_causal_mask_over_more_keys_than_queries_breaks_the_one_term_reading_of_the_values_gradient():
    """Negative control of `ATTEND_BACKWARD_VALUES_ALIGNED` (executed numbers: `_assert_causal_shortfall`). The causal
    softmax's rows see min(queries, keys) keys (`softmax.row_count`): ONE here, whose weights' mean square per visible
    pair, 1/2 at every N, it reads. The engine marks the contraction behind the logits narrowed (`base.consume`: its
    own counts keep more keys than the softmax's), its counts untouched: the flag is false for it and the attend, which
    read no aligned position-sum claim; with no mask they are whole."""
    _assert_causal_shortfall()
    graph = _rectangular()
    contract = _op(graph, "contract")
    assert contract.attrs["narrowed"] and (contract.attrs["keys"], contract.attrs["queries"]) == (Mono.of(seq=1), ONE)
    assert _op(graph, "softmax").attrs["keys"] == ONE == _op(graph, "attend").attrs["keys"]
    _assert_credit_withheld(graph)
    _assert_credit_given(_rectangular("none"))


def test_a_causal_softmax_with_default_counts_is_not_whole():
    """Negative control (hole a): the softmax's counts left at the sequence's default read the executed shape
    (`softmax.executed_pairs`: 2 queries), and the contraction's pairs (many keys, 2 queries) are still those the mask
    hides (the executed numbers of `_assert_causal_shortfall`)."""
    _assert_causal_shortfall()
    graph = _rectangular(counts=False)
    assert _op(graph, "softmax").attrs["queries"] == ONE and _op(graph, "contract").attrs["narrowed"]
    _assert_credit_withheld(graph)


def test_a_second_unmasked_reader_does_not_restore_a_causally_narrowed_contraction():
    """Negative control (hole b): a second softmax and attend with no mask and matching counts read the same scores;
    the contraction a causal reader narrowed stays narrowed (the union of the reads' counts is the contraction's own),
    so neither it nor any attend is whole (executed numbers: `_assert_causal_shortfall`). The unmasked reader alone
    leaves everything whole."""
    _assert_causal_shortfall()
    _assert_credit_withheld(_rectangular(extra_reader=True))
    _assert_credit_given(_rectangular("none"))


@pytest.mark.parametrize("between", ["stop_gradient", "norm"])
def test_an_op_between_the_scores_and_their_causal_softmax_still_narrows_the_contraction(between):
    """Negative controls: the causal softmax reads the scores through a stop_gradient (no gradient reaches the
    contraction) or through a norm over the heads (which passes no pairs on). The weights are the masked ones either
    way (at equal logits both ops leave them equal: the executed numbers of `_assert_causal_shortfall`). Only a
    normaliser consuming the scores directly leaves a contraction whole, so any op between withholds the credit,
    whatever the mask."""
    _assert_causal_shortfall()
    for mask in ("causal", "none"):
        graph = _rectangular(mask, between=between)
        assert _op(graph, "contract").attrs["narrowed"]
        _assert_credit_withheld(graph)


def test_an_attend_is_whole_only_through_weights_a_normaliser_makes_of_the_scores_directly():
    """An op between the normaliser and the attend (here a dropout of the weights) leaves the attend not whole, even
    where its values are themselves a whole normaliser's weights: every input the attend does not carry must be one."""
    g = Graph(seq=Mono.of(seq=1))
    width, head = g.dim("width"), g.dim("head")
    x = g.input("tokens", width, encoding="dense")
    scores, other = (g.contract(g.linear(x, head, f"W_q{i}"), g.linear(x, head, f"W_k{i}"), over=head,
                                name=f"scores{i}") for i in (1, 2))
    values = g.softmax(other, "values", mask="none")
    direct = g.attend(g.softmax(scores, "probs", mask="none"), values, "direct").producer
    dropped = g.attend(g.dropout(g.softmax(scores, "again", mask="none"), 0.1, "dropped"), values, "through").producer
    assert whole_pairs(direct) and not whole_pairs(dropped)


def test_a_declared_softmax_key_count_above_the_contractions_breaks_the_one_term_reading():
    """Negative control (hole c): a softmax declaring seq^2 keys over a contraction of seq keys (its forward reads
    seq^-2), unmasked. Executed (shipped softmax and attend, T queries over T keys, zero logits, unit gradients):
    rms(p) = 1/T, dv_k = sum_q p_qk = 1 so rms(dv) = 1, against the reading count (T) * T^-2 * 1 = 1/T: short by T,
    exactly, slope 1; the whole-tensor bound T^2 ms(p) = 1 is attained. The engine marks the contraction narrowed: its
    reader's declared keys are not its own. The same graph with the declared keys equal stays whole."""
    import torch
    from tensor_engine.primitives.attend import attend
    from tensor_engine.primitives.softmax import softmax
    sizes, ratios = [16, 64, 256, 1024], []
    for T in sizes:
        probs = softmax(torch.zeros(1, T, T, dtype=torch.float64), "none")
        v = torch.zeros(1, T, 1, dtype=torch.float64, requires_grad=True)
        out = attend(probs, v)
        (dv,) = torch.autograd.grad(out, v, torch.ones_like(out))
        assert _rms(probs) == pytest.approx(1 / T, rel=1e-12) and _rms(dv) == pytest.approx(1, rel=1e-12)
        ratios.append(_rms(dv) / (T * T ** -2))
        assert ratios[-1] == pytest.approx(T, rel=1e-12)
        assert _rms(dv) ** 2 == pytest.approx(T ** 2 * _rms(probs) ** 2, rel=1e-12)
    assert _slope(sizes, ratios) == pytest.approx(1, rel=1e-12)
    graph = _sequence_attention(Mono.of(seq=2))
    assert _op(graph, "contract").attrs["narrowed"]
    _assert_credit_withheld(graph)
    _assert_credit_given(_sequence_attention())


def _first_rows_gradient(T: int, keys):
    """Square causal attention of T positions through the shipped contract, causal softmax and attend under autograd:
    zero queries, ``keys``, alternating values, a unit output gradient at query 2 alone. The gradients of the queries,
    the scores and the weights."""
    import torch
    from tensor_engine import torch_ops
    from tensor_engine.primitives.softmax import softmax
    q = torch.zeros(1, T, 1, dtype=torch.float64, requires_grad=True)
    values = torch.tensor([(-1.0) ** k for k in range(T)], dtype=torch.float64).reshape(1, T, 1)
    scores = torch_ops.contract(q, keys, 1, 1.0)
    probs = softmax(scores, "causal")
    out = attend(probs, values)
    incoming = torch.zeros_like(out)
    incoming[0, 1] = 1
    return torch.autograd.grad(out, (q, scores, probs), incoming)


SIZES = [16, 64, 256, 1024]


def test_a_gradient_on_a_causal_masks_first_rows_breaks_the_row_law():
    """Negative control of `softmax.ROW_LAW` in training (`_first_rows_gradient`, keys 1 and -1 at the first two
    positions): the cotangent sits on one 2-key row, so the query gradient is short of the reading count (T) * rms(dP)
    / T * rms(keys) by sqrt(T / 2). The engine reads the contraction whole behind a causal softmax or sink softmax over
    growing keys, its aligned claims, the softmax stating the law (also on a `Graph.along` ray growing them, which a
    sink's count refuses), none over a fixed count."""
    import torch
    ratios = []
    for T in SIZES:
        keys = torch.zeros(1, T, 1, dtype=torch.float64)
        keys[0, 0, 0], keys[0, 1, 0] = 1, -1
        dq, dscores, dprobs = _first_rows_gradient(T, keys)
        assert dscores[0, 1, :2].tolist() == [0.5, -0.5] and float(dscores.abs().sum()) == 1
        ratios.append(_rms(dq) / (T * (_rms(dprobs) / T) * _rms(keys)))
        assert ratios[-1] == pytest.approx((T / 2) ** 0.5, rel=1e-12)
        assert _rms(dq) ** 2 == pytest.approx(T ** 2 * _rms(dscores) ** 2 * _rms(keys) ** 2, rel=1e-12)
    assert _slope(SIZES, ratios) == pytest.approx(0.5, rel=1e-12)
    a, contract_claims = rules.Assumptions(), {CONTRACT_BACKWARD_KEYS_ALIGNED.name,
                                               CONTRACT_BACKWARD_QUERIES_ALIGNED.name}
    for sink in (False, True):
        graph = _sequence_attention(mask="causal", sink=sink)
        kind = "sink_softmax" if sink else "softmax"
        contract, attend_op, probs = _op(graph, "contract"), _op(graph, "attend"), _op(graph, kind)
        assert whole_pairs(contract) and whole_pairs(attend_op)
        assert contract_claims <= _reads(contract, a, [X_A, X_B])[1]
        assert not {regime for _, regime in _stated(contract, a)} & {NO_LOCAL_CONCENTRATION}
        assert ROW_LAW in of(probs).own_stated(probs)
        fixed = _op(_sequence_attention(mask="causal", sink=sink, seq=ONE), kind)
        assert ROW_LAW not in of(fixed).own_stated(fixed)
        _assert_credit_given(_sequence_attention(mask="causal", sink=sink))
        shrinking = _sequence_attention(mask="causal", sink=sink, seq=Mono.of(seq=-1))
        assert ROW_LAW not in of(_op(shrinking, kind)).own_stated(_op(shrinking, kind))
        if sink:      # its count min(queries m, m^4)^1/4 takes the other branch on the ray: refused (`check_rows`)
            with pytest.raises(DerivationError, match="on this ray"):
                shrinking.along({"seq": F(-1)})
            continue
        grown = shrinking.along({"seq": F(-1)})
        grown_probs = _op(grown, kind)
        assert grown_probs.attrs["keys"] == Mono.of(t=1) and ROW_LAW in of(grown_probs).own_stated(grown_probs)
        assert whole_pairs(_op(grown, "contract"))


def test_a_gradient_on_a_causal_masks_first_rows_breaks_the_row_law_at_init_too():
    """Negative control of `softmax.ROW_LAW` at init (independent keys, `value_independence` 1;
    `_first_rows_gradient`): query 2's two visible score gradients are +-1/2 whatever the keys, so over independent unit
    keys (exactly: the four signs of the two visible ones) the query gradient's mean square is 1 / 2T, against the
    reading count^1/2 (sqrt T) * rms(dP) / T * rms(keys) = 1 / T: short by sqrt(T / 2). The engine states the row law
    there, at init as in training, and `no local concentration` on none of the contraction's or attend's sums."""
    import itertools
    import torch
    ratios = []
    for T in SIZES:
        squares = []
        for signs in itertools.product((1.0, -1.0), repeat=2):
            keys = torch.ones(1, T, 1, dtype=torch.float64)
            keys[0, 0, 0], keys[0, 1, 0] = signs
            dq, dscores, dprobs = _first_rows_gradient(T, keys)
            assert dscores[0, 1, :2].tolist() == [0.5, -0.5] and _rms(keys) == 1
            squares.append(_rms(dq) ** 2)
        assert sum(squares) / 4 == pytest.approx(1 / (2 * T), rel=1e-12)
        ratios.append((sum(squares) / 4) ** 0.5 / (T ** 0.5 * (_rms(dprobs) / T) * 1))
        assert ratios[-1] == pytest.approx((T / 2) ** 0.5, rel=1e-12)
    assert _slope(SIZES, ratios) == pytest.approx(0.5, rel=1e-12)
    init = rules.Assumptions(gradient_scale="init", value_independence="1")
    for sink in (False, True):
        graph = _sequence_attention(mask="causal", sink=sink)
        probs = _op(graph, "sink_softmax" if sink else "softmax")
        assert ROW_LAW in of(probs).own_stated(probs)
        for a in (init, rules.Assumptions()):
            for kind in ("contract", "attend"):
                assert NO_LOCAL_CONCENTRATION not in {regime for _, regime in _stated(_op(graph, kind), a)}, kind


def test_a_causal_attend_reads_whole_at_its_rows_exact_weight_energy():
    """The values' gradient behind a causal softmax over growing keys, square and over T^2 queries: the attend reads
    whole-tensor Cauchy-Schwarz at the weights' energy, which is exactly sum_q 1/K_q (executed, shipped causal softmax
    at zero logits; claims.SOFTMAX_ROW_COUNT (i)), no operator norm (it grows as T^1/2 over T^2 queries). Per visible
    pair that energy is the derived count's T^-2e within the claim's log factor, e the softmax's keys exponent along
    the sequence (1 both: T^2 queries see min(q + 1, T) keys); the engine reads the attend and its contraction whole
    there, and over a fixed count."""
    import math
    import torch
    from tensor_engine.primitives.softmax import softmax
    for graph, rows in ((_sequence_attention(mask="causal"), lambda T: T),
                        (_rectangular(queries=Mono.of(seq=2)), lambda T: T * T)):
        contract, attend_op = _op(graph, "contract"), _op(graph, "attend")
        e = _op(graph, "softmax").attrs["keys"].get("seq")
        assert e == 1 and whole_pairs(contract) and whole_pairs(attend_op)
        for T in SIZES[:3]:
            probs = softmax(torch.zeros(1, rows(T), T, dtype=torch.float64), "causal")
            visible = [min(q, T) for q in range(1, rows(T) + 1)]
            energy = float(probs.square().sum())
            assert energy == pytest.approx(sum(1 / K for K in visible), rel=1e-12)
            per_pair = energy / sum(visible)
            assert 1 / (2 * (1 + math.log(T))) <= per_pair * T ** (2 * e) <= 2 * (1 + math.log(T))
    _assert_credit_given(_sequence_attention(mask="causal", seq=ONE))


def _one_key_attention() -> Graph:
    """The sequence's queries over a memory input of one position (recorded in its layout) through a sink softmax,
    attended over the sequence's values: weights of one key, which the attend broadcasts over the values' positions."""
    g = Graph(seq=Mono.of(seq=1))
    width, head = g.dim("width"), g.dim("head")
    x, memory = g.input("tokens", width, encoding="dense"), g.input("memory", width, encoding="dense")
    g.position_extents[("memory", 1)] = (1, Mono())
    memory.layout = ("batch", ("input", "memory", 1), *memory.dims)
    scores = g.contract(g.linear(x, head, "W_q"), g.linear(memory, head, "W_k"), over=head, name="scores", keys=ONE)
    g.attend(g.sink_softmax(scores, "probs", mask="none", keys=ONE), g.linear(x, head, "W_v"), "attended", keys=ONE)
    return g


def _pooled_attention() -> Graph:
    """One query, the sequence's first position (a pick: its axis is not derived), over the sequence's keys and
    values."""
    g = Graph(seq=Mono.of(seq=1))
    width, head = g.dim("width"), g.dim("head")
    x = g.input("tokens", width, encoding="dense")
    first = g.slice(x, x.dims, "first", position_index=(1, 0))
    scores = g.contract(g.linear(first, head, "W_q"), g.linear(x, head, "W_k"), over=head, name="scores", queries=ONE)
    g.attend(g.softmax(scores, "probs", mask="none", queries=ONE), g.linear(x, head, "W_v"), "attended", queries=ONE)
    return g


def test_an_operand_broadcast_over_the_other_operands_keys_is_refused():
    """Negative controls where the shipped attend broadcasts one operand over the other's keys, unit gradients: one
    value position under uniform weights (1, T, T) gives a values' gradient T against the reading 1; weights of one
    key (1/2) over T unit values, a weights' gradient T against 1. The engine refuses either where the two key axes'
    extents are derived (`base.contracted_axes`); behind a pick (no derived axis) it reads no aligned claim and
    states `no local concentration`. One picked query leaves the weights' gradient its aligned claim."""
    import torch
    from tensor_engine.primitives.sink_softmax import sink_softmax
    for T in (8, 16, 32, 64):
        probs = torch.full((1, T, T), 1 / T, dtype=torch.float64)
        v = torch.zeros(1, 1, T, 3, dtype=torch.float64, requires_grad=True)
        out = attend(probs, v)
        (dv,) = torch.autograd.grad(out, v, torch.ones_like(out))
        assert out.shape == (1, T, T, 3) and torch.equal(dv, torch.full_like(v, T))
        assert _rms(dv) / (T * _rms(probs) * 1) == pytest.approx(T, rel=1e-12)
        one_key = sink_softmax(torch.zeros(1, T, 1, dtype=torch.float64), torch.zeros((), dtype=torch.float64))
        one_key.requires_grad_()
        out = attend(one_key, torch.ones(1, T, 1, dtype=torch.float64))
        (dp,) = torch.autograd.grad(out, one_key, torch.ones_like(out))
        assert torch.equal(one_key, torch.full_like(one_key, 0.5)) and torch.equal(dp, torch.full_like(dp, T))
    for values in ("one", "split", "slice"):
        with pytest.raises(DerivationError, match="keys axes .* have different extents"):
            _sequence_attention(values=values)
    with pytest.raises(DerivationError, match="keys axes .* have different extents"):
        _one_key_attention()
    picked = _op(_sequence_attention(values="pick"), "attend")
    assert not picked.attrs["axes_match"] and not picked.attrs["positions_match"]
    for a in (rules.Assumptions(), rules.Assumptions(gradient_scale="init", value_independence="1")):
        assert not _reads(picked, a, [X_A, X_B])[1] & ALIGNED_CLAIMS
        assert {(0, NO_LOCAL_CONCENTRATION), (1, NO_LOCAL_CONCENTRATION)} <= _stated(picked, a)
    whole = _op(_sequence_attention(), "attend")
    assert whole.attrs["axes_match"] and whole.attrs["positions_match"]
    pooled = _op(_pooled_attention(), "attend")
    assert pooled.attrs["axes_match"] and not whole_pairs(pooled)
    assert _reads(pooled, rules.Assumptions(), [X_A, X_B])[1] & ALIGNED_CLAIMS == {ATTEND_BACKWARD_PROBS_ALIGNED.name}
    assert (0, NO_LOCAL_CONCENTRATION) not in _stated(pooled, rules.Assumptions())


def _prefixed_attention(prefix: Mono, seq: Mono) -> Graph:
    """Unmasked self-attention, its counts the graph's ``seq``, over ``seq`` tokens joined with ``prefix`` positions of
    a second input."""
    g = Graph(seq=seq)
    width, head, classes = g.dim("width"), g.dim("head"), g.dim("classes")
    tokens, extra = g.input("tokens", width, encoding="dense"), g.input("prefix", width, encoding="dense")
    tokens.layout, extra.layout = ("batch", seq, width), ("batch", prefix, width)
    x = g.concat([tokens, extra], (width,), "joined", along="positions", physical_axis=1)
    scores = g.contract(g.linear(x, head, "W_q"), g.linear(x, head, "W_k"), over=head, name="scores")
    out = g.attend(g.softmax(scores, "probs", mask="none"), g.linear(x, head, "W_v"), "attended")
    g.loss(g.linear(out, classes, "W_out"), CROSS_ENTROPY)
    return g


def _memory_attention() -> Graph:
    """The sequence's queries over the m positions of a memory input whose layout names its position axis; its extent
    is not recorded."""
    g = Graph(seq=Mono.of(seq=1))
    width, head, classes = g.dim("width"), g.dim("head"), g.dim("classes")
    x, memory = g.input("tokens", width, encoding="dense"), g.input("memory", width, encoding="dense")
    memory.layout = ("batch", ("input", "memory", 1), *memory.dims)
    given = dict(keys=Mono.of(m=1))
    scores = g.contract(g.linear(x, head, "W_q"), g.linear(memory, head, "W_k"), over=head, name="scores", **given)
    out = g.attend(g.softmax(scores, "probs", mask="none", **given), g.linear(memory, head, "W_v"), "attended", **given)
    g.loss(g.linear(out, classes, "W_out"), CROSS_ENTROPY)
    return g


def _records(graph: Graph) -> dict:
    """Per contract and attend: its `base.executed` records, its ``narrowed`` mark and whether it is whole."""
    return {op.output.name: (op.attrs["axes_match"], op.attrs["positions_match"], bool(op.attrs.get("narrowed")),
                             whole_pairs(op)) for op in graph.ops if op.kind in ("contract", "attend")}


def test_the_records_whole_pairs_reads_are_those_of_a_graph_built_on_the_ray():
    """`Graph.along` and the start of a derivation (`solve.unstepped_graph`) retake the records `whole_pairs` reads
    (`base.retake`): a mapped graph has those of the same graph built on its ray. Lost: tokens joined with a / b
    prefix positions have t + t^2 on the ray a = t, b = 1 / t (executed: the keys' gradient is n + n^2 against the
    reading count n). Gained: on a ray fixing b or a, a prefix, a softmax's declared keys or a causal mask's keys no
    longer outgrow the contraction's. An extent recorded after the ops is read where a derivation starts."""
    import torch
    from tensor_engine import torch_ops
    for n in (4, 16, 64):
        positions = n + n * n
        queries = torch.ones(1, positions, 1, dtype=torch.float64)
        keys = torch.zeros(1, positions, 1, dtype=torch.float64, requires_grad=True)
        scores = torch_ops.contract(queries, keys, 1, 1.0)
        (dkeys,) = torch.autograd.grad(scores, keys, torch.ones_like(scores))
        assert _rms(dkeys) / (n * 1 * _rms(queries)) == n + 1
    a, ab, t = Mono.of(a=1), Mono.of(a=1, b=1), Mono.of(t=1)
    lost = _prefixed_attention(Mono.of(a=1, b=-1), a)
    _assert_credit_given(lost)
    _assert_credit_given(lost.along({"a": F(1), "b": F(1)}))
    outgrown = lost.along({"a": F(1), "b": F(-1)})
    assert _records(outgrown) == _records(_prefixed_attention(Mono.of(t=2), t))
    _assert_credit_withheld(outgrown)
    for graph, rates, built in ((_prefixed_attention(ab, a), {"a": F(1), "b": F(0)}, _prefixed_attention(t, t)),
                                (_sequence_attention(ab, seq=a), {"a": F(1), "b": F(0)}, _sequence_attention(t, seq=t))):
        _assert_credit_withheld(graph)
        gained = graph.along(rates)
        assert _records(gained) == _records(built)
        _assert_credit_given(gained)
    late = _sequence_attention()
    late.position_extents[("tokens", 1)] = (4, Mono.of(seq=2))
    _assert_credit_given(late)
    _assert_credit_withheld(unstepped_graph(late, None)[0])
    late = _memory_attention()
    _assert_credit_withheld(late)
    late.position_extents[("memory", 1)] = (4, Mono.of(m=1))
    _assert_credit_given(unstepped_graph(late, None)[0])


def test_a_refused_refresh_leaves_the_graphs_records():
    """A derivation's refresh that refuses (the values' extent, recorded after the ops as one position, makes the
    attend a broadcast) changes no record of the caller's graph."""
    graph = _sequence_attention(mask="causal", values="unrecorded")
    before = _records(graph)
    graph.position_extents[("value", 1)] = (1, Mono())
    with pytest.raises(DerivationError, match="keys axes .* have different extents"):
        unstepped_graph(graph, None)
    assert _records(graph) == before


def test_a_bypassed_zero_bias_leaves_the_softmax_reading_the_scores_directly():
    """A per-head bias between the scores and an unmasked softmax consumes the scores (narrowed). Frozen at zero it
    is dropped where a derivation starts (`solve.unstepped_graph`), whose graph then has the records of the one built
    without it; the caller's keeps its own."""
    graph = _rectangular("none", between="bias")
    _assert_credit_withheld(graph)
    stepped = unstepped_graph(graph, {"shift": "zero"})[0]
    assert "bias" not in {op.kind for op in stepped.ops} and _records(stepped) == _records(_rectangular("none"))
    _assert_credit_given(stepped)
    _assert_credit_withheld(graph)


def test_values_with_positions_beyond_the_key_axis_do_not_read_the_weights_gradient_at_the_feature_count():
    """Negative control of the weights' gradient where the values have positions the weights' key axis does not hold:
    uniform weights (1, T, T), unit values (1, T, T, D), unit gradients, through the shipped attend. The kernel sums
    the values' second position axis with their D features: T * D per entry against the reading count (D) * 1 * 1.
    The engine refuses values whose derived positions outgrow their key axis (`base.contracted_axes`); where that
    count is not derived (a second axis of no recorded extent) it reads no aligned claim and states `no local
    concentration`. A fixed second axis is a constant factor: read as the sequence's own values."""
    import torch
    D = 3
    for T in (4, 16, 64):
        probs = torch.full((1, T, T), 1 / T, dtype=torch.float64, requires_grad=True)
        out = attend(probs, torch.ones(1, T, T, D, dtype=torch.float64))
        (dp,) = torch.autograd.grad(out, probs, torch.ones_like(out))
        assert out.shape == (1, T, T, D) and torch.equal(dp, torch.full_like(dp, T * D))
    with pytest.raises(DerivationError, match="seq\\^2 positions, seq of them along its keys axis"):
        _sequence_attention(values="grid")
    unknown = _op(_sequence_attention(values="open"), "attend")
    assert not unknown.attrs["axes_match"]
    for a in (rules.Assumptions(), rules.Assumptions(gradient_scale="init")):
        assert not _reads(unknown, a, [X_A, X_B])[1] & ALIGNED_CLAIMS
        assert {(0, NO_LOCAL_CONCENTRATION), (1, NO_LOCAL_CONCENTRATION)} <= _stated(unknown, a)
    fixed = _sequence_attention(values="fixed")
    _assert_credit_given(fixed)
    assert ATTEND_BACKWARD_PROBS_ALIGNED.name in _reads(_op(fixed, "attend"), rules.Assumptions(), [X_A, X_B])[1]


def test_an_operand_with_positions_the_other_lacks_is_refused_on_either_side_of_a_contraction_and_an_attend():
    """Negative controls of the fallback where a gradient sums positions beyond the contracted axis that the other
    operand lacks, unit operands and gradients through the shipped kernels. Contraction, queries (1, T, 1, 1) over
    keys (1, T, T, 1): the queries' gradient is T^2 against the reading count (T) * 1 * 1. Attend, weights
    (1, T, T, T) (both contraction operands with a second axis) over values (1, T, 1, D): the values' gradient is T
    against count (T) * 1/T * 1. The engine refuses an operand whose derived positions outgrow its contracted axis,
    queries' or keys' (so no contraction's weights carry a further derived axis), also where both have one: it tracks
    no extent per later axis to tell a shared one from a broadcast. A later axis of no recorded extent builds, reads
    no aligned position-sum claim and states `no local concentration`; a fixed or one-position axis is a constant."""
    import torch
    from tensor_engine import torch_ops
    for T in (4, 16, 64):
        queries = torch.ones(1, T, 1, 1, dtype=torch.float64, requires_grad=True)
        scores = torch_ops.contract(queries, torch.ones(1, T, T, 1, dtype=torch.float64), 1, 1.0)
        (dq,) = torch.autograd.grad(scores, queries, torch.ones_like(scores))
        assert scores.shape == (1, T, T, T) and torch.equal(dq, torch.full_like(dq, T * T))
        values = torch.ones(1, T, 1, 3, dtype=torch.float64, requires_grad=True)
        out = attend(torch.full((1, T, T, T), 1 / T, dtype=torch.float64), values)
        (dv,) = torch.autograd.grad(out, values, torch.ones_like(out))
        assert out.shape == (1, T, T, 3) and torch.equal(dv, torch.full_like(dv, T))
    for operands in (dict(queries="thin", keys="grid"), dict(queries="grid", keys="thin"),
                     dict(queries="grid", keys="grid", values="thin"), dict(queries="grid", keys="grid")):
        with pytest.raises(DerivationError, match="seq\\^2 positions, seq of them along its (keys|queries) axis"):
            _sequence_attention(**operands)
    for operands in (dict(keys="open"), dict(queries="open", keys="open", values="thin")):
        graph = _sequence_attention(**operands)
        _assert_credit_withheld(graph)
        for a in (rules.Assumptions(), rules.Assumptions(gradient_scale="init", value_independence="1")):
            assert {(0, NO_LOCAL_CONCENTRATION), (1, NO_LOCAL_CONCENTRATION)} <= _stated(_op(graph, "contract"), a)
            assert (1, NO_LOCAL_CONCENTRATION) in _stated(_op(graph, "attend"), a)
    _assert_credit_given(_sequence_attention(queries="thin", keys="fixed", values="thin"))


def _thin_attention(**through) -> Graph:
    """Self-attention over tokens laid out (batch, seq, 1, width) whose "keys", "scores" or "weights" pass through
    ``through[...]`` (graph, tensor) -> tensor before they are read."""
    g = Graph(seq=Mono.of(seq=1))
    width, head, classes = g.dim("width"), g.dim("head"), g.dim("classes")
    x = g.input("tokens", width, encoding="dense")
    x.layout = ("batch", g.seq, 1, width)

    def passed(what: str, t: Tensor) -> Tensor:
        return through[what](g, t) if what in through else t
    q, k, v = (g.linear(x, head, f"W_{name}") for name in "qkv")
    scores = passed("scores", g.contract(q, passed("keys", k), over=head, name="scores"))
    weights = passed("weights", g.softmax(scores, "probs", mask="none"))
    g.loss(g.linear(g.attend(weights, v, "attended"), classes, "W_out"), CROSS_ENTROPY)
    return g


def _tabled(shape: tuple):
    """Adds a fixed table of zeros of ``shape`` ("T": the run's position count), declared as a buffer."""
    from tensor_engine.buffers import BufferFamily

    def zeros(op, ctx):
        import torch
        return torch.zeros([ctx.runtime_size("tokens", 1) if n == "T" else n for n in shape], dtype=torch.float64)
    return lambda g, t: g.offset(t, "tabled", buffer="table", family=BufferFamily("zeros", zeros),
                                 physical_rank=len(shape))


def _multiplied(shape: tuple):
    """Multiplies by a recorded fixed table of ones of ``shape``."""
    def scale(g, t):
        import torch
        out = g.scale(t, Mono(), "tabled")
        out.producer.attrs["table_value"] = torch.ones(shape).tolist()
        return out
    return scale


def _executed(graph: Graph, T: int, **inputs) -> dict:
    """The shapes the shipped executor gives ``graph``'s tensors over ``T`` positions (inputs of ones; ``inputs``:
    the shapes of those other than the tokens')."""
    import torch
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
    derivation = derive_for(graph, SGD)
    model = GraphModel(graph, derivation, parameterize(derivation, SGD),
                       Shape({d: 4 for d in graph.dims}, AxisRatios({}), {})).double()
    given = {name: torch.ones(shape, dtype=torch.float64) for name, shape in {"tokens": (1, T, 1, 4), **inputs}.items()}
    return {name: tuple(values[0].shape) for name, values in model(None, record=True, inputs=given)[1].items()}


@pytest.mark.parametrize("where,beyond,within", [("keys", _tabled((1, 1, "T", 1)), _tabled((1, "T", 1, 1))),
                                                 ("scores", _tabled((1, 1, 1, "T")), _tabled((1, "T", "T", 1))),
                                                 ("keys", _multiplied((1, 1, 1, 5)), _multiplied((1, 5, 1, 1)))],
                         ids=["keys plus", "scores plus", "keys times"])
def test_a_fixed_table_broadcast_beyond_its_input_is_refused_where_it_is_executed(where, beyond, within):
    """A table the graph does not prove within or beyond its input (`offset.table_within`) is stated within it, and
    the executor refuses one beyond it; one within runs."""
    from tensor_engine import SGD, derive_for
    from tensor_engine.assumptions import TABLE_WITHIN_INPUT
    from tensor_engine.errors import UnsupportedMeasurementError
    graph = _thin_attention(**{where: beyond})
    assert whole_pairs(_op(graph, "attend")) == (where == "keys") and _op(graph, "attend").attrs["axes_match"]
    assert TABLE_WITHIN_INPUT in derive_for(graph, SGD).stated
    with pytest.raises(UnsupportedMeasurementError, match="tabled: its fixed table of shape .* is broadcast beyond"):
        _executed(graph, 5)
    shapes = _executed(_thin_attention(**{where: within}), 5)
    assert shapes["tabled"] == shapes["W_k" if where == "keys" else "scores"] and shapes["probs"] == (1, 5, 5, 1)


def test_a_fixed_table_the_graph_proves_beyond_its_input_is_refused_before_any_coefficient():
    """No derivation for a table with more axes than its input of known layout, or a recorded extent that is neither
    one nor its input axis's exact one; a recorded table of one entry or a fixed dim's extent per axis states
    nothing; any other extent, or an input of no known layout (scores), states the precondition."""
    import torch
    from tensor_engine import SGD, derive_for
    from tensor_engine.assumptions import TABLE_WITHIN_INPUT

    def recorded(shape: tuple, lead: tuple = (), **hidden) -> Graph:
        g = Graph()
        x = g.input("x", g.dim("in"), encoding="dense")
        x.layout = ("batch", g.seq, *lead, *x.dims)
        h = g.scale(g.linear(x, g.dim("hidden", **hidden), "W_in"), Mono(), "tabled")
        g.loss(g.linear(h, g.dim("out"), "W_out"))
        h.producer.attrs["table_value"] = torch.ones(shape).tolist()
        return g
    for beyond in (lambda: _thin_attention(keys=_multiplied((1, 1, 5, 1))), lambda: recorded((1, 1, 5), base_size=6),
                   lambda: recorded((5, 1), (4,), width=1), lambda: recorded((1,) * 4, width=1),
                   lambda: _thin_attention(keys=_tabled((1,) * 5)),
                   lambda: _thin_attention(keys=_multiplied((1,) * 5))):
        with pytest.raises(DerivationError, match="tabled: its fixed table of shape .* is beyond its input W_"):
            derive_for(beyond(), SGD)
    for within in (recorded((1,) * 3, width=1), recorded((1, 1, 6), base_size=6)):
        assert TABLE_WITHIN_INPUT not in derive_for(within, SGD).stated

    def joined() -> Graph:
        """A table of the joined extent on a feature concat, whose handed-on layout places its parts' dim."""
        g = Graph()
        x, half = g.input("x", g.dim("in"), encoding="dense"), g.dim("half", base_size=4)
        both = g.concat([g.linear(x, half, "W_a"), g.linear(x, half, "W_b")], (g.dim("both", base_size=8),), "both")
        h = g.scale(both, Mono(), "tabled")
        g.loss(g.linear(h, g.dim("out"), "W_out"))
        h.producer.attrs["table_value"] = torch.ones(1, 1, 8).tolist()
        return g

    def selected(at: tuple, shape: tuple, **lead) -> Graph:
        """A table past a selection ``at`` (axis, index), whose handed-on layout has its input's position axes."""
        g = Graph()
        x = g.input("x", g.dim("in"), encoding="dense")
        x.layout = ("batch", 8, *((g.dim("lead", **lead),) if lead else ()), *x.dims)
        kept = Reshape.slice(g, x, x.dims, "kept", position_index=at)
        h = g.scale(g.scale(kept, Mono(), "past"), Mono(), "tabled")
        g.loss(g.linear(h, g.dim("out"), "W_out"))
        h.producer.attrs["table_value"] = torch.ones(shape).tolist()
        return g
    # a growing dim has no exact extent; a layout's bare number may be a size the trace saw; a layout that does not
    # place the tensor's own dims, the position axes past a slice (four kept) or a pick (of the positions, of a lead
    # dim) and a pairwise tensor's are not known: stated, not refused
    for unproved in (recorded((1, 1, 6), width=1, base_size=6), recorded((4, 1), (4,), width=1), joined(),
                     selected((1, slice(4)), (1, 4, 1)), selected((1, 0), (1, 1, 1)),
                     selected((2, 0), (1, 8, 1), base_size=3), _thin_attention(scores=_tabled((1,) * 5))):
        assert TABLE_WITHIN_INPUT in derive_for(unproved, SGD).stated
    assert TABLE_WITHIN_INPUT not in derive_for(selected((1, 0), (1,)), SGD).stated     # its trailing dim is its own


def test_a_chain_of_fixed_tables_is_checked_in_work_linear_in_its_length(monkeypatch):
    """Each table added to a chain on a tensor of no recorded layout (an attention's output) costs a derivation the
    same number of `Scale.index_map` calls: the containment check does not walk the chain again per table."""
    from tensor_engine import SGD, derive_for
    from tensor_engine.primitives.scale import Scale
    calls, index_map = [], Scale.index_map
    monkeypatch.setattr(Scale, "index_map", lambda self, op: calls.append(op) or index_map(self, op))

    def cost(tables: int) -> int:
        g = Graph(seq=Mono.of(seq=1))
        x, head = g.input("tokens", g.dim("width"), encoding="dense"), g.dim("head")
        k = g.linear(x, head, "W_k")
        scores = g.contract(g.linear(x, head, "W_q"), k, over=head, name="scores")
        t = g.attend(g.softmax(scores, "probs", mask="none"), k, "attended")
        for i in range(tables):
            t = g.scale(t, Mono(), f"tabled_{i}")
            t.producer.attrs["table_value"] = [[[1.0]]]
        g.loss(g.linear(t, g.dim("classes"), "W_out"), CROSS_ENTROPY)
        calls.clear()
        derive_for(g, SGD)
        return len(calls)
    # pins: each added table costs what the one before it did (the check re-entered per `index_map` call doubled it)
    assert cost(12) - cost(8) == cost(8) - cost(4) > 0


def test_operands_merged_along_different_axes_have_no_derived_count():
    """An op keeping its inputs' positions hands on their count only where they lie along the same executed axes
    (`index_maps._together`): else nothing is derived (no count, no axis, not the sequence's), no aligned
    position-sum claim is read and `no local concentration` is stated. The shapes: docs/findings_log.md."""
    from tensor_engine.counts import exact_scale
    seq = Mono.of(seq=1)

    def summed(how: str):
        def add(g, k):
            return g.add(k, g.linear(_laid_out(g, "other", how), g.dims["head"], "W_other"), "summed")
        return _thin_attention(keys=add)
    crossed, together, shared = summed("split"), summed("thin"), summed("shared")
    assert _executed(crossed, 5, other=(1, 1, 5, 4))["summed"] == (1, 5, 5, 4)
    assert _executed(together, 5, other=(1, 5, 1, 4))["summed"] == (1, 5, 1, 4)
    assert _executed(shared, 5, other=(5, 4))["summed"] == (1, 5, 5, 4)
    assert exact_scale(crossed, crossed.tensors["summed"]) is None
    assert exact_scale(together, together.tensors["summed"]) == seq
    assert exact_scale(shared, shared.tensors["summed"]) is None
    rows = Graph(seq=seq)
    table = rows.add(rows.input("tokens", rows.dim("width"), encoding="dense"), _laid_out(rows, "other", "shared"))
    assert exact_scale(rows, table) == seq
    _assert_credit_withheld(crossed)
    for a in (rules.Assumptions(), rules.Assumptions(gradient_scale="init", value_independence="1")):
        assert {(0, NO_LOCAL_CONCENTRATION), (1, NO_LOCAL_CONCENTRATION)} <= _stated(_op(crossed, "contract"), a)
    _assert_credit_given(together)

    def masked(g, scores):
        mask = g.input("mask", (), encoding="dense")
        mask.layout = ("batch", g.seq)
        return g.add(scores, mask, "summed")
    paired = _thin_attention(scores=masked)
    assert _executed(paired, 5, mask=(1, 5))["summed"] == (1, 5, 5, 5)
    assert exact_scale(paired, paired.tensors["scores"]) == seq
    assert exact_scale(paired, paired.tensors["summed"]) is None


@pytest.mark.parametrize("key", [("batch", 1), ("batch", ("input", "memory", 1))], ids=["literal", "unrecorded"])
def test_a_merge_of_no_derived_count_is_not_read_on_the_sequence(key):
    """A merge of no derived count is not read on the sequence: as an attend's values (its executed weights gradient T
    times the aligned reading) it is not whole, reads no aligned claim and states `no local concentration`. The
    shapes: docs/findings_log.md."""
    import torch
    from tensor_engine.counts import axis_scale, exact_scale, on_sequence
    for T in (4, 16):
        values = torch.ones(1, T, 1, dtype=torch.float64) + torch.ones(1, T, dtype=torch.float64)
        probs = torch.full((1, T, T), 1 / T, dtype=torch.float64, requires_grad=True)
        out = attend(probs, values)
        (dp,) = torch.autograd.grad(out, probs, torch.ones_like(out))
        assert values.shape == (1, T, T) and _rms(dp) == pytest.approx(T * _rms(values), rel=1e-12)
    g = Graph(seq=Mono.of(seq=1))
    width, head = g.dim("width"), g.dim("head")
    x, memory = g.input("tokens", width, encoding="dense"), g.input("memory", width, encoding="dense")
    memory.layout = (*key, width)
    q, k = g.linear(x, head, "W_q"), g.linear(x, head, "W_k")
    single = g.contract(q, g.linear(memory, head, "W_one"), over=head, name="single")
    values = g.add(single, g.input("extra", (), encoding="dense"), "values")
    g.attend(g.softmax(g.contract(q, k, over=head, name="scores"), "probs", mask="none"), values, "attended")
    assert on_sequence(g, single) and exact_scale(g, single) == g.seq
    assert not on_sequence(g, values) and exact_scale(g, values) is None and axis_scale(g, values) is None
    attend_op = _op(g, "attend")
    assert not attend_op.attrs["axes_match"] and not whole_pairs(attend_op)
    assert not _reads(attend_op, rules.Assumptions(), [X_A, X_B])[1] & ALIGNED_CLAIMS
    assert {(0, NO_LOCAL_CONCENTRATION), (1, NO_LOCAL_CONCENTRATION)} <= _stated(attend_op, rules.Assumptions())


def test_weights_merged_with_another_tensor_have_no_derived_pairs():
    """The weights' key and query axes are derived only where every tensor they are made of is a contraction's scores
    (`base.pair_scale`): merged with a mask of another layout, the attend reads no aligned claim and states `no local
    concentration` on both gradients."""
    def masked(g, weights):
        mask = g.input("mask", (), encoding="dense")
        mask.layout = ("batch", g.seq, g.seq, g.seq)
        return g.mul(weights, mask, "masked")
    graph = _thin_attention(weights=masked)
    assert _executed(graph, 5, mask=(1, 5, 5, 5))["masked"] == (1, 5, 5, 5)
    attend_op = _op(graph, "attend")
    assert not attend_op.attrs["axes_match"] and not whole_pairs(attend_op)
    assert not _reads(attend_op, rules.Assumptions(), [X_A, X_B])[1] & ALIGNED_CLAIMS
    assert {(0, NO_LOCAL_CONCENTRATION), (1, NO_LOCAL_CONCENTRATION)} <= _stated(attend_op, rules.Assumptions())


def test_a_head_dim_shrinking_along_heads_breaks_the_one_term_reading_of_the_weights_gradient():
    """Negative control of `ATTEND_BACKWARD_PROBS_ALIGNED` on the ray where H = h heads and D = w / h = h value
    coordinates per head: both operands in one head at magnitude sqrt H (whole-tensor RMS 1) give the executed weights
    gradient RMS D sqrt H against the reading D (training: the two-term rule's aligned term): short by sqrt H, exactly.
    The engine reads the two-term claim there and states `no local concentration`, which the former one-term guard
    (a count shrinking along no axis) did not."""
    import torch
    from tensor_engine.primitives.attend import attend
    sizes, ratios = [4, 8, 16, 32], []
    for H in sizes:
        D = H
        p = torch.full((1, 2, 3, H), 1 / 3, dtype=torch.float64, requires_grad=True)
        g = torch.zeros(1, 2, H, D, dtype=torch.float64)
        v = torch.zeros(1, 3, H, D, dtype=torch.float64)
        g[:, :, 0], v[:, :, 0] = H ** 0.5, H ** 0.5
        (dp,) = torch.autograd.grad(attend(p, v), p, g)
        ratios.append(_rms(dp) / (D * _rms(g) * _rms(v)))
        assert _rms(dp) == pytest.approx(D * H ** 0.5, rel=1e-12) and ratios[-1] == pytest.approx(H ** 0.5, rel=1e-12)
    assert _slope(sizes, ratios) == pytest.approx(0.5, rel=1e-12)
    a = rules.Assumptions()
    graph = _block(positions="fixed", split_heads=True)
    attend_op = _op(graph, "attend")
    probs, v = attend_op.inputs
    summed = v.size - probs.size
    assert not ONE.le(summed) and not probs.size.le(ONE)
    out, read = _reads(attend_op, a, [X_A, X_B])
    assert out[0] == mono_max(ATTEND_BACKWARD_PROBS.exponent(grad=G, count=summed, noise=X_B,
                                                             mean=X_B + _common(summed, a, "independent")))
    assert ATTEND_BACKWARD_PROBS.name in read and ATTEND_BACKWARD_PROBS_ALIGNED.name not in read
    assert (0, NO_LOCAL_CONCENTRATION) in _stated(attend_op, a)


def test_the_engine_does_not_credit_the_law_free_claim_on_the_counterexamples_shapes():
    """The graphs of the two controls (a key window of fixed width over growing positions; heads growing at a fixed
    head dim) read no `_ALIGNED` claim of the backward sums the controls break; the same blocks without the narrowing
    read them."""
    a = rules.Assumptions()
    for graph, broken, kinds in ((_block(window=2), {CONTRACT_BACKWARD_KEYS_ALIGNED, CONTRACT_BACKWARD_QUERIES_ALIGNED,
                                                       ATTEND_BACKWARD_VALUES_ALIGNED}, ("contract", "attend")),
                                 (_block(positions="fixed", grow_heads=True), {ATTEND_BACKWARD_PROBS_ALIGNED},
                                  ("attend",))):
        read = set().union(*(_reads(_op(graph, kind), a, [X_A, X_B])[1] for kind in kinds))
        assert not read & {c.name for c in broken}
    plain = set().union(*(_reads(_op(_block(positions="fixed"), kind), a, [X_A, X_B])[1]
                          for kind in ("contract", "attend")))
    assert ALIGNED_CLAIMS <= plain


def _reads(op, a, scales):
    """The backward's values and the claims it read."""
    with claims_used() as used:
        out = rules.backward(op, scales, G, None, FACTOR, a)
    return out, {c.name for c in used}


def _rows(graph, a):
    """Each backward sum of the block's contract and attend: (op, gradient index, count, how it is read aligned, whether
    the kernel sums what its rule reads, the slices its operands share)."""
    contract, attend = _op(graph, "contract"), _op(graph, "attend")
    probs, v = attend.inputs
    return ((contract, 0, contract.attrs["keys"], a.value_independence, whole_pairs(contract), contract.output.size),
            (contract, 1, contract.attrs["queries"], a.value_independence, whole_pairs(contract), contract.output.size),
            (attend, 0, v.size - probs.size, "independent", attend.attrs["axes_match"], probs.size),
            (attend, 1, attend.attrs["queries"], a.value_independence, whole_pairs(attend), probs.size))


def _no_concentration(rows, a) -> set:
    """The (op, index) whose kernel does not sum what the rule reads, or whose sum has K_eff one (a zero common part)
    without the whole-tensor guard (a count shrinking along no axis, slices not growing): what rests on
    `NO_LOCAL_CONCENTRATION`."""
    return {(op, index) for op, index, count, how, executed, slices in rows
            if not executed or _common(count, a, how) == ONE and not (ONE.le(count) and slices.le(ONE))}


def _stated(op, a) -> set:
    """The (gradient index, regime) pairs the op's backward readings rest on."""
    with regimes_read(2) as log:
        rules.backward(op, [X_A, X_B], G, None, FACTOR, a)
    return set(log)


@pytest.mark.parametrize("mask", ["causal", "none"])
@pytest.mark.parametrize("positions", ["growing", "fixed"])
@pytest.mark.parametrize("a", ASSUMPTIONS, ids=lambda a: f"{a.gradient_scale}-beta{a.value_independence}")
def test_backward_reads_only_the_aligned_claim_where_the_sum_is_aligned(a, positions, mask):
    """Where a sum's common part is zero (training, a count that does not grow, beta = 0) and, over positions, its
    pairs are whole, the rule reads the `_ALIGNED` claim alone, else the two-term claim alone: every such sum,
    unmasked or behind a causal mask (its rows' aggregate)."""
    graph = _block(positions=positions, mask=mask)
    contract, attend = _op(graph, "contract"), _op(graph, "attend")
    probs, v = attend.inputs
    whole = {contract: True, attend: True}
    assert {op: whole_pairs(op) for op in whole} == whole and attend.attrs["axes_match"]
    rows = ((contract, CONTRACT_BACKWARD_KEYS, CONTRACT_BACKWARD_KEYS_ALIGNED, contract.attrs["keys"],
             a.value_independence, True),
            (contract, CONTRACT_BACKWARD_QUERIES, CONTRACT_BACKWARD_QUERIES_ALIGNED, contract.attrs["queries"],
             a.value_independence, True),
            (attend, ATTEND_BACKWARD_PROBS, ATTEND_BACKWARD_PROBS_ALIGNED, v.size - probs.size, "independent", False),
            (attend, ATTEND_BACKWARD_VALUES, ATTEND_BACKWARD_VALUES_ALIGNED, attend.attrs["queries"],
             a.value_independence, True))
    for op, old, aligned, count, how, positional in rows:
        _, read = _reads(op, a, [X_A, X_B])
        one_term = _common(count, a, how) == ONE and (not positional or whole[op])
        assert read & {old.name, aligned.name} == ({aligned.name} if one_term else {old.name}), (old.name, count)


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
        assert set(log) == {(index, regime) for o, index, regime, count in rows if o is op and growing(count)} | {
            (index, NO_LOCAL_CONCENTRATION) for o, index in _no_concentration(_rows(graph, a), a) if o is op}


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
