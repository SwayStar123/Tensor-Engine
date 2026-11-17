"""Area Linear: the engine's linear rules compute from the claims in tensor_engine/claims/linear.py.

Per claim: (a) the claim's exponent equals what the current rule computes; (b) changing the claim's coefficient
changes the rule's output (tests marked ``needs rule integration`` fail until the rule is routed through the
claim: the rule must read ``rules.<CLAIM_NAME>``; see the integration snippets in the worker report).
"""
from fractions import Fraction

import pytest

from tensor_engine import Mono, claims, rules
from tensor_engine.claims import (ALIGNED_UPDATE_ACTION, LINEAR_BACKWARD_ADJOINT, LINEAR_BACKWARD_ALIGNED,
                                  LINEAR_BACKWARD_RANDOM, LINEAR_INDEPENDENT_INPUT, LINEAR_INIT_COHERENT,
                                  LINEAR_INIT_FORWARD, LINEAR_LOOKUP, LINEAR_LOOKUP_ROWS, LINEAR_ZERO_INIT_GROWN,
                                  SUM_OF_MEAN_PLUS_NOISE)
from tensor_engine.exponents import ONE, mono_max
from tensor_engine.graph import Graph
from tensor_engine.primitives.linear import read_fans
from tensor_engine.rulelang.vocabulary import read_share
from tensor_engine.model_zoo.models import deep_transformer, lookup_mlp, transformer
from tests.patching import patch_claim
from tests.tp_models import attention_graph

F = Fraction


def _with_terms(claim, terms):
    return claim.__class__(**{**claim.__dict__, "terms": terms})


def _linear_ops():
    """Linear ops of a small transformer with different fans (fan_in != fan_out somewhere)."""
    ops = [op for op in transformer(n_layers=1).ops if op.kind == "linear"]
    assert any(read_fans(op)[0] != read_fans(op)[1] for op in ops)
    return ops


X, G, K = Mono.of(width=F(1, 3)), Mono.of(width=F(-1, 2), depth=F(1, 5)), Mono.of(depth=-1)
SIGMA, GROWN = Mono.of(width=F(-1, 2)), Mono.of(width=F(-1), depth=F(-1, 2))


def test_backward_claims_have_no_extra_terms():
    """One term each, with the coefficients the engine's reading needs: sum of fan_out random terms (CLT: 1/2),
    coherent sum over fan_out for the aligned grown part (the update action with swapped fans)."""
    assert len(LINEAR_BACKWARD_RANDOM.terms) == 1 and len(LINEAR_BACKWARD_ALIGNED.terms) == 1
    assert LINEAR_BACKWARD_ADJOINT.terms == ()
    assert LINEAR_BACKWARD_RANDOM.coef(0, "fan_out") == SUM_OF_MEAN_PLUS_NOISE.coef(1, "size")
    assert LINEAR_BACKWARD_ALIGNED.coef(0, "fan_out") == ALIGNED_UPDATE_ACTION.coef(0, "fan_in")
    for claim, params in [(LINEAR_BACKWARD_RANDOM, ("sigma", "g", "factor")),
                          (LINEAR_BACKWARD_ALIGNED, ("grown", "g", "factor"))]:
        for name in params:
            assert claim.coef(0, name) == 1


def test_claim_exponent_equals_rule_backward_random_part():
    """rules.backward (random part): g + factor + sigma + init_gain(fan_out) is the claim's exponent."""
    for op in _linear_ops():
        _, fo = read_fans(op)
        p = rules.ParamScales(SIGMA, None)
        (got,) = rules.backward(op, [X], G, p, K, rules.Assumptions(gradient_scale="init"))
        (claim,) = LINEAR_BACKWARD_RANDOM.exponent(sigma=SIGMA, fan_out=fo, g=G, factor=K)
        assert got == claim, op.output.name


def test_claim_exponent_equals_rule_backward_aligned_part():
    """rules.backward (grown part, aligned update structure; zero init so only the grown part acts):
    g + factor + grown + update_gains(fan_out, fan_in) is the claim's exponent."""
    for op in _linear_ops():
        _, fo = read_fans(op)
        p = rules.ParamScales(None, None, GROWN)
        (got,) = rules.backward(op, [X], G, p, K, rules.Assumptions(update_alignment="aligned"))
        (claim,) = LINEAR_BACKWARD_ALIGNED.exponent(grown=GROWN, fan_out=fo, g=G, factor=K)
        assert got == claim, op.output.name


def test_backward_is_the_max_of_both_parts():
    for op in _linear_ops():
        _, fo = read_fans(op)
        p = rules.ParamScales(SIGMA, None, GROWN)
        (got,) = rules.backward(op, [X], G, p, K, rules.Assumptions())
        parts = (LINEAR_BACKWARD_RANDOM.exponent(sigma=SIGMA, fan_out=fo, g=G, factor=K)
                 + LINEAR_BACKWARD_ALIGNED.exponent(grown=GROWN, fan_out=fo, g=G, factor=K))
        assert got == mono_max(parts)


# needs rule integration
def test_backward_random_claim_drives_the_rule(monkeypatch):
    op = next(op for op in _linear_ops() if read_fans(op)[1] != Mono())
    _, fo = read_fans(op)
    p = rules.ParamScales(SIGMA, None)
    a = rules.Assumptions(gradient_scale="init")
    changed = _with_terms(LINEAR_BACKWARD_RANDOM, ((("sigma", F(1)), ("fan_out", F(1, 3)), ("g", F(1)),
                                                    ("factor", F(1))),))
    patch_claim(monkeypatch, rules, "LINEAR_BACKWARD_RANDOM", changed)
    assert rules.backward(op, [X], G, p, K, a) == [SIGMA + fo / 3 + G + K]


# needs rule integration
def test_backward_aligned_claim_drives_the_rule(monkeypatch):
    op = next(op for op in _linear_ops() if read_fans(op)[1] != Mono())
    _, fo = read_fans(op)
    p = rules.ParamScales(None, None, GROWN)
    changed = _with_terms(LINEAR_BACKWARD_ALIGNED, ((("grown", F(1)), ("fan_out", F(1, 2)), ("g", F(1)),
                                                     ("factor", F(1))),))
    patch_claim(monkeypatch, rules, "LINEAR_BACKWARD_ALIGNED", changed)
    assert rules.backward(op, [X], G, p, K, rules.Assumptions()) == [GROWN + fo / 2 + G + K]


# ---------------------------------------------------------------- zero init: the grown part (`linear_zero_init_grown`)

class _Ctx:
    """Minimal context for calling rules.forward directly (fused factor K, a given update structure)."""
    channel = "shared"

    def __init__(self, structure):
        self.assumptions = rules.Assumptions(update_alignment=structure)

    def factor(self, op):
        return K

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass

    def emit(self, *args):
        pass


STRUCTURES = ("aligned", "independent", "flat", "sign", "1/2")


def test_zero_init_forward_is_the_grown_reading():
    """rules.forward (zero init): one term grown + gain + x + factor per update gain of the layer's structure."""
    from tensor_engine.param_geometry import is_lookup_input
    for op, structure in [(op, s) for op in _linear_ops() if not is_lookup_input(op.inputs[0]) for s in STRUCTURES]:
        fi, fo = read_fans(op)       # (a one-hot input's lookup is `linear_lookup`, below)
        p = rules.ParamScales(None, None, GROWN)
        got = rules.forward(op, [X], p, _Ctx(structure))
        gains = rules.update_gains(fi, fo, structure, op.attrs.get("positions", Mono()))
        expected = [t for gain in gains for t in LINEAR_ZERO_INIT_GROWN.exponent(grown=GROWN, gain=gain, x=X, factor=K)]
        assert got == expected, (op.output.name, structure)
    assert all(LINEAR_ZERO_INIT_GROWN.coef(0, name) == 1 for name in ("grown", "gain", "x", "factor"))
    # the aligned gain is the aligned update action's fan_in reading
    assert ALIGNED_UPDATE_ACTION.coef(0, "fan_in") == 1


def test_zero_init_grown_identity_on_the_executed_linear():
    """`linear_zero_init_grown` on torch_ops.linear: W x = sum_s dW_s x (linearity); for aligned updates
    a_s x_s^T it is k sum_s a_s (x_s . x); for x_s = c_s x it is k (sum_s c_s a_s) ||x||^2."""
    import torch
    from tensor_engine.torch_ops import linear
    gen = torch.Generator().manual_seed(5)
    T, m, n, k = 4, 3, 7, 0.37
    x = torch.randn(n, generator=gen, dtype=torch.float64)
    dW = torch.randn(T, m, n, generator=gen, dtype=torch.float64)
    total = linear(x, dW.sum(0), 1, 1, k)
    assert torch.allclose(total, sum(linear(x, dW[s], 1, 1, k) for s in range(T)), rtol=1e-12)
    a = torch.randn(T, m, generator=gen, dtype=torch.float64)
    xs = torch.randn(T, n, generator=gen, dtype=torch.float64)
    W = torch.einsum("si,sj->ij", a, xs)
    assert torch.allclose(linear(x, W, 1, 1, k), k * (a * (xs @ x)[:, None]).sum(0), rtol=1e-12)
    c = torch.randn(T, generator=gen, dtype=torch.float64)
    W = torch.einsum("si,s,j->ij", a, c, x)
    assert torch.allclose(linear(x, W, 1, 1, k), k * (c[:, None] * a).sum(0) * (x @ x), rtol=1e-12)


# needs rule integration
def test_zero_init_grown_claim_drives_the_rule(monkeypatch):
    op = next(op for op in _linear_ops() if read_fans(op)[0] != Mono())
    fi, fo = read_fans(op)
    p = rules.ParamScales(None, None, GROWN)
    changed = _with_terms(LINEAR_ZERO_INIT_GROWN, ((("grown", F(1)), ("gain", F(1, 2)), ("x", F(1)),
                                                    ("factor", F(1))),))
    patch_claim(monkeypatch, rules, "LINEAR_ZERO_INIT_GROWN", changed)
    assert rules.forward(op, [X], p, _Ctx("aligned")) == [GROWN + fi / 2 + X + K]


# ---------------------------------------------------------------- init coherence under weight reuse (`linear_init_coherent`)

def test_coherent_init_reading():
    """The coherent (LLN) mean sigma + fan_in + x + factor: the CLT reading (`linear_init_forward`) plus fan_in / 2.
    It dominates the claim's two fluctuation terms (CLT noise and the sum of squares' fluctuation, both
    sigma + fan_in/2 + x + factor) whenever the fan grows, which is why the rule keeps one term."""
    assert len(LINEAR_INIT_COHERENT.terms) == 1
    for fan in (Mono.of(width=1), Mono.of(width=1, heads=F(1, 2)), Mono()):
        (coherent,) = LINEAR_INIT_COHERENT.exponent(sigma=SIGMA, fan_in=fan, x=X, factor=K)
        (independent,) = LINEAR_INIT_FORWARD.exponent(sigma=SIGMA, fan_in=fan, x=X, factor=K)
        assert coherent == SIGMA + fan + X + K == independent + fan / 2
        assert independent.le(coherent)


def test_coherent_init_identity_on_the_executed_linear():
    """`linear_init_coherent` on torch_ops.linear, Monte Carlo (Gaussian row, m4 = 3 s^4): for x_j = c W_ij + z_j with
    z independent of the row and mean zero, E[y_i] = k c n s^2 and E[y_i^2] = k^2 (c^2 (n m4 + n (n-1) s^4)
    + s^2 sum_j E z_j^2)."""
    import torch
    from tensor_engine.torch_ops import linear
    gen = torch.Generator().manual_seed(11)
    S, m, n, k, c, s, sz = 400_000, 2, 6, 0.7, 1.3, 0.8, 0.5
    W = s * torch.randn(S, m, n, generator=gen, dtype=torch.float64)
    z = sz * torch.randn(S, n, generator=gen, dtype=torch.float64)
    i = 1
    x = c * W[:, i, :] + z
    y = torch.stack([linear(x[t], W[t], 1, 1, k)[i] for t in range(0, 2000)])     # the executed op, a slice
    assert torch.allclose(y, k * (W[:2000, i, :] * x[:2000]).sum(-1), rtol=1e-12)
    y = k * (W[:, i, :] * x).sum(-1)                                              # same formula, all samples
    mean = k * c * n * s ** 2
    second = k ** 2 * (c ** 2 * (n * 3 * s ** 4 + n * (n - 1) * s ** 4) + s ** 2 * n * sz ** 2)
    assert abs(y.mean().item() - mean) < 0.01 * second ** 0.5
    assert abs((y ** 2).mean().item() / second - 1) < 0.02


class _CoherentCtx(_Ctx):
    def __init__(self, coherent):
        self.assumptions = rules.Assumptions(init_coherent=coherent)


@pytest.mark.parametrize("n", [2, 4, 7])
def test_even_reused_weight_input_does_not_certify_linear_init_forward(n):
    """For scalar input 1, x_i = w_i sum(w) is even, but the reused contraction has RMS Theta(n**(3/2))."""
    from collections import Counter
    from itertools import product
    from math import prod

    from tensor_engine import claim_readers, measurable, provenance
    from tensor_engine.assumptions import RANDOM_FORWARD_INDEPENDENCE, VANISHING_Z_DOT
    from tensor_engine.claims.core import claims_used
    from tensor_engine.solve import resolve_assumptions
    from tools import formalization_map as fm

    graph = Graph()
    one, width = graph.dim("one", base_size=1), graph.dim("width", base_size=n, width=1)
    w = graph.linear(graph.input("constant", one, encoding="dense"), width, "W")
    total = graph.feature_reduce(w, width, (), "total", "sum", (-1,), False)
    copied = graph.expand(total, (width,), "copied", new=(0,))
    x = graph.mul(w, copied, "x")
    y = graph.linear(x, one, "reread", shared=w.producer.param.name, parameter_transpose=True)
    graph.loss(y)
    for tensor in (w, total, copied, x, y):
        assert tensor.physical_layout == ("batch", graph.seq, *tensor.dims)
    reading = next(c for c in provenance.init_coherence(graph) if c.op == y.name)
    assert not reading.coherent
    resolved = resolve_assumptions(graph, rules.Assumptions())
    assert w.name in resolved.independent_draws and y.name not in resolved.independent_draws
    ctx = _CoherentCtx(())
    ctx.assumptions = resolved
    with claims_used() as used:
        rules.forward(y.producer, [X], rules.ParamScales(ONE, None), ctx)
    assert LINEAR_INDEPENDENT_INPUT in used and LINEAR_INIT_FORWARD not in used and LINEAR_INIT_COHERENT not in used

    # Independent Gaussian coordinates: expand the polynomials and integrate each monomial exactly.
    def moment(indices):
        return prod({2: 1, 4: 3, 6: 15}.get(power, 0) for power in Counter(indices).values())

    input_ms = sum(moment((0, 0, a, b)) for a, b in product(range(n), repeat=2))
    output_ms = sum(moment((a, b, c, c, d, d)) for a, b, c, d in product(range(n), repeat=4))
    assert input_ms == n + 2
    assert output_ms == n * (n + 2) * (n + 4)
    independent_ms = n * input_ms
    assert output_ms == (n + 4) * independent_ms
    facts = measurable.analyse(graph)
    assert {RANDOM_FORWARD_INDEPENDENCE, VANISHING_Z_DOT} <= set(measurable.stated(y.producer, facts))
    assert {RANDOM_FORWARD_INDEPENDENCE.name, VANISHING_Z_DOT.name} <= set(fm.conditions(LINEAR_INDEPENDENT_INPUT))
    assert fm.claim_category(LINEAR_INDEPENDENT_INPUT, "Linear", claim_readers.readers()[LINEAR_INDEPENDENT_INPUT.name],
                             total=frozenset()) == fm.CONDITIONAL


# needs rule integration
def test_coherent_init_claim_drives_the_rule(monkeypatch):
    op = next(op for op in _linear_ops() if read_fans(op)[0] != Mono())
    fi, _ = read_fans(op)
    p = rules.ParamScales(SIGMA, None, None)
    assert rules.forward(op, [X], p, _CoherentCtx(())) == [SIGMA + fi / 2 + X + K]          # CLT, as before
    assert rules.forward(op, [X], p, _CoherentCtx((op.output,))) == [SIGMA + fi + X + K]
    changed = _with_terms(LINEAR_INIT_COHERENT, ((("sigma", F(1)), ("fan_in", F(3, 4)), ("x", F(1)),
                                                  ("factor", F(1))),))
    patch_claim(monkeypatch, rules, "LINEAR_INIT_COHERENT", changed)
    assert rules.forward(op, [X], p, _CoherentCtx((op.output,))) == [SIGMA + fi * F(3, 4) + X + K]


# needs rule integration
def test_tied_head_is_derived_coherent():
    """The default is derived from the graph (provenance.init_coherence): a tied head reads its own embedding, so its
    init logits are O(1) (Tensor Programs limit: 2.27), not n^-1/2; an untied head stays CLT."""
    from tensor_engine import ADAM, derive_for
    from tensor_engine.model_zoo.models import deep_transformer
    tied = derive_for(deep_transformer(tied=True), ADAM)
    assert tied.assumptions.init_coherent == (tied.graph.tensors["unembed"],)
    assert tied.forward["unembed"] == Mono()
    untied = derive_for(deep_transformer(), ADAM)
    assert untied.assumptions.init_coherent == ()
    assert untied.forward["unembed"] == Mono.of(width=F(-1, 2))



@pytest.mark.parametrize("tied_depth", [False, True])
def test_init_forward_claim_follows_the_decided_premises(tied_depth):
    """A use whose weight is a fresh draw its input is independent of reads `linear_init_forward` (its premises
    decided); a depth-tied block reads its weights again downstream of their own outputs: `linear_independent_input`,
    the premises stated. Same exponent either way."""
    from tensor_engine import derive, measurable
    from tensor_engine.assumptions import RANDOM_FORWARD_INDEPENDENCE, VANISHING_Z_DOT
    from tensor_engine.claims.core import claims_used
    from tensor_engine.errors import DerivationError
    from tensor_engine.model_zoo.models import deep_transformer
    from tensor_engine.solve import resolve_assumptions
    graph = deep_transformer(tied_depth=tied_depth)
    a = derive(graph).assumptions
    facts = measurable.analyse(graph)
    premises, seen = {RANDOM_FORWARD_INDEPENDENCE, VANISHING_Z_DOT}, set()
    for op in graph.ops:
        if op.kind != "linear" or rules.init_coherent(op, a):
            continue
        ctx = _CoherentCtx(())
        ctx.assumptions = a
        with claims_used() as used:
            (out,) = rules.forward(op, [X], rules.ParamScales(SIGMA, None), ctx)
        decided = op.output.name in a.independent_draws
        assert (LINEAR_INIT_FORWARD in used, LINEAR_INDEPENDENT_INPUT in used) == (decided, not decided)
        assert out == LINEAR_INIT_FORWARD.exponent(sigma=SIGMA, fan_in=read_fans(op)[0], x=X, factor=K)[0]
        assert premises & set(measurable.stated(op, facts, a)) == (set() if decided else premises)
        seen.add(decided)
    assert seen == ({True, False} if tied_depth else {True})
    # the decision is the graph's: a supplied tuple must equal it (adding a use or dropping one refuses)
    resolved = resolve_assumptions(graph, rules.Assumptions(independent_draws=a.independent_draws))
    assert resolved.independent_draws == a.independent_draws
    undecided = sorted({op.output.name for op in graph.ops if op.kind == "linear"} - set(a.independent_draws))
    assert bool(undecided) is tied_depth
    for supplied in (a.independent_draws[1:], a.independent_draws + tuple(undecided[:1]))[:1 + tied_depth]:
        with pytest.raises(DerivationError, match="independent_draws"):
            resolve_assumptions(graph, rules.Assumptions(independent_draws=supplied))


def _two_layer_w2_ratio(zero_init: bool, step: bool, n: int, seeds: range = range(10)) -> tuple:
    """x -> W1 -> W2 under SGD (one step on W1 if ``step``): the derivation, and the executed ms(W2 h) over
    `linear_init_forward`'s reading k^2 s^2 n ms(h), pooled over seeds."""
    import torch
    from tensor_engine.calculus import SGD
    from tensor_engine.parameterization import parameterize
    from tensor_engine.solve import derive_for
    from tensor_engine.torch_model import GraphModel, Shape
    g = Graph()
    din, w, out = g.dim("din", width=1), g.dim("w", width=1), g.dim("out")
    h = g.linear(g.input("x", din, encoding="dense"), w, "W1", zero_init=zero_init)
    y = g.linear(h, out, "W2")
    g.loss(y)
    d = derive_for(g, SGD)
    rule = parameterize(d, SGD)
    num = den = 0.0
    for seed in seeds:
        torch.manual_seed(seed)
        m = GraphModel(g, d, rule, Shape({"din": n, "w": n, "out": 4}, {"width": 1.0}, {})).double()
        xs = torch.randn(8, 1, n, dtype=torch.float64)
        if step:
            logits = m(None, inputs={"x": xs})[0][0]
            (logits * torch.randn_like(logits)).sum().backward()
            with torch.no_grad():
                for name, p in m.named_parameters():
                    if p.grad is not None and "W1" in name:
                        p -= 0.1 * p.grad
        with torch.no_grad():
            _, rec = m(None, inputs={"x": xs}, record=True)
        k, s = m.factor(y.producer), m.weight_std(y.producer)
        num += rec["W2"][0].pow(2).mean().item()
        den += k ** 2 * s ** 2 * n * rec["W1"][0].pow(2).mean().item()
    return d, num / den


def test_zero_init_upstream_is_not_independent_of_a_downstream_weight():
    """Executed negative control: x -> W1 (zero init) -> W2 under SGD. W2's input is read at the size it grows to, built
    by backprop through W2^T, so W2 h is not the CLT product: after one step the executed ms(W2 h) exceeds
    `linear_init_forward`'s reading by a factor growing ~ N / 4. The engine must not decide W2 independent of its
    input: it reads `linear_independent_input` there and states both premises. Control: with W1 a fresh draw, W2 is
    decided and the same statistic reads 1 at init."""
    from tensor_engine.assumptions import RANDOM_FORWARD_INDEPENDENCE, VANISHING_Z_DOT
    premises = {RANDOM_FORWARD_INDEPENDENCE.name, VANISHING_Z_DOT.name}
    (d, small), (_, large) = (_two_layer_w2_ratio(True, True, n) for n in (32, 256))
    assert "W2" not in d.assumptions.independent_draws and premises <= {s.name for s in d.stated}
    assert small > 2 and large > 4 * small, (small, large)          # ~ N / 4: about 9 and 67
    for n in (32, 256):
        d, ratio = _two_layer_w2_ratio(False, False, n, range(40))
        assert "W2" in d.assumptions.independent_draws and not premises & {s.name for s in d.stated}
        assert abs(ratio - 1) < 0.3, (n, ratio)     # null over 12 disjoint 40-seed blocks: sd <= 0.06, |dev| <= 0.14


def test_evaluate_resolves_init_coherence_like_derive():
    """`solve.evaluate` with default assumptions derives init_coherent from the graph as `derive` does (one helper)."""
    from tensor_engine import ADAM, derive_for
    from tensor_engine.solve import evaluate
    from tensor_engine.model_zoo.models import deep_transformer
    d = derive_for(deep_transformer(tied=True), ADAM)
    e = evaluate(d.graph, {n: rules.ParamScales(r.sigma, r.mu) for n, r in d.params.items()}, rules.Assumptions(),
                 d.factors)
    assert e.assumptions.init_coherent == (e.graph.tensors["unembed"],)
    assert e.forward["unembed"] == d.forward["unembed"] == Mono()


@pytest.mark.parametrize(
    "build,target,explicit",
    [
        (lambda: deep_transformer(tied=True), "unembed", False),
        (lambda: attention_graph(shared_qk=True, scale_heads=False), "scores", True),
    ],
)
def test_projected_graph_retains_init_coherence(build, target, explicit):
    """Axis projection must remap structural assumptions to the cloned tensors, including caller overrides."""
    from tensor_engine import ADAM, Assumptions, derive_for
    from tensor_engine.graph import along_scale
    from tensor_engine.solve import ParamScales, _along_assumptions, evaluate

    graph = build()
    assumptions = Assumptions(init_coherent=(graph.tensors[target],)) if explicit else Assumptions()
    d = derive_for(graph, ADAM, assumptions)
    rates = {"width": F(1)}
    projected = d.graph.along(rates)
    projected_assumptions = _along_assumptions(d.assumptions, rates, d.graph, projected)
    scales = {
        name: ParamScales(
            None if result.sigma is None else along_scale(result.sigma, rates),
            None if result.mu is None else along_scale(result.mu, rates),
            None if result.grown is None else along_scale(result.grown, rates),
        )
        for name, result in d.scales.items()
    }
    factors = {name: along_scale(value, rates) for name, value in d.factors.items()}
    evaluated = evaluate(projected, scales, projected_assumptions, factors)

    assert evaluated.assumptions.init_coherent == (evaluated.graph.tensors[target],)
    assert evaluated.forward[target] == Mono()
    assert not [issue for issue in evaluated.issues if issue.startswith("violated:")]


def test_init_coherence_rejects_a_same_named_tensor_from_another_graph():
    """Identity is semantic: an output with the same display name from another graph must not select an op."""
    from tensor_engine import ADAM, Assumptions, DerivationError, derive_for

    graph = deep_transformer(tied=True)
    foreign = deep_transformer(tied=True).tensors["unembed"]
    with pytest.raises(DerivationError, match="init_coherent 'unembed'.*does not belong to this graph"):
        derive_for(graph, ADAM, Assumptions(init_coherent=(foreign,)))


def _tied_through(between, readout=lambda g, head: head):
    """An embedding, then ``between`` (g, its output) -> tensor, added to an independent branch, normed and read by its
    tied head; the loss reads ``readout`` (g, head)."""
    g = Graph()
    vocab, d, feat = g.dim("vocab"), g.dim("d_model", width=1), g.dim("feat")
    e = between(g, g.linear(g.input("tokens", vocab), d, "embed"))
    h = g.add(e, g.linear(g.input("x", feat), d, "W_x"), "h")
    g.loss(readout(g, g.linear(g.norm(h, "ln"), vocab, "unembed", shared="embed", scale=None, free_axes=("width",))))
    return g


def _small(g, e):
    return g.scale(e, Mono.of(width=F(-1, 2)), name="small")


def _attended(g, e):
    """The embedding averaged over positions by attention (its values: the embedding itself) beside itself."""
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    a = g.norm(e, "ln_e")
    scores = g.contract(g.linear(a, (heads, head_dim), "W_q"), g.linear(a, (heads, head_dim), "W_k"), over=head_dim,
                        name="scores", scale=None, free_axes=("width",))
    o = g.attend(g.softmax(scores, "probs"), g.reshape(e, (heads, head_dim), "v"), "attn")
    return g.add(e, g.reshape(o, e.dims, "merge"), "mixed")


def test_the_coherent_reading_takes_the_own_components_derived_scale():
    """An embedding scaled by n^-1/2 beside a stream of unit scale: the head's input carries its own rows at a fraction
    below one of its scale (`solve.OwnFraction`), the head's forward is the larger of the coherent and remainder
    terms, and no issue is left. (Their values are checked against the TP limit in `test_tp_reference.py`.)"""
    from tensor_engine import ADAM, derive_for
    d = derive_for(_tied_through(_small), ADAM)
    assert d.assumptions.init_coherent == (d.graph.tensors["unembed"],)
    f = d.own_fractions["unembed"]
    assert not ONE.le(f.fraction)
    assert d.forward["unembed"] == mono_max([f.coherent, f.remainder])
    assert not [i for i in d.issues if "LINEAR_INIT_COHERENT" in i]


@pytest.mark.parametrize("between", [lambda g, e: g.feature_softmax(e, e.dims[-1], name="soft"), _attended],
                         ids=["feature_softmax", "attention"])
def test_an_own_component_no_rule_derives_keeps_the_full_scale_reading_and_says_so(between):
    """The own component passes an op with no own rule (`Primitive.own_gains`; `provenance` says its output carries
    it): the head's coherent reading stays at its input's full scale, an overestimate the derivation reports."""
    from tensor_engine import ADAM, derive_for
    d = derive_for(_tied_through(between), ADAM)
    assert d.assumptions.init_coherent == (d.graph.tensors["unembed"],)
    assert "unembed" not in d.own_fractions
    assert any("LINEAR_INIT_COHERENT" in i and "with no own rule" in i for i in d.issues)


@pytest.mark.parametrize("variant", [{}, {"prefix": "m_"}, {"writes": 2}, {"final_norm": False}],
                         ids=["plain", "renamed", "two_writes", "no_final_norm"])
def test_own_rows_every_block_writes_add_over_its_depth(variant):
    """A tied embedding's token row, looked up before the stream, written by each of its L blocks: the head reads L
    aligned copies, the own scale the write's times the stream's depth (`OwnExponents.blocks`), whatever the names,
    the writes per block or the final norm."""
    from tensor_engine import ADAM, derive_for
    from tests.tp_models import tied_depth_writes
    g = tied_depth_writes(**variant)
    d = derive_for(g, ADAM)
    p, writes = variant.get("prefix", ""), variant.get("writes", 1)
    head = g.tensors[p + "head"].producer
    read = head.inputs[0].producer.inputs[0] if variant.get("final_norm", True) else head.inputs[0]
    stream = d.forward[read.name]
    own = []
    for i in range(writes):
        write = g.tensors[f"{p}r{i}"].producer
        own.append(d.forward[write.inputs[1].name] + write.factor + write.attrs["depth"])
    assert d.own_fractions[p + "head"].fraction == mono_max(own) - stream
    f = d.own_fractions[p + "head"]
    assert d.forward[p + "head"] == mono_max([f.coherent, f.remainder])
    assert not d.issues


@pytest.mark.parametrize("in_block", [True, (False, True)], ids=["copy_per_block", "before_and_in_block"])
def test_own_rows_a_per_block_copy_writes_are_not_derived(in_block):
    """Rows looked up inside the stream's block, each block's its own copy (`roles.per_block_copy`), read by a head
    outside it (one copy): not derived, the full-scale reading, reported."""
    from tensor_engine import ADAM, derive_for
    from tests.tp_models import tied_depth_writes
    d = derive_for(tied_depth_writes(writes=1 if in_block is True else 2, in_block=in_block), ADAM)
    assert "head" not in d.own_fractions
    assert any("LINEAR_INIT_COHERENT" in i and "copies of the rows from different blocks" in i for i in d.issues)


def test_a_readout_in_the_block_of_its_rows_reads_its_own_blocks_write():
    """Rows looked up and read by a tied use in the same block: every block holds its own copy, so the use reads its
    block's one write (`OwnExponents.fresh`), not the stream's depth of them."""
    from tensor_engine import ADAM, derive_for
    g = Graph()
    vocab, d, feat = g.dim("vocab"), g.dim("d", width=1), g.dim("feat")
    s = g.stream(g.linear(g.input("x", feat), d, "U"), "st", depth=Mono.of(depth=1))
    s = g.residual(s, g.linear(g.input("tokens", vocab), d, "E"), "r0", scale=Mono())
    t = g.linear(g.norm(s, "ln", gain=False), vocab, "T", shared="E", scale=None)
    s = g.residual(s, g.linear(t, d, "B"), "r1", scale=Mono())
    g.loss(g.linear(g.norm(s, "ln_f", gain=False), vocab, "head"))
    d = derive_for(g, ADAM)
    assert d.own_fractions["T"].fraction == d.forward["E"] - d.forward["r0"]
    assert not d.issues


@pytest.mark.parametrize("in_block", [False, True], ids=["same_rows", "copy_per_block"])
def test_a_depth_fold_on_an_inexact_path_is_noted(in_block):
    """A write whose own coefficient is an exponent reading (an activation at its slope at 0): summed aligned over the
    stream's depth where every block writes the same rows (looked up before the stream, read by a head after it), the
    derivation notes it rests on that; read once where each block writes its copy (read in the same block), not."""
    from tensor_engine import ADAM, derive_for
    g = Graph()
    vocab, d, feat = g.dim("vocab"), g.dim("d", width=1), g.dim("feat")
    tokens = g.input("tokens", vocab)
    rows = None if in_block else g.linear(tokens, d, "E")
    s = g.stream(g.linear(g.input("x", feat), d, "U"), "st", depth=Mono.of(depth=1))
    s = g.residual(s, g.act(g.linear(tokens, d, "E") if in_block else rows, "tanh", name="a"), "r0", scale=Mono())
    if in_block:
        s = g.residual(s, g.linear(g.linear(g.norm(s, "ln", gain=False), vocab, "T", shared="E", scale=None), d, "B"),
                       "r1", scale=Mono())
    g.loss(g.linear(g.norm(s, "ln_f", gain=False), vocab, "T" if not in_block else "head",
                    **({} if in_block else {"shared": "E", "scale": None})))
    inexact = derive_for(g, ADAM).own_fractions["T"].inexact
    assert any(why.startswith("act a:") for why in inexact)
    assert any("aligned over depth" in why for why in inexact) != in_block


def _repeated_rows(write):
    """Rows looked up before a unit-scale stream, every block writing ``write(g, rows, stream)``, read by the tied
    head after a final norm."""
    from tensor_engine import ADAM, derive_for
    g = Graph()
    vocab, d, feat = g.dim("vocab"), g.dim("d", width=1), g.dim("feat")
    rows = g.linear(g.input("tokens", vocab), d, "embed")
    s = g.stream(g.linear(g.input("x", feat), d, "U"), "st", depth=Mono.of(depth=1))
    s = g.residual(s, write(g, rows, s), "r", scale=Mono())
    g.loss(g.linear(g.norm(s, "ln_f", gain=False), vocab, "head", shared="embed", scale=None))
    return derive_for(g, ADAM)


def test_rows_every_block_repeats_beside_a_per_block_part_add_coherently():
    """w = E[token] + W norm(stream): the rows are the same in every block, the rest mean zero, so the L writes hold
    L E[token] (claims.SUM_OF_MEAN_PLUS_NOISE): their coherent sum is held within the stream and attains it; the head's
    own fraction stays within its input."""
    d = _repeated_rows(lambda g, rows, s: g.add(rows, g.linear(g.norm(s, "ln", gain=False), rows.dims[-1], "W"), "w"))
    depth = d.graph.tensors["r"].producer.attrs["depth"]
    assert d.forward["embed"] + depth == d.forward["st"] == d.forward["r"]
    assert d.own_fractions["head"].fraction.le(ONE)
    assert not d.issues and not d.unsound


def test_a_forward_reading_repeated_rows_as_a_clt_sum_is_a_violation(monkeypatch):
    """The detector fires: with the writes' identical part unread (`roles.write_means` patched to find none: the whole
    write read as a CLT sum), the forward reads the stream below the own component the blocks repeat, and the
    derivation says so (a violation: the path is attained)."""
    from tensor_engine import roles
    monkeypatch.setattr(roles, "write_means", lambda graph, op, buffers_differ=False: None)
    d = _repeated_rows(lambda g, rows, s: g.add(rows, g.linear(g.norm(s, "ln", gain=False), rows.dims[-1], "W"), "w"))
    assert not d.own_fractions["head"].fraction.le(ONE)
    assert any(i.startswith("violated: head's input's own component") for i in d.issues)
    assert d.unsound[("forward", "head")]


def _gated_writes(gate, init=None):
    """Rows looked up before a unit-scale stream, written in every block through ``gate`` (g, rows) -> tensor beside
    W norm(stream), read by the tied head after a final norm; ``init``: pinned inits."""
    from tensor_engine import ADAM, derive_for
    g = Graph()
    vocab, d, feat = g.dim("vocab"), g.dim("d", width=1), g.dim("feat")
    rows = g.linear(g.input("tokens", vocab), d, "embed")
    s = g.stream(g.linear(g.input("x", feat), d, "U"), "st", depth=Mono.of(depth=1))
    s = g.residual(s, g.add(gate(g, rows), g.linear(g.norm(s, "ln", gain=False), d, "W"), "w"), "r", scale=Mono())
    g.loss(g.linear(g.norm(s, "ln_f", gain=False), vocab, "head", shared="embed", scale=None))
    return derive_for(g, ADAM, init=init or {})


def _scalar_gate(g, rows):
    """A scalar per-block random gate: a block's linear map of an independent input onto one coordinate."""
    one = g.dim("one")
    gx = g.expand(g.linear(g.input("z", g.dims["feat"]), one, "Wg"), rows.dims, "gx", new=())
    return g.mul(rows, gx, name="gated")


def _random_gain(g, rows):
    g.init_laws["gate"] = "normal"
    return g.gain(rows, "gated", dims=(), param_name="gate")


def _pretrained_gain(g, rows):
    out = g.gain(rows, "gated", dims=(), param_name="gate")
    g.freeze("gate", pretrained=True)
    return out


@pytest.mark.parametrize("gate, init, coherent", [
    (lambda g, rows: rows, None, True),
    (lambda g, rows: g.bias(rows, "gated", zero_init=False), None, True),     # adds, the rows' coefficient untouched
    (lambda g, rows: g.gain(rows, "gated", dims=(), param_name="gate"), {"gate": Mono()}, True),     # ones
    (_random_gain, {"gate": Mono()}, False),
    (_pretrained_gain, {"gate": Mono()}, True),
    (_scalar_gate, {"Wg": Mono()}, False)],
    ids=["plain", "random_bias", "constant_gain", "random_gain", "pretrained_gain", "random_scalar_gate"])
def test_gated_rows_add_coherently_unless_the_gate_is_mean_zero(gate, init, coherent):
    """Rows written in every block through a gate beside W norm(stream): through a constant or additive gate their L
    writes add coherently (L); through a per-block sign-symmetric draw they are mean zero, a CLT sum (sqrt L), in the
    stream's forward and in the head's own component alike; through a pretrained per-block gain (a mean not known)
    coherently, the upper bound, stated. Each sum is held within the stream and attains it."""
    d = _gated_writes(gate, init)
    depth = d.graph.tensors["r"].producer.attrs["depth"]
    assert d.forward["embed"] + (depth if coherent else rules.init_gain(depth)) == d.forward["r"]
    assert d.own_fractions["head"].fraction.le(ONE) and not d.issues
    stated = next((s.statement for s in d.stated if s.name == "writes mean zero over depth"), "")
    assert ("gate, whose value differs per block" in stated) == (gate is _pretrained_gain)


def test_an_underived_own_component_whose_derived_part_exceeds_the_input_is_a_violation(monkeypatch):
    """The over-unit write (the writes' identical part unread, as in
    `test_a_forward_reading_repeated_rows_as_a_clt_sum_is_a_violation`) beside a per-block copy of the rows: not derived,
    but the part every block writes already exceeds the head's input, so the full-scale reading is no upper bound: a
    violation, not an overestimate."""
    from tensor_engine import ADAM, derive_for, roles
    monkeypatch.setattr(roles, "write_means", lambda graph, op, buffers_differ=False: None)
    g = Graph()
    vocab, d, feat = g.dim("vocab"), g.dim("d", width=1), g.dim("feat")
    tokens = g.input("tokens", vocab)
    rows = g.linear(tokens, d, "embed")
    s = g.stream(g.linear(g.input("x", feat), d, "U"), "st", depth=Mono.of(depth=1))
    s = g.residual(s, g.add(rows, g.linear(g.norm(s, "ln", gain=False), d, "W"), "w"), "r", scale=Mono())
    s = g.residual(s, g.linear(tokens, d, "embed1", shared="embed"), "r1", scale=Mono())
    g.loss(g.linear(g.norm(s, "ln_f", gain=False), vocab, "head", shared="embed", scale=None))
    d = derive_for(g, ADAM)
    assert "head" not in d.own_fractions
    assert any(i.startswith("violated: head's input's own component") for i in d.issues)
    assert not any("overestimates" in i for i in d.issues)
    assert d.unsound[("forward", "head")]


def test_an_untied_head_beside_depth_written_embeddings_reads_no_own_rows():
    from tensor_engine import ADAM, derive_for
    from tests.tp_models import tied_depth_writes
    for final_norm in (True, False):
        assert not derive_for(tied_depth_writes(final_norm=final_norm, tied=False), ADAM).own_fractions


def test_an_undiluted_tied_head_reads_its_own_rows_at_full_scale():
    """The tied transformer's head reads its embedding's own rows at its input's full scale: the coherent term alone."""
    from tensor_engine import ADAM, derive_for
    d = derive_for(deep_transformer(tied=True), ADAM)
    f = d.own_fractions["unembed"]
    assert f.fraction == ONE and d.forward["unembed"] == f.coherent and f.remainder.le(f.coherent)
    assert not [i for i in d.issues if "LINEAR_INIT_COHERENT" in i]
    assert not derive_for(deep_transformer(tied=False), ADAM).own_fractions


def test_a_split_readout_divided_by_a_later_op_derives():
    """The own fraction's terms read tensors upstream of the head's input; their attainment is read where a later op
    divides by the head."""
    from tensor_engine import ADAM, derive_for
    d = derive_for(_tied_through(_small, lambda g, head: g.norm(head, "z", gain=False)), ADAM)
    assert not ONE.le(d.own_fractions["unembed"].fraction)


def _residual_branch(scale):
    return lambda g, head: g.residual(g.stream(g.input("u", head.dims[-1]), "st", depth=Mono.of(depth=1)), head, "r",
                                      scale=scale)


@pytest.mark.parametrize("axis, power", [("depth", -1), ("width", F(-1, 2))])
def test_a_split_readout_under_an_imposed_scale_is_unit_along_it(axis, power):
    """A tied head as a residual branch under a fixed multiplier: the branch is unit along the multiplier's axis, its
    own-row term's divisor kept at its upper-bound variable (a lower bound of the term; a min, not its alternatives)."""
    from tensor_engine import ADAM, derive_for
    d = derive_for(_tied_through(_small, _residual_branch(Mono.of(**{axis: power}))), ADAM)
    assert "unembed" in d.own_fractions
    assert d.forward["unembed"].get(axis) == 0


def test_an_imposed_scale_a_depth_sum_exceeds_is_refused():
    """The branch reads no stream, so its L copies add coherently: at L^-1/2 a unit branch outgrows the stream."""
    from tensor_engine import ADAM, DerivationError, derive_for
    with pytest.raises(DerivationError, match="imposed scale cannot be honoured"):
        derive_for(_tied_through(_small, _residual_branch(Mono.of(depth=F(-1, 2)))), ADAM)


def test_an_own_component_no_path_carries_is_reported():
    """An untied head a user reads as coherent at init: no op path carries its weight's rows to its input."""
    from tensor_engine import ADAM, Assumptions, derive_for
    g = transformer()
    d = derive_for(g, ADAM, Assumptions(init_coherent=(g.tensors["unembed"],)))
    assert "unembed" not in d.own_fractions
    assert any("LINEAR_INIT_COHERENT" in i and "no op path carries it" in i for i in d.issues)


@pytest.mark.parametrize("desiderata", [None, ()], ids=["default", "stability"])
def test_a_unit_tied_head_is_unit_through_one_of_its_terms(desiderata):
    """A required-unit tied head: its forward is a max of the own fraction's terms, one of which is unit (a case
    split); the undiluted transformer's and Gemma's shape's both derive unit."""
    from tensor_engine import ADAM, Assumptions, derive_for
    from tests.tp_models import diluted_tied_head
    for g, head in ((deep_transformer(tied=True), "unembed"), (diluted_tied_head(), "head")):
        g.require_unit(g.tensors[head])
        d = derive_for(g, ADAM) if desiderata is None else derive_for(g, ADAM, Assumptions(desiderata=desiderata))
        assert d.forward[head] == ONE and head in d.own_fractions
        assert not [i for i in d.issues if i.startswith("violated:")]


def test_grown_rank_one_steps_on_the_executed_linear():
    """`linear_zero_init_grown` (round 3): T batch-1 sign steps dW_s = sign(a_s x_s^T) = sign(a_s) sign(x_s)^T through
    torch_ops.linear: W x = sum_s c_s u_s with c_s = k <v_s, x>; ||W x||^2 = sum_st c_s c_t <u_s, u_t> <=
    (sum_s |c_s| ||u_s||)^2; aligned history (same u) attains the bound (T times one step), an orthogonal (Hadamard)
    history gives sum_s c_s^2 ||u_s||^2 (sqrt(T) times); the same input direction makes W one sign update A sign(x)^T
    with <sign x, x> = ||x||_1."""
    import math
    import torch
    from tensor_engine.torch_ops import linear
    gen = torch.Generator().manual_seed(31)
    m, n, T, k = 8, 6, 8, 0.7
    x = torch.randn(n, generator=gen, dtype=torch.float64)

    def act(W):
        return linear(x, W, 1, 1, k)

    a = torch.randn(T, m, generator=gen, dtype=torch.float64)
    xs = torch.randn(T, n, generator=gen, dtype=torch.float64)
    steps = [torch.sign(torch.outer(a[s], xs[s])) for s in range(T)]
    u, v = torch.sign(a), torch.sign(xs)
    for s in range(T):
        assert torch.equal(steps[s], torch.outer(u[s], v[s]))          # a sign step of a rank-one gradient is rank one
    W = sum(steps)
    c = k * (v @ x)
    y = act(W)
    assert torch.allclose(y, (c[:, None] * u).sum(0), atol=1e-12)
    gram = u @ u.T
    assert math.isclose(y.pow(2).sum().item(), (c[:, None] * c[None, :] * gram).sum().item(), rel_tol=1e-12)
    bound = (c.abs() * u.norm(dim=1)).sum().item() ** 2
    assert y.pow(2).sum().item() <= bound * (1 + 1e-12)
    # aligned history: the same u every step, the same input: T times one step, the bound attained
    W_al = sum(torch.outer(u[0], torch.sign(x)) for _ in range(T))
    y_al = act(W_al)
    one = act(torch.outer(u[0], torch.sign(x)))
    assert torch.allclose(y_al, T * one, atol=1e-12)
    assert math.isclose(y_al.pow(2).sum().item(), (T * k * x.abs().sum().item()) ** 2 * u[0].pow(2).sum().item(),
                        rel_tol=1e-12)                       # <sign x, x> = ||x||_1
    # incoherent history: Hadamard rows (orthogonal +-1 vectors): sqrt(T) times one step
    H = torch.tensor([[1.0]], dtype=torch.float64)
    while H.shape[0] < m:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    W_inc = sum(torch.outer(H[s], torch.sign(x)) for s in range(T))
    y_inc = act(W_inc)
    assert math.isclose(y_inc.pow(2).sum().item(), T * (k * x.abs().sum().item()) ** 2 * m, rel_tol=1e-12)
    assert math.isclose(y_inc.pow(2).sum().item(), y_al.pow(2).sum().item() / T, rel_tol=1e-12)
    # same input direction: W = (sum_s u_s) v^T
    W_dir = sum(torch.outer(u[s], torch.sign(x)) for s in range(T))
    assert torch.allclose(act(W_dir), k * u.sum(0) * x.abs().sum(), atol=1e-12)


# ---------------------------------------------------------------- one-hot inputs: a column lookup (`linear_lookup`)

def _lookup_op(**kwargs):
    graph = lookup_mlp(**kwargs)
    return graph, next(op for op in graph.ops if op.kind == "linear" and op.param.name == "embed")


def test_lookup_reading_is_one_term():
    """The claim's constant is the exponent of the number of nonzero terms (one: 0), and the dense reading of
    `linear_init_forward` at that fan-in with the input's nonzero entries O(1) equals the dense reading at the full
    fan-in with the one-hot input's RMS (x = -fan_in/2): sigma + factor either way."""
    assert LINEAR_LOOKUP.terms == () and LINEAR_LOOKUP.value("fan_in") == 0
    for fan in (Mono(), Mono.of(width=1), Mono.of(width=1, heads=F(1, 2))):
        (one_term,) = LINEAR_INIT_FORWARD.exponent(sigma=SIGMA, fan_in=fan * LINEAR_LOOKUP.value("fan_in"), x=Mono(),
                                                   factor=K)
        (dense,) = LINEAR_INIT_FORWARD.exponent(sigma=SIGMA, fan_in=fan, x=-fan / 2, factor=K)
        assert one_term == dense == SIGMA + K


def test_lookup_identity_on_the_executed_linear():
    """`linear_lookup` on torch_ops.linear with the executor's one-hot encoding (`torch_ops.ENCODINGS`), float64: the output
    is k times one column of W (also for W + dW), a rank-one update built from the input acts with gain 1, a sign
    update of a rank-one gradient is column-sparse and acts as sign(a), and the input's mean square is 1/V."""
    import torch
    from tensor_engine.torch_ops import ENCODINGS, linear
    gen = torch.Generator().manual_seed(3)
    m, n, k = 5, 11, 0.37
    W, dW, a = (torch.randn(*shape, generator=gen, dtype=torch.float64) for shape in ((m, n), (m, n), (m,)))
    for J in (0, 4, n - 1):
        x = ENCODINGS["one_hot"].build(torch.tensor([J]), n).to(torch.float64)[0]
        assert torch.equal(linear(x, W, 1, 1, k), k * W[:, J])
        assert torch.allclose(linear(x, W + dW, 1, 1, k), k * (W + dW)[:, J], rtol=1e-12)
        assert torch.allclose(linear(x, torch.outer(a, x), 1, 1, k), k * a, rtol=1e-12)
        sign = torch.sign(torch.outer(a, x))
        assert (sign[:, torch.arange(n) != J] == 0).all()
        assert torch.equal(linear(x, sign, 1, 1, k), k * torch.sign(a))
        assert x.pow(2).sum() == 1 and x.pow(2).mean().item() == pytest.approx(1 / n)



@pytest.mark.parametrize("ids,injective", [((2, 7, 2, 0, 2, 7, 4), False), ((5, 0, 8, 3, 6), True)])
def test_lookup_rows_identity_on_the_executed_vjp(ids, injective):
    """`linear_lookup_rows` on torch autograd of torch_ops.linear, float64: under the mean loss over U uses, row t's
    gradient is k (sum of the holding uses' output gradients) / U, unread rows are exact zeros, ms(row t) <= (c_t /
    U)^2 k^2 max_u ms(g_u), the counts sum to U, a read row's share is >= 1/U, and injective ids (a position index)
    give share <= 1/U."""
    import torch
    from tensor_engine.torch_ops import ENCODINGS, linear
    gen = torch.Generator().manual_seed(5)
    m, V, k = 6, 9, 0.41
    ids = torch.tensor(ids)
    U = len(ids)
    x = ENCODINGS["one_hot"].build(ids, V).to(torch.float64)
    W = torch.randn(m, V, generator=gen, dtype=torch.float64, requires_grad=True)
    g = torch.randn(U, m, generator=gen, dtype=torch.float64)
    (linear(x, W, 1, 1, k) * g).sum(-1).mean().backward()
    counts = torch.bincount(ids, minlength=V)
    assert counts.sum() == U
    bound = g.pow(2).mean(-1).max()
    for t in range(V):
        expected = k * g[ids == t].sum(0) / U
        assert torch.allclose(W.grad[:, t], expected, rtol=1e-12, atol=0)
        assert W.grad[:, t].pow(2).mean() <= (counts[t] / U) ** 2 * k ** 2 * bound
        assert (counts[t] == 0) == bool((W.grad[:, t] == 0).all())
        if counts[t] > 0:
            assert 1 / U <= counts[t] / U <= 1
        if injective:
            assert counts[t] / U <= 1 / U


def _lookup_with_uses(uses):
    g = Graph()
    x = g.linear(g.input("tokens", g.dim("vocab", width=1)), g.dim("hidden", width=1), "embed", uses=uses)
    g.loss(g.linear(x, g.dim("out"), "W_out"))
    return next(op for op in g.ops if op.param is not None and op.param.name == "embed")


def test_lookup_rows_claim_drives_read_share(monkeypatch):
    """`read_share` is the claim's reading: max(1 / vocab, 1 / uses) of one use's gradient, and a changed claim
    changes it."""
    _, op = _lookup_op(vocab_grows=True)
    assert read_share(op) == Mono()             # one use per example: the one-use floor dominates a growing vocab
    assert read_share(_lookup_with_uses(Mono.of(width=F(1, 2)))) == Mono.of(width=F(-1, 2))   # -uses beats -vocab
    assert read_share(_lookup_with_uses(Mono.of(width=2))) == Mono.of(width=-1)               # -vocab beats -uses
    changed = LINEAR_LOOKUP_ROWS.__class__(**{**LINEAR_LOOKUP_ROWS.__dict__, "terms": ((("share", F(1, 2)),),),
                                              "counts": (), "terms_kind": None})
    patch_claim(monkeypatch, claims, "LINEAR_LOOKUP_ROWS", changed)
    assert read_share(op) == -op.inputs[0].size / 2


def test_lookup_rule_is_the_entry_for_every_structure():
    """rules.forward / rules.delta of a one-hot input's linear: the selected entry's scale (sigma; mu; zero init: grown)
    plus the factor, one term, whatever the update structure and whether or not the one-hot dim grows; a dense input
    of the same fans still sums over its fan-in."""
    for grows in (True, False):
        _, op = _lookup_op(vocab_grows=grows)
        for structure in STRUCTURES:
            ctx = _Ctx(structure)
            assert rules.forward(op, [Mono()], rules.ParamScales(SIGMA, None), ctx) == [SIGMA + K]
            assert rules.forward(op, [Mono()], rules.ParamScales(None, None, GROWN), ctx) == [GROWN + K]
            assert rules.delta(op, [Mono()], [None], rules.ParamScales(SIGMA, GROWN), ctx) == [GROWN + K]
            assert rules.delta(op, [Mono()], [None], rules.ParamScales(SIGMA, None), ctx) == []   # frozen: no step
    dense = next(op for op in _linear_ops() if read_fans(op)[0] != Mono())
    fi, _ = read_fans(dense)
    assert rules.forward(dense, [X], rules.ParamScales(SIGMA, None), _Ctx("aligned")) == [SIGMA + fi / 2 + X + K]


# needs rule integration
def test_lookup_claim_drives_the_rule(monkeypatch):
    _, op = _lookup_op()
    fi = op.param.fan_in          # the stored fan-in, which the lookup reads as 1
    assert fi == Mono.of(width=1)
    changed = LINEAR_LOOKUP.__class__(**{**LINEAR_LOOKUP.__dict__, "constants": (("fan_in", F(1, 3)),)})
    patch_claim(monkeypatch, claims, "LINEAR_LOOKUP", changed)
    assert rules.forward(op, [Mono()], rules.ParamScales(SIGMA, None), _Ctx("aligned")) == [SIGMA + fi / 6 + K]
    assert rules.delta(op, [Mono()], [None], rules.ParamScales(SIGMA, GROWN), _Ctx("aligned")) == [GROWN + fi / 3 + K]


@pytest.mark.parametrize("override,coherent", [(None, True), ("explicit", True), ((), False)])
def test_pretraining_deepcopy_retains_init_coherence(monkeypatch, override, coherent):
    from tensor_engine import ADAM, Assumptions, derive_for
    from tensor_engine import solve

    graph = deep_transformer(tied=True)
    graph.freeze("embed", pretrained=True)
    outputs = (graph.tensors["unembed"],) if override == "explicit" else override
    captured = []
    original = solve.derive

    def capture(pre, *args, **kwargs):
        result = original(pre, *args, **kwargs)
        if pre is not graph:
            captured.append(result)
        return result

    monkeypatch.setattr(solve, "derive", capture)
    result = derive_for(graph, ADAM, Assumptions(init_coherent=outputs))
    assert "embed" in result.pretraining
    assert len(captured) == 1
    pre = captured[0]
    op = pre.graph.tensors["unembed"].producer
    assert op.output is not graph.tensors["unembed"]
    assert rules.init_coherent(op, pre.assumptions) is coherent
    assert pre.forward["unembed"] == (Mono() if coherent else Mono.of(width=F(-1, 2)))


class _ChannelCtx(_Ctx):
    """`_Ctx` in a given channel, recording the terms a rule emits to other channels."""

    def __init__(self, assumptions, channel):
        self.assumptions, self.channel, self.emitted = assumptions, channel, []

    def emit(self, channel, term):
        self.emitted.append((rules.Channel(channel).value, term))


def test_change_channels_split_coherent_and_own_parts():
    """A use carrying a route's selection: a sign update's coherent action (claims.SIGN_UPDATE_COHERENCE term 0) stays
    in "shared"; W's random part on a change: the part built through W^T (claims.PROPAGATION_SPLIT term 0) to "shared",
    the CLT action on the rest (term 1) to "local", from either channel; a grown map's coherent action to "shared" from
    either channel; the update's and grown map's fluctuations (term 1) to "local" on a member-private input, else to
    "shared" (correlated across the members through shared positions). Any other use keeps the whole update and grown
    action in its channel and sends the whole random part to "local"."""
    from tensor_engine.assumptions import Assumptions, Propagation
    from tensor_engine.primitives.linear import POSITIONS
    from tensor_engine.primitives.route import moe_block
    from tensor_engine.rulelang import semantics
    op = next(o for o in moe_block().ops if o.output.name == "W_down")
    assert "support_over" in op.attrs and op.attrs["private_input"]       # glu: silu(W_gate x) * W_up x per member
    (fi, fo), P = read_fans(op), semantics.quantity(POSITIONS, op)
    mu, dx, share = Mono.of(width=-1), Mono.of(depth=-1), Mono.of(width=F(-1, 4))
    a = Assumptions(update_alignment="sign", propagation=Propagation(shares=((op.output.name, share),)))
    update = [mu + fi - P / 2 + K + X, mu + fi / 2 + K + X]
    built, clt = SIGMA + fi - fo / 2 + share + dx + K, SIGMA + fi / 2 + dx + K
    grown = [GROWN + fi - P / 2 + K + dx, GROWN + fi / 2 + K + dx]
    shared = _ChannelCtx(a, "shared")
    assert rules.delta(op, [X], [dx], rules.ParamScales(SIGMA, mu, GROWN), shared) == [update[0], built, grown[0]]
    assert shared.emitted == [("local", clt), ("local", update[1]), ("local", grown[1])]
    local = _ChannelCtx(a, "local")
    assert rules.delta(op, [X], [dx], rules.ParamScales(SIGMA, None, GROWN), local) == [clt, grown[1]]
    assert local.emitted == [("shared", built), ("shared", grown[0])]
    # a member-shared input: the fluctuations stay with the coherent parts
    op.attrs["private_input"] = False
    shared = _ChannelCtx(a, "shared")
    assert rules.delta(op, [X], [dx], rules.ParamScales(SIGMA, mu, GROWN), shared) == [update[0], built, grown[0],
                                                                                         update[1], grown[1]]
    assert shared.emitted == [("local", clt)]
    local = _ChannelCtx(a, "local")
    assert rules.delta(op, [X], [dx], rules.ParamScales(SIGMA, None, GROWN), local) == [clt]
    assert local.emitted == [("shared", built), ("shared", grown[0]), ("shared", grown[1])]
    op.attrs["private_input"] = True
    # inherited changes keep the whole random part together (`rules.acting_routes`)
    prop = _ChannelCtx(a, "prop")
    assert rules.delta(op, [X], [dx], rules.ParamScales(SIGMA, None, GROWN), prop) == [mono_max([built, clt])]
    assert prop.emitted == [("prop_grown", GROWN + g + K + dx) for g in rules.update_gains(fi, fo, "sign", P)]
    plain = next(o for o in moe_block().ops if o.output.name == "W_shared_down")
    assert "support_over" not in plain.attrs
    (fi, fo), P = read_fans(plain), semantics.quantity(POSITIONS, plain)
    a = Assumptions(update_alignment="sign", propagation=Propagation(shares=((plain.output.name, share),)))
    gains = rules.update_gains(fi, fo, "sign", P)
    shared = _ChannelCtx(a, "shared")
    kept = rules.delta(plain, [X], [dx], rules.ParamScales(SIGMA, mu, GROWN), shared)
    assert kept == [mu + g + K + X for g in gains] + [GROWN + g + K + dx for g in gains]
    assert shared.emitted == [("local", SIGMA + rules.propagation_gain(fi, fo, share) + dx + K)]


def test_gain_parts_are_validated():
    """An unknown part raises, as the Lean model throws."""
    n = Mono.of(width=1)
    with pytest.raises(ValueError, match="unknown update gain part"):
        rules.update_gains(n, n, "sign", Mono(), None, "fluctuation")
    with pytest.raises(ValueError, match="unknown propagation gain part"):
        rules.propagation_gain(n, n, None, "random")
