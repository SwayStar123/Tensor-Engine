"""Gauge directions (`rescaling.gauges`, lint kind "gauge"): rescalings of parameters the loss is exactly invariant to,
which nothing restores, and the per-primitive rules (`Primitive.rescaling`) they are derived from, checked on the
executed ops.

Not fitted to the examples: the analysis knows only each primitive's rule (degrees and ties) and sweeps any graph the
same way; each firing graph below has a silent twin differing by one op or the optimizer's manifold, and every rule is
checked numerically on every executed op of every primitive (`test_rules_hold_on_the_executed_ops`)."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import math
from dataclasses import replace

import pytest
import torch

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, lint, linting, parameterize, trace
from tensor_engine.assumptions import NORM_EPS_NEGLIGIBLE
from tensor_engine.exponents import ONE
from tensor_engine.calculus import Sphere
from tensor_engine.frontend import ParameterMap
from tensor_engine.geometry import HYPERP
from tensor_engine.norm_ball import NormBall
from tensor_engine.primitives import PRIMITIVES, of
from tensor_engine.primitives.base import PARAM, Primitive, slots
from tensor_engine.rescaling import STREAM, Rescalings, gauges as directions, kernel
from tests.test_liveness import GRAPHS, generic_model

pytestmark = pytest.mark.usefixtures("one_thread")

NEGLIGIBLE_EPS = 1e-30          # far below every normalised moment of the liveness graphs
EPS = f" (resting on: {NORM_EPS_NEGLIGIBLE.name})"
MOVES = linting.SCOPES[STREAM]       # the stream direction's note


def gauges(graph, optimizer=ADAM, **kwargs):
    return [f for f in lint(graph, optimizer, **kwargs) if f.kind == "gauge"]


def readout(read: str = "norm"):
    """x -> W_in -> a norm (or an activation) -> W_out."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in")
    h = g.norm(h, "n", gain=False) if read == "norm" else g.act(h, read)
    g.loss(g.linear(h, g.dim("out"), "W_out"))
    return g


def attention(query: str = "identity", bias: str | None = None, scale: Mono | None = None):
    """Single-head attention on a dense input; ``query``: the activation on the queries; ``bias``: "q" or "k", a bias on
    the queries or the keys; ``scale``: the scores' multiplier (None: derived); the readout starts at zero."""
    g = Graph()
    d, hd = g.dim("d", width=1), g.dim("hd", width=1)
    h = g.input("x", d, encoding="dense")
    q, k = g.act(g.linear(h, hd, "W_q"), query), g.linear(h, hd, "W_k")
    q, k = (g.bias(x, f"b_{name}") if bias == name else x for x, name in ((q, "q"), (k, "k")))
    probs = g.softmax(g.contract(q, k, over=hd, name="scores", scale=scale), "probs")
    g.loss(g.linear(g.attend(probs, g.linear(h, d, "W_v"), "att"), g.dim("out"), "W_out", zero_init=True))
    return g


PRENORM = ("W_emb", "W_up", "W_down", "W_head")


def prenorm(read: str = "norm", normalized: bool = False, act: str = "gelu", names: tuple = PRENORM):
    """A pre-norm residual stack (an MLP block with ``act``); ``read``: how the head reads the stream (a norm or an
    activation); ``normalized``: an nGPT residual; ``names``: the parameters', in `PRENORM`'s order."""
    emb, up, down, head = names
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    s = g.stream(g.linear(g.input("tokens", vocab), d, emb), "stream", Mono.of(depth=1))
    branch = g.linear(g.act(g.linear(g.norm(s, "ln", gain=False), g.dim("ff", width=1), up), act), d, down)
    s = g.residual(s, branch, "res", normalized="step" if normalized else None)
    g.loss(g.linear(g.norm(s, "ln_f", gain=False) if read == "norm" else g.act(s, read), vocab, head))
    return g


def test_weight_read_through_a_norm():
    """A weight read only through a norm: its scale is a gauge (resting on a negligible eps), the readout's is not."""
    (gauge,) = gauges(readout())
    assert gauge.params == ("W_in",)
    assert gauge.reason == "the loss is invariant to rescaling W_in by c" + EPS
    assert gauge.fix == ("weight decay on each (the rules' weight_decay, base > 0), or a fixed-radius manifold "
                         "(`Sphere`, an `Assignment`)")


def test_a_bounded_activation_or_a_sphere_pins_it():
    """gelu in place of the norm reads the weight's scale; a fixed-radius manifold on every matrix pins it."""
    assert gauges(readout("gelu")) == []
    assert gauges(readout(), Sphere(ADAM)) == []


@pytest.fixture(scope="module")
def adam_attention():
    return gauges(attention(), ADAM)


def test_bilinear_score_and_value_output_gauges(adam_attention):
    """q . k under a softmax: W_q against W_k; attention's value path: W_v against the readout (zero-initialised: no
    init scale to measure the drift against). The scaling is the derivation's relative step of the hidden maps (muP
    Adam: n^-1 / n^-1/2)."""
    qk, vo = adam_attention
    assert (qk.params, vo.params) == (("W_k", "W_q"), ("W_out", "W_v"))
    assert qk.reason == "the loss is invariant to rescaling W_k by c^-1, W_q by c"
    assert vo.reason == "the loss is invariant to rescaling W_out by c^-1, W_v by c"
    assert qk.scaling == ("sum_p v_p ||theta_p||^2 / eta_p (eta_p its lr) is not conserved by this update (it is not "
                          "gradient flow), restored by nothing: it drifts with the steps, each moving it by "
                          "O(n^(-1/2)) relative to the init scale")
    assert vo.scaling.endswith("; W_out starts at zero: no init scale to measure it against")


def test_a_fixed_score_multiplier_adds_only_its_placement(adam_attention):
    """q . k at multiplier 1 (derived: 1/head dim): the same loss gauges, and one more finding, the placement W_q and
    W_k carry, half each (their exchange split equally; `rescaling.placements`)."""
    derived = {(f.params, f.reason) for f in adam_attention}
    found = gauges(attention(scale=ONE))
    extra = [f for f in found if (f.params, f.reason) not in derived]
    assert len(found) == len(derived) + 1 and [f.params for f in extra] == [("W_k", "W_q")]
    assert extra[0].reason.startswith("fixed multipliers 'scores' = 1 (derived n^-1) carried by W_q by n^(-1/2), W_k "
                                      "by n^(-1/2)")


def test_a_nonhomogeneous_query_or_hypersphere_breaks_the_score_gauge():
    """gelu on the queries pins W_q, and with it W_k; the value gauge stays. HyperP keeps every matrix here on a
    sphere."""
    assert [f.params for f in gauges(attention("gelu"))] == [("W_out", "W_v")]
    assert gauges(attention(), HYPERP) == []


def test_prenorm_stream_gauge():
    """Every read of a pre-norm stream is through a norm: the embedding and the branch's output map scale together."""
    (gauge,) = gauges(prenorm())
    assert gauge.params == ("W_down", "W_emb")
    assert gauge.reason == "the loss is invariant to rescaling W_down by c, W_emb by c" + MOVES + EPS


def test_stream_gauge_needs_every_read_scale_free():
    """A head reading the stream through gelu, or an nGPT residual renormalising it, pins the stream's scale; a head
    reading it linearly joins the gauge (scaled by c^-1)."""
    assert gauges(prenorm(read="gelu")) == []
    assert gauges(prenorm(normalized=True)) == []
    (gauge,) = gauges(prenorm(read="identity"))
    assert gauge.reason == "the loss is invariant to rescaling W_down by c, W_emb by c, W_head by c^-1" + MOVES + EPS


def test_directions_are_elementary_and_scoped():
    """A relu MLP block: one direction holds inside each block (W_up against W_down), one rescales the stream (its
    writers); each is an elementary direction (two parameters), listed one per entry, those moving no stream first."""
    (gauge,) = gauges(prenorm(act="relu"))
    assert gauge.reason == ("the loss is invariant to 2 independent rescalings: (1) W_down by c^-1, W_up by c [in each "
                            "layer]; (2) W_down by c, W_emb by c" + MOVES + EPS)


def test_names_do_not_break_ties():
    """Renamed so that W_up sorts first, the relu block's parameters get the same basis: (W_emb, W_up) also moves the
    stream at the same size and exponents, and the tie is broken by first use, not by name."""
    renamed = dict(zip(PRENORM, ("b_emb", "a_up", "c_down", "d_head")))
    (gauge,) = directions(prenorm(act="relu"), ADAM)
    (twin,) = directions(prenorm(act="relu", names=tuple(renamed.values())), ADAM)
    assert [{renamed[p]: k for p, k in v.items()} for v in gauge.basis] == list(twin.basis)
    assert gauge.scopes == twin.scopes


def test_a_gradient_step_moves_it_at_second_order(adam_attention):
    """Under SGD (the update is the gradient) the cross term vanishes without momentum: the bound is squared."""
    qk, _ = gauges(attention(), SGD)
    assert qk.scaling == ("sum_p v_p ||theta_p||^2 / eta_p (eta_p its lr) is conserved by gradient flow, restored by "
                          "nothing: it drifts with the steps, each moving it by O(n^(-1/2)) relative to the init scale "
                          "(O(n^-1) without momentum, beta1 = 0: a gradient step moves it by exactly "
                          "sum_p v_p eta_p ||g_p||^2, its cross term vanishes)")
    assert "not conserved" not in qk.scaling and "exactly" not in adam_attention[0].scaling


def test_per_parameter_rates_weight_the_conserved_quantity():
    """The pre-norm stream gauge (W_down, W_emb) under SGD at the engine's lrs, which differ (muP: W_emb's grows with
    width, W_down's with depth): one executed step (the gradient itself) moves Q = sum_p v_p ||theta_p||^2 / eta_p by
    exactly sum_p v_p eta_p ||g_p||^2; the unweighted sum moves at first order, -2 sum_p v_p eta_p <theta_p, g_p>."""
    from tensor_engine import derive_for, parameterize
    from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
    from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
    graph = prenorm()
    for op in graph.ops:
        if op.kind == "norm":
            op.attrs["eps"] = NEGLIGIBLE_EPS
    derivation = derive_for(graph, SGD)
    (gauge,) = directions(graph, SGD)
    (vector,) = gauge.basis
    torch.manual_seed(0)
    model = GraphModel(graph, derivation, parameterize(derivation, SGD),
                       Shape({n: 8 for n in graph.dims}, {"width": 4.0, "depth": 2.0}, {"stream": 2})).double()
    groups = param_groups(model, 0.05, optimizer=SGD, base_betas=DEFAULT_BETAS)
    (logits,), _ = model(torch.randint(0, 8, (4, 3)))
    loss_fn([logits], torch.randint(0, 8, (4, 3))).backward()
    copies = {g["name"]: (vector[g["name"].rsplit("__", 1)[0]], g["lr"], g["params"][0]) for g in groups
              if g["name"].rsplit("__", 1)[0] in vector}         # each layer's copy of W_down, and W_emb
    assert sorted({lr for _, lr, _ in copies.values()}) == [0.1, 0.2]
    theta = {k: p.detach().clone() for k, (_, _, p) in copies.items()}
    grad = {k: p.grad.detach().clone() for k, (_, _, p) in copies.items()}

    def q(weighted: bool):
        return sum(v * p.detach().square().sum().item() / (lr if weighted else 1) for v, lr, p in copies.values())

    before = q(True), q(False)
    EngineOptimizer(groups).step()          # SGD's first step: momentum's buffer is the gradient
    second = sum(v * lr * grad[k].square().sum().item() for k, (v, lr, _) in copies.items())
    first = -2 * sum(v * lr * (theta[k] * grad[k]).sum().item() for k, (v, lr, _) in copies.items())
    unweighted_second = sum(v * lr ** 2 * grad[k].square().sum().item() for k, (v, lr, _) in copies.items())
    # each change is the difference of two float64 sums of the quantity's size: a few of their roundings
    rounding = 64 * torch.finfo(torch.float64).eps
    assert abs(q(True) - before[0] - second) <= rounding * before[0]
    assert abs(q(False) - before[1] - (first + unweighted_second)) <= rounding * before[1]
    assert abs(first) > 0.1 * unweighted_second         # the unweighted cross terms do not cancel: a first-order move


def two_reads(pinned):
    """W read twice, each time through a norm; ``pinned``: the second read is detached."""
    g = Graph()
    d, x = g.dim("d", width=1), g.input("x", g.dim("in"), encoding="dense")
    a = g.norm(g.linear(x, d, "W"), "na", gain=False)
    b = g.linear(x, d, "W_again", shared="W")
    if pinned:
        b.producer.attrs["parameter_detached"] = True
    g.loss(g.linear(g.add(a, g.norm(b, "nb", gain=False)), g.dim("out"), "W_out"))
    return g


def gained(pinned):
    """A per-feature gain after a norm, then a readout; ``pinned``: the gain is read as 1 + w."""
    g = Graph()
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in"), "n", gain=False)
    y = g.gain(h, "w", h.dims)
    if pinned:
        y.producer.attrs["parameter_map"] = ParameterMap(1.0, 1.0, lambda value: 1 + value, value_changing=True)
    g.loss(g.linear(y, g.dim("out"), "W_out"))
    return g


def lookup(pinned):
    """An embedding read through a norm; ``pinned``: its columns are kept in a norm ball."""
    g = Graph()
    e = g.linear(g.input("tokens", g.dim("vocab")), g.dim("d", width=1), "W_emb")
    if pinned:
        g.limit_columns(e, NormBall(1.0))
    g.loss(g.linear(g.norm(e, "n", gain=False), g.dim("out"), "W_out"))
    return g


def tied(pinned):
    """An embedding read through a norm into a readout: its own (untied) or, ``pinned``, the embedding transposed."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.norm(g.linear(g.input("tokens", vocab), d, "table"), "n", gain=False)
    g.loss(g.linear(h, vocab, "readout", shared="table" if pinned else None, scale=None if pinned else Mono(),
                    free_axes=("width",) if pinned else None))
    return g


@pytest.mark.parametrize("build, free, pinned", [
    (two_reads, [("W",)], []),                                  # a detached use gets no gradient
    (gained, [("W_in",), ("W_out", "w")], [("W_in",)]),         # a value-changing map, 1 + w
    (lookup, [("W_emb",)], []),                                 # a column norm ball
    (tied, [("table",)], []),                                   # one log-factor for every use
])
def test_pins(build, free, pinned):
    """Each pin of the sweep, against a twin without it."""
    assert [g.params for g in directions(build(False), ADAM)] == free
    assert [g.params for g in directions(build(True), ADAM)] == pinned


def single_entry(sized: bool):
    """A one-entry gain s between W_in and a norm: of shape () or, ``sized``, (1,)."""
    g = Graph()
    d, one = g.dim("d", width=1), g.dim("one", base_size=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), (d, one) if sized else d, "W_in")
    h = g.gain(h, "s", (one,) if sized else ())
    g.loss(g.linear(g.norm(h, "n", gain=False, over=h.dims), g.dim("out"), "W_out"))
    return g


@pytest.mark.parametrize("sized", [False, True])
def test_a_lone_single_entry_parameter_is_no_gauge(sized):
    """s alone is a rescaling the loss ignores, but s dL/ds = 0 makes its gradient zero: nothing drifts, whatever its
    shape; W_in's scale is reported."""
    graph = single_entry(sized)
    assert graph.params["s"].shape == ((graph.dims["one"],) if sized else ())
    assert [f.params for f in gauges(graph, sizes={"one": 1})] == [("W_in",)]


def sliced(back_only):
    """Two maps of one input concatenated, read through a norm; ``back_only``: only the second's half is read."""
    g = Graph()
    d, wide, half = g.dim("d", width=1), g.dim("wide", width=1), g.dim("half", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    cat = g.concat([g.linear(h, d, "W_a"), g.linear(h, d, "W_b")], (wide,), "cat")
    read = g.slice(cat, (half,), "back", select={0: (0.5, 1.0)}) if back_only else cat
    g.loss(g.linear(g.norm(read, "n", gain=False), g.dim("out"), "W_out"))
    return g


def test_an_ignored_parameter_is_projected_out():
    """A parameter the loss does not read takes any value: it is left out of every direction rather than pinned (which
    would also drop the directions its ties link it to). A key bias (`onset.invariant_params`: a shift along the keys)
    is not listed, and q . k keeps its gauge; a query bias is read, and joins it."""
    assert [f.params for f in gauges(attention(bias="k"))] == [("W_k", "W_q"), ("W_out", "W_v")]
    (qk, _) = gauges(attention(bias="q"))
    assert qk.reason == "the loss is invariant to rescaling W_k by c^-1, W_q by c, b_q by c"


def test_a_dead_parameter_is_projected_out():
    """W_a never reaches the loss when only W_b's half is read (lint's liveness): it is left out, and W_b's scale is
    free on its own; reading both halves, the concatenation ties W_a and W_b."""
    assert [f.params for f in gauges(sliced(False), sizes={"wide": 8, "half": 4})] == [("W_a", "W_b"), ("W_in",)]
    assert [f.params for f in gauges(sliced(True), sizes={"wide": 8, "half": 4})] == [("W_b",), ("W_in",)]


@pytest.mark.parametrize("seed", [0, 1])
def test_rules_hold_on_the_executed_ops(seed):
    """Every rule, derived or a primitive's own (each own one executes): at a generic point of every executed op of the
    liveness graphs, random positive factors satisfying the ties give f(c . x) = prod c^a f(x) to float64 precision. A
    rule stated to rest on a negligible eps (every norm's input) is checked in that regime, at a negligible eps (at the
    recorded 1e-12 the identity is off by eps / moment, up to ~1e-9 here)."""
    ruled = {kind for kind, p in PRIMITIVES.items() if type(p).rescaling is not Primitive.rescaling}
    gen = torch.Generator().manual_seed(seed)
    executed = set()
    for name, (build, kwargs) in sorted(GRAPHS.items()):
        model, inputs = generic_model(build(), seed, **kwargs)
        model.tape = []
        with torch.no_grad():
            model(None, inputs=inputs)
            tape, model.tape = model.tape, None
            for op, layer, xs, _ in tape:
                from tensor_engine.defn import moment
                if moment.at(of(op), op):
                    ruled.add(op.kind)  # a checked ratio need not override the generic rule
                rule = of(op).rescaling(op)
                executed.add(op.kind)
                present = slots(op)
                basis = kernel([[tie.get(s, 0) for s in present] for tie in rule.ties], len(present))
                if not basis:
                    continue
                if op.kind == "norm":
                    assert rule.stated == ({0: (NORM_EPS_NEGLIGIBLE,)}
                                           if of(op).floored(op) else {}), name
                if any(NORM_EPS_NEGLIGIBLE in stated for stated in rule.stated.values()):
                    op = replace(op, attrs={**op.attrs, "eps": NEGLIGIBLE_EPS, "default_eps": False})
                weights = torch.randn(len(basis), generator=gen, dtype=torch.float64).tolist()
                logs = [sum(float(v[i]) * r for v, r in zip(basis, weights)) for i in range(len(present))]
                factor = dict(zip(present, map(math.exp, logs)))
                w = None if op.param is None else model.used_parameter(op, layer)
                ctx = replace(model.ctx, training=True, buffer=lambda b, layer=layer: model.fixed_buffer(b, layer))
                out = _run(op, xs, w, ctx)
                scaled = _run(op, [x * factor[i] for i, x in enumerate(xs)], None if w is None else w * factor[PARAM],
                              ctx)
                expected = out * math.prod(factor[s] ** float(a) for s, a in rule.degrees.items())
                assert torch.allclose(scaled, expected, rtol=1e-10, atol=1e-12 * expected.abs().max().item()), \
                    (name, op.kind, op.output.name)
    assert ruled <= executed, sorted(ruled - executed)


def _run(op, xs, w, ctx):
    torch.manual_seed(0)            # the same mask for a random op (dropout) in both runs
    return of(op).run(op, xs, w, ctx)


class _Attention(torch.nn.Module):
    """Queries, keys and values from their own biased projections, two heads: softmax ignores the key bias."""

    def __init__(self, width):
        super().__init__()
        self.embed, self.head = torch.nn.Linear(8, width, bias=False), torch.nn.Linear(width, 2, bias=False)
        self.q, self.k, self.v = (torch.nn.Linear(width, width) for _ in range(3))

    def forward(self, x):
        h = self.embed(x)
        b, t, w = h.shape
        q, k, v = (p(h).view(b, t, 2, w // 2).transpose(1, 2) for p in (self.q, self.k, self.v))
        return self.head(torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, w))


def test_an_ignored_bias_does_not_pin_what_it_is_tied_to():
    """The key bias is untrained (the loss ignores it), yet q -> c q, k -> k / c stays an exact rescaling: the bias's
    pin does not reach the key weight it is added to. `gauges` reports it, and the solver, seeing q and k exchange,
    gives them one rule."""
    traced = trace(_Attention, lambda m: (torch.randn(2, 5, 8),), (4, 8), {"x": "BTF"})
    derivation = derive_for(traced.graph, ADAM)
    graph = derivation.graph
    assert not graph.params["k.bias"].trainable
    up, down = Mono.of(width=1), Mono.of(width=-1)
    assert Rescalings.of(graph).exact({"q.weight": up, "q.bias": up, "k.weight": down})
    assert {"q.weight": 1, "q.bias": 1, "k.weight": -1} in [v for g in directions(graph, ADAM) for v in g.basis]
    rules = parameterize(derivation, ADAM)
    assert [(rules[p].init_std, rules[p].lr) for p in ("q.weight", "k.weight")] == [
        (rules["q.weight"].init_std, rules["q.weight"].lr)] * 2
