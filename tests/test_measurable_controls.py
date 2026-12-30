"""Executed negative controls of the readings `measurable` and `route.spreads` discharge (the assumption-removal bar):
for each, a graph just outside the guard where the assumption really fails, measured through the shipped ops
(`GraphModel`), on which the engine still states it."""
import math
from fractions import Fraction as F

import numpy as np
import pytest
import torch
from scipy import integrate

from tensor_engine import ADAM, measurable
from tensor_engine.assumptions import ACT_GRADIENT_INDEPENDENCE, SYMMETRIC_ACT_INPUT, VANISHING_Z_DOT
from tensor_engine.claims import attainment
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import of
from tensor_engine.primitives.route import SPREAD_ROUTING
from tensor_engine.solve import derive_for
from tests import bands
from tests.cached import cache
from tests.test_claims_positivity import _divided
from tests.measurable_cases import build
from tests.test_routing import _fixed_route


def _recorded(graph, sizes: dict, batch: int = 2, seq: int = 3) -> dict:
    """Every recorded tensor of one forward of the shipped model (`GraphModel`), the named dims at ``sizes``."""
    base = {d.name: sizes.get(d.name, d.extent or 8) for d in graph.dims.values()}
    model, inputs = build(graph, base, batch=batch, seq=seq)
    with torch.no_grad():
        return model(None, record=True, inputs=inputs)[1]


def _cosine(recorded, a: str, b: str) -> float:
    x, y = recorded[a][0], recorded[b][0]
    return torch.nn.functional.cosine_similarity(x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1]), dim=-1
                                                 ).abs().mean().item()


def test_zdot_control_a_weight_read_back_on_its_own_transpose():
    """W (W^T c), W tied (`tied_roundtrip`): the Z-dot term is the LLN diagonal n sigma^2 c, so Wf's output aligns with
    c, 1 - cos falling like 1 / n (16 times over n = 16 -> 256; the check takes at least 4, the geometric midpoint with
    no effect); untied (W' its own draw) it is a CLT sum, its cosine with the 8-dim code a random one's (1 - cos at least
    1/2). The engine states vanishing Z-dot at the tied use only."""
    tied = [_cosine(_recorded(M.tied_roundtrip(True), {"hidden": n}), "V1", "Wf") for n in (16, 256)]
    untied = _cosine(_recorded(M.tied_roundtrip(False), {"hidden": 256}), "V1", "Wf")
    assert 1 - tied[1] <= (1 - tied[0]) / 4 and 1 - untied >= 0.5, (tied, untied)
    for is_tied in (True, False):
        g = M.tied_roundtrip(is_tied)
        assert (VANISHING_Z_DOT in measurable.stated(g.tensors["Wf"].producer, measurable.analyse(g))) is is_tied


@pytest.mark.parametrize("fn", ["silu", "gelu", "hardswish"])
def test_symmetric_input_control_a_shifted_pre_activation(fn):
    """phi(z - 3) with z a fresh random map's output (no sign flip negates z - 3): the pairing bound
    E phi(u)^2 >= E u^2 / 4 fails at every width (measured mean square ratio below 1/4 at widths 16 and 256); the
    engine states the symmetric reading there."""
    def graph():
        return _divided(lambda g, h: g.act(g.offset(h, "shift", value=-3.0), fn, "act"))
    for n in (16, 256):
        rec = _recorded(graph(), {"d": n, "flat": n}, batch=16, seq=8)
        u, y = rec["shift"][0], rec["act"][0]
        assert y.pow(2).mean() < u.pow(2).mean() / 4, (fn, n, y.pow(2).mean().item(), u.pow(2).mean().item())
    assert SYMMETRIC_ACT_INPUT in derive_for(graph(), ADAM).stated


def test_activation_gradient_control_a_pre_activation_shifted_off_relus_range():
    """relu(n^-1/2 h - 1), h a fresh random map's output: the pre-activation is not a centred Gaussian (mean -1, spread
    shrinking like n^-1/2), relu' = 0 on almost every entry and the input gradient's mean square is below 1e-3 of the
    output gradient's at widths 16 and 256, against above 1/4 unshifted (the null, 1/2: relu' = 1 on half the
    entries); the engine states the activation gradient independence its backward lower bound rests on."""
    def graph(shift: float, n: int):
        g = Graph()
        h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in")
        small = g.scale(h, Mono.of(width=F(-1, 2)), "small", base_factor=n ** -0.5)
        g.loss(g.linear(g.act(g.offset(small, "shift", value=shift), "relu", "act"), g.dim("out"), "W_out"))
        return g
    for n in (16, 256):
        ratios = {}
        for shift in (0.0, -1.0):
            model, inputs = build(graph(shift, n), {"in": 8, "d": n, "out": 8}, batch=16, seq=8)
            out, rec = model(None, record=True, retain_grad=True, inputs=inputs)
            out[0].sum().backward()           # dL/dout = 1: the incoming gradient does not depend on x
            ratios[shift] = (rec["shift"][0].grad.pow(2).mean() / rec["act"][0].grad.pow(2).mean()).item()
        assert ratios[-1.0] < 1e-3 and ratios[0.0] > 0.25, (n, ratios)
    assert ACT_GRADIENT_INDEPENDENCE in derive_for(graph(-1.0, 16), ADAM).stated


@pytest.mark.parametrize("fn", ["relu", "tanh", "hardswish", "sin", "abs"])
def test_activation_gradient_independence_is_stated_on_a_plain_mlp(fn):
    """The act backward row is attained by a lower-bound claim, read under the gradient independence, which a plain MLP
    states; the symmetric input stays beside it where a bound pairs phi with its reflection (relu's backward,
    hardswish's forward)."""
    how, claim = attainment.attains_table()[("act", "backward", "act_backward", 0, f"{fn}: in0: g")]
    assert (how, claim) == ("lower", "act_backward_lower")
    stated = derive_for(M.mlp(act=fn), ADAM).stated
    assert ACT_GRADIENT_INDEPENDENCE in stated
    assert (SYMMETRIC_ACT_INPUT in stated) == (fn in ("relu", "hardswish"))


def _nan_share_band(width: int, vocab: int, positions: int, tests: int) -> float:
    """Half-width for the share of positions where both scores w_j . x of a fresh router are <= 0, x on the sphere. Given
    the router, a position does so with probability p = 1/2 - theta / (2 pi), theta the angle of the two score vectors
    (density sin^(width - 2)), mean 1/4; positions draw one of ``vocab`` tokens each, a token fixing its x, so the share's
    variance is p (1 - p) ((1 - 1 / vocab) / positions + 1 / vocab) over routers, plus the routers' own Var(p)."""
    def moment(f):
        return integrate.quad(lambda t: f(t) * math.sin(t) ** (width - 2), 0, math.pi)[0]
    var_p = moment(lambda t: (t - math.pi / 2) ** 2) / moment(lambda t: 1.0) / (2 * math.pi) ** 2
    clustering = (1 - 1 / vocab) / positions + 1 / vocab
    return bands.gaussian_mean(1, math.sqrt((3 / 16 - var_p) * clustering + var_p), tests)


def test_spread_routing_control_relu_scores_can_select_a_zero_normaliser():
    """Two fixed members, both selected, relu scores of a fresh router: both scores are 0, S = 0 and the executed route
    is NaN at a position with probability 1/4 at every width (the share of NaN positions over 512 positions is within
    the band of `_nan_share_band` of 1/4 at widths 16 and 256); the engine states spread routing there."""
    graph = lambda: _fixed_route(("relu",), False, 2, 2)      # noqa: E731
    vocab = 4096        # so positions rarely repeat a token
    for n in (16, 256):
        out = _recorded(graph(), {"d_model": n, "ff": n, "vocab": vocab}, batch=64, seq=8)["routed"][0]
        nan = out.isnan().any(-1).double()
        assert abs(nan.mean().item() - 0.25) <= _nan_share_band(n, vocab, nan.numel(), tests=2), (n, nan.mean().item())
    route = next(op for op in graph().ops if op.kind == "route")
    assert SPREAD_ROUTING in of(route).stated(route)


def _late_contract(read_start: bool):
    """A stream s, its write b = W norm(s) and update h; after the block, contract(s or h, b) feeds an attention."""
    from tensor_engine import Mono
    from tensor_engine.graph import Graph
    g = Graph()
    d = g.dim("d", width=1)
    s = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "A", depth=Mono.of(depth=1))
    b = g.linear(g.norm(s, "n1", gain=False), d, "W")
    h = g.residual(s, b, "res", scale=Mono.of(depth=-1))
    scores = g.contract(s if read_start else h, b, over=d, name="sb", scale=None)
    o = g.attend(g.softmax(scores, "p"), g.linear(g.norm(h, "nh", gain=False), d, "Wv"), "att")
    g.loss(g.linear(g.add(g.norm(h, "nh2", gain=False), o, "o"), g.dim("out"), "W_out"))
    return g


def test_a_stream_start_read_after_its_block_is_its_final_stream():
    """contract(s, b) after the block executes as contract(h, b) (`GraphModel` runs every layer first), coherent: the
    last write b is a part of the final stream, so E(s.b)^2 / (n Es^2 Eb^2) grows ~n (a CLT sum would read 1). The
    engine reads the executed graph (`Graph.executed`): the late read derives what the final stream's read derives."""
    from tensor_engine import Mono, provenance
    from tensor_engine.parameterization import parameterize
    from tensor_engine.solve import Assumptions, ParamScales, evaluate
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
    from tensor_engine.validate import _inputs
    late, final = (_late_contract(read) for read in (True, False))
    d_late, d_final = derive_for(late, ADAM), derive_for(final, ADAM)
    assert d_late.forward["sb"] == d_final.forward["sb"] == Mono()
    coherent = [[bool(c.coherent) for c in provenance.init_provenance(g).contractions if c.op == "sb"]
                for g in (late, final)]
    assert coherent == [[True], [True]]
    assert sorted(x.name for x in d_late.decided) == sorted(x.name for x in d_final.decided)
    assert sorted(x.name for x in d_late.stated) == sorted(x.name for x in d_final.stated)
    scales = {n: ParamScales(r.sigma, r.mu) for n, r in d_late.params.items()}
    assert evaluate(late, scales, Assumptions(), d_late.evaluated_factors).forward["sb"] == Mono()
    ratios = []
    for width in (64, 256):
        shape = Shape({"in": 8, "d": width, "out": 8}, AxisRatios({}), {"A": 2})
        num = 0.0
        for seed in range(4):
            torch.manual_seed(seed)
            m = GraphModel(late, d_late, parameterize(d_late, ADAM), shape).double()
            m.tape = []
            with torch.no_grad():
                m(None, inputs={k: v.double() for k, v in _inputs(late, shape, 8, 4).items()})
            (xs,) = [xs for op, _, xs, out in m.tape if op.output.name == "sb"]
            num += ((xs[0] * xs[1]).sum(-1).pow(2).mean() / (width * xs[0].pow(2).mean() * xs[1].pow(2).mean())).item()
        ratios.append(num / 4)
    assert ratios[0] > 5 and ratios[1] > 3 * ratios[0], ratios      # coherent: ~n


def _stream_loss(read_start: bool):
    """A stream s with its write W norm(s) and update h, the loss on s or on h."""
    from tensor_engine import Mono
    from tensor_engine.graph import Graph
    from tensor_engine.objectives import CROSS_ENTROPY
    g = Graph()
    d = g.dim("d", width=1)
    s = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "A", depth=Mono.of(depth=1))
    h = g.residual(s, g.linear(g.norm(s, "n1", gain=False), d, "W"), "res", scale=Mono.of(depth=-1))
    g.loss(s if read_start else h, CROSS_ENTROPY)
    return g


def _rules(d) -> dict:
    """Each parameter's derived rule, every field but its graph's `Param`."""
    from dataclasses import fields
    return {name: [(f.name, getattr(r, f.name)) for f in fields(r) if f.name != "param"] for name, r in d.params.items()}


def test_a_loss_on_a_stream_start_is_its_final_stream():
    """`GraphModel` returns a loss on the stream start after every layer ran: the final stream h. The engine reads the
    executed graph (`Graph.executed` rewrites the loss too): the block's weight is live and the rules equal h's."""
    from tensor_engine.parameterization import parameterize
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
    from tensor_engine.validate import _inputs
    late, final = (_stream_loss(read) for read in (True, False))
    d_late, d_final = derive_for(late, ADAM), derive_for(final, ADAM)
    assert "W" in d_late.params and _rules(d_late) == _rules(d_final)
    shape = Shape({"in": 8, "d": 64, "out": 8}, AxisRatios({}), {"A": 3})
    torch.manual_seed(0)
    m = GraphModel(late, d_late, parameterize(d_late, ADAM), shape).double()
    with torch.no_grad():
        (logits,), rec = m(None, inputs={k: v.double() for k, v in _inputs(late, shape, 8, 4).items()}, record=True)
    assert torch.equal(logits, rec["res"][-1])


def test_executed_holds_no_graph_alive():
    """`Graph.executed` caches only whether it copies: a graph is collected once dropped, whether or not it copied."""
    import gc
    import weakref
    for late in (False, True):
        g = _stream_loss(late)
        assert (g.executed() is g) is not late
        alive = weakref.ref(g)
        del g
        gc.collect()
        assert alive() is None, late


def test_executed_reads_the_graph_as_it_is_now():
    """A loss moved onto the stream start makes `Graph.executed` copy; each call hands out a fresh copy, carrying the
    graph's current objectives, so a caller mutating one (`absorption.refresh` marks op attributes) leaves the next
    derivation unchanged."""
    from dataclasses import replace
    from tensor_engine import Assumptions
    from tensor_engine.assumptions import Structure
    from tensor_engine.objectives import MSE
    g = _stream_loss(False)
    assert g.executed() is g
    (h,) = g.loss_inputs
    start = g.tensors["A"]
    g.objectives[start] = g.objectives.pop(h)
    g.loss_inputs = [start]
    first = g.executed()
    assert first is not g and first.loss_inputs == [first.tensors["res"]]
    first.ops[-1].attrs["planted"] = True
    g.objectives[start] = replace(g.objectives[start], law=MSE.law)
    second = g.executed()
    assert second is not first and "planted" not in second.ops[-1].attrs
    assert second.objectives[second.tensors["res"]].law == MSE.law
    flat, late = Assumptions(update_alignment=Structure.FLAT), _stream_loss(True)
    derive_for(late, ADAM)
    assert _rules(derive_for(late, ADAM, flat)) == _rules(derive_for(_stream_loss(True), ADAM, flat))


# the bands one grown-operand control asserts: its planted reading leaves the null 1 at each of two widths and grows
# between them (two log ratios), its fresh-draw control holds the null at both
GROWN_BANDS = 6
# planted seeds: enough to catch a doubling (log 2) past the null and between widths at a per-seed log scatter of 0.35
# (pilot); the theory's growth is ~n / 8
PLANTED_SEEDS = bands.seeds(math.log(2), 0.35, GROWN_BANDS)


def _grows_past_the_null(planted):
    """The planted reading, per-seed (num, den) at two widths, leaves the null band at each and grows with width."""
    for num, den in planted:
        assert num.mean() / den.mean() - 1 > bands.ratio(num, den, 1.0, tests=GROWN_BANDS), num.mean() / den.mean()
    small, large = (bands.log_ratio(num, den, tests=GROWN_BANDS) for num, den in planted)
    assert bands.grows(small, large), (small, large)


@cache
def _bias_case(biased):
    from tensor_engine.calculus import SGD
    from tensor_engine.parameterization import parameterize
    g = Graph()
    din, w, out = g.dim("din", width=1), g.dim("w", width=1), g.dim("out")
    h = g.linear(g.input("x", din, encoding="dense"), w, "W1")
    h = g.bias(h, "b") if biased else h
    y = g.linear(h, out, "W2")
    g.loss(y)
    d = derive_for(g, SGD)
    return d, parameterize(d, SGD), g, h, y


def _read_past_bias(biased: bool, n: int, seeds: range):
    """x -> W1 (+ b, zero-init, if ``biased``) -> W2, per seed the executed ms(W2 h) and the CLT
    reading k^2 s^2 n ms(h), after the bias steps once along its gradient (W2^T g summed over the batch) to
    the size of h at init (the grown size the rules read it at: `Facts.grown`)."""
    from tensor_engine.torch_model import GraphModel, Shape
    d, rules, g, h, y = _bias_case(biased)
    num, den = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        m = GraphModel(g, d, rules, Shape({"din": n, "w": n, "out": 4}, {"width": 1.0}, {})).double()
        xs = torch.randn(8, 1, n, dtype=torch.float64)
        logits, rec = m(None, inputs={"x": xs}, record=True)
        (logits[0] * torch.randn_like(logits[0])).sum().backward()
        if biased:
            with torch.no_grad():
                b = dict(m.named_parameters())["params.b__0"]
                b -= b.grad * rec[h.name][0].pow(2).mean().sqrt() / b.grad.pow(2).mean().sqrt()
        with torch.no_grad():
            _, rec = m(None, inputs={"x": xs}, record=True)
        num.append(rec["W2"][0].pow(2).mean().item())
        den.append(m.factor(y.producer) ** 2 * m.weight_std(y.producer) ** 2 * n * rec[h.name][0].pow(2).mean().item())
    return np.array(num), np.array(den)


def test_a_zero_init_bias_keeps_the_next_weights_forward_premises_stated():
    """x -> W1 -> + b (zero init) -> W2: b is read at the size it grows to, built through W2^T, so W2 h is not a CLT sum:
    executed after one step, ms(W2 h) over the CLT reading grows ~n / 8. W2 is not independent of its input where the
    rules read it (`measurable.independent_of_weight` refuses a grown input): `random forward independence` and
    `vanishing Z-dot` stay stated. Control: without the bias both are decided and the statistic reads 1."""
    from tensor_engine.assumptions import RANDOM_FORWARD_INDEPENDENCE
    premises = {RANDOM_FORWARD_INDEPENDENCE.name, VANISHING_Z_DOT.name}
    for biased in (True, False):
        d, *_ = _bias_case(biased)
        assert (premises <= {s.name for s in d.stated}) is biased, biased
        assert (premises <= {x.name for x in d.decided if "W2" in x.reason}) is not biased, biased
    _grows_past_the_null([_read_past_bias(True, n, range(PLANTED_SEEDS)) for n in (32, 256)])
    for n in (32, 256):
        num, den = _read_past_bias(False, n, range(20))
        ratio = num.mean() / den.mean()
        assert abs(ratio - 1) < bands.ratio(num, den, 1.0, tests=GROWN_BANDS), (n, ratio)


def test_a_drawn_weight_outgrown_by_its_update_keeps_its_forward_read_at_init():
    """x -> W1 -> W2, W1 drawn at sigma n^-3/2, below its update: a drawn weight's forward reads its draw (zero-init ones
    read their grown size: the bias's ``Else(sigma, grown)``), its grown part a change (h's delta outgrows its forward),
    so W2's forward premises are read at init, where `measurable.independent_where_read` decides them. On GraphModel
    every reading holds within the conformance gate at init-scale gradients (what a first step measures): W2's forward
    at init and its change after the step that grows h."""
    from fractions import Fraction
    from tensor_engine import Mono
    from tensor_engine.assumptions import RANDOM_FORWARD_INDEPENDENCE
    from tensor_engine.bounds import UPPER
    from tensor_engine.calculus import SGD
    from tensor_engine.graph import Graph
    from tensor_engine.objectives import CROSS_ENTROPY
    from tensor_engine.validate import conformance, off
    from tests.test_conformance import MLP_SIZES
    g = Graph()
    h = g.linear(g.input("x", g.dim("in", width=1), encoding="dense"), g.dim("hidden", width=1), "W1")
    g.loss(g.linear(h, g.dim("out"), "W2"), CROSS_ENTROPY)
    d = derive_for(g, SGD, init={"W1": Mono.of(width=Fraction(-3, 2))})
    assert {RANDOM_FORWARD_INDEPENDENCE.name, VANISHING_Z_DOT.name} <= {x.name for x in d.decided if "W2" in x.reason}
    assert d.forward["W1"].le(d.delta["W1"]) and not d.delta["W1"].le(d.forward["W1"]), (d.forward, d.delta)
    checks = conformance(g, SGD, "width", derivation=d, ratios=(2, 8, 32), base={"in": 32, "hidden": 32, "out": 32},
                         batch=1, seq=1, seeds=16, gradient_scale="init")
    rows = {(c.quantity, c.name): c for c in checks}
    # W2's delta passes as the derivation's upper bound, not inside the two-sided allowance
    assert rows["delta", "W2"].side == UPPER and rows["forward", "W2"].side is None
    # h's growth over its forward (n^1) is gated two-sided: W1's delta at the engine's 0, its forward at -1
    assert rows["delta", "W1"].side is None and rows["forward", "W1"].side is None
    assert rows["delta", "W1"].engine - rows["forward", "W1"].engine == 1
    assert off(checks, MLP_SIZES) == []


def test_evaluate_reads_a_parameter_given_no_init_scale_as_zero():
    """`solve.evaluate` with W1's sigma None evaluates W1 zero at init, as its rows read it: h = W1 x is then grown, and
    W2's forward premises stay stated, as they do in the derivation of W1 zero-initialised."""
    from tensor_engine.assumptions import RANDOM_FORWARD_INDEPENDENCE
    from tensor_engine.graph import Graph
    from tensor_engine.solve import Assumptions, ParamScales, evaluate
    premises = {RANDOM_FORWARD_INDEPENDENCE.name, VANISHING_Z_DOT.name}
    stated = []
    for zero_init in (False, True):
        g = Graph()
        din, w, out = g.dim("din", width=1), g.dim("w", width=1), g.dim("out")
        g.loss(g.linear(g.linear(g.input("x", din, encoding="dense"), w, "W1", zero_init=zero_init), out, "W2"))
        d = derive_for(g, ADAM)
        scales = {n: ParamScales(None if n == "W1" else r.sigma, r.mu) for n, r in d.params.items()}
        stated.append(({s.name for s in d.stated}, {s.name for s in evaluate(g, scales, Assumptions(),
                                                                              d.evaluated_factors).stated}))
    assert not premises & stated[0][0] and premises <= stated[1][0] and premises <= stated[0][1], stated


def _score_ratio(zero_query: bool, n: int, seeds: range):
    """scores = contract(Wq x, Wk x) under SGD (Wq zero-init and stepped once if ``zero_query``): the derivation, and
    per seed the executed ms(scores) and the product-law reading k^2 n ms(q) ms(k)."""
    from tensor_engine.calculus import SGD
    from tensor_engine.graph import Graph
    from tensor_engine.parameterization import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    g = Graph()
    d, hd = g.dim("d", width=1), g.dim("hd", width=1)
    x = g.input("x", d, encoding="dense")
    q, k = g.linear(x, hd, "Wq", zero_init=zero_query), g.linear(x, hd, "Wk")
    scores = g.contract(q, k, over=hd, name="scores", scale=None)
    g.loss(scores)
    derived = derive_for(g, SGD)
    rules = parameterize(derived, SGD)
    num, den = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        m = GraphModel(g, derived, rules, Shape({"d": n, "hd": n}, {"width": 1.0}, {})).double()
        xs = torch.randn(4, 8, n, dtype=torch.float64)
        if zero_query:
            out = m(None, inputs={"x": xs})[0]
            out = out[0] if isinstance(out, (tuple, list)) else out
            (out * torch.randn_like(out)).sum().backward()
            with torch.no_grad():
                dict(m.named_parameters())["params.Wq__0"].sub_(0.1 * dict(m.named_parameters())["params.Wq__0"].grad)
        with torch.no_grad():
            _, rec = m(None, inputs={"x": xs}, record=True)
        num.append(rec["scores"][0].pow(2).mean().item())
        den.append(m.factor(scores.producer) ** 2 * n * rec["Wq"][0].pow(2).mean().item()
                   * rec["Wk"][0].pow(2).mean().item())
    return derived, np.array(num), np.array(den)


def test_a_grown_operand_keeps_the_contraction_product_law_stated():
    """A zero-init query is read at the size it grows to, built through the key's weights, so the scores are not the
    product-law CLT sum: after one step ms(scores) / k^2 n ms(q) ms(k) grows ~n / 8. The premise stays stated there
    (`Core/Product.lean` refuses a grown operand). Control: with Wq a fresh draw it is decided and reads 1."""
    from tensor_engine.assumptions import CONTRACT_FORWARD_PRODUCT_LAW as LAW
    (d, *small), (_, *large) = (_score_ratio(True, n, range(PLANTED_SEEDS)) for n in (32, 256))
    assert LAW.name in {s.name for s in d.stated} and LAW.name not in {x.name for x in d.decided}
    _grows_past_the_null([small, large])
    for n in (32, 256):
        d, num, den = _score_ratio(False, n, range(20))
        assert LAW.name in {x.name for x in d.decided} and LAW.name not in {s.name for s in d.stated}
        ratio = num.mean() / den.mean()
        assert abs(ratio - 1) < bands.ratio(num, den, 1.0, tests=GROWN_BANDS), (n, ratio)


class _OneMap(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = torch.nn.Linear(width, 4, bias=False)

    def forward(self, x):
        return self.fc(x)


# the bands the capture control asserts: per optimizer, the own action's null 0 and the fresh input's fall; per-seed log
# scatter of ms(dW x_fresh) / ms(dW x_own) ~0.45 (pilot), a band leaving the null at half the theory's fall log 16 (an
# input outside the update's row space keeps ~ batch / n of its energy)
CAPTURE_BANDS = 4
CAPTURE_SEEDS = bands.seeds(math.log(16) / 2, 0.45, CAPTURE_BANDS)


@cache
def _one_map(optimizer):
    from tensor_engine import parameterize, trace
    from tensor_engine.objectives import MSE
    traced = trace(_OneMap, lambda m: (torch.randn(4, m.fc.in_features),), widths=(8, 16), layouts={"x": "BF"},
                   objective=MSE)
    d = derive_for(traced.graph, optimizer)
    return traced, d, parameterize(d, optimizer)


def _fresh_over_own(optimizer, width: int, seeds) -> tuple:
    """The derivation and per seed ms(dW x) and ms(dW x') / ms(dW x): dW the shipped first step (`EngineOptimizer`)
    built on batch x, x' an independent batch."""
    from tensor_engine import EngineOptimizer
    traced, d, rules = _one_map(optimizer)
    scale, own, out = {"width": width}, [], []
    for seed in seeds:
        torch.manual_seed(seed)
        model = _OneMap(width).double()
        traced.init_(model, rules, scale)
        step = EngineOptimizer(traced.param_groups(model, rules, scale, base_lr=1e-2, base_eps=1e-8,
                                                   base_betas=(0.9, 0.99), optimizer=optimizer, reference={"width": 8}))
        x, fresh, y = (torch.randn(4, n, dtype=torch.float64) for n in (width, width, 4))
        before = model.fc.weight.detach().clone()
        (model(x) - y).square().mean().backward()
        step.step()
        dw = model.fc.weight.detach() - before
        own.append((x @ dw.T).square().mean().item())
        out.append((fresh @ dw.T).square().mean().item() / own[-1])
    return d, np.array(own), np.array(out)


@pytest.mark.parametrize("optimizer", ["sgd", "muon"])
def test_an_update_acting_on_an_input_it_was_not_built_from_keeps_its_attainment_premise_stated(optimizer):
    """An update's own action dW x is read attained on the input it was built from (`positivity.OWN_UPDATE_READINGS`):
    SGD's aligned u (v . x) under `UPDATE_INPUT_ALIGNMENT`, Muon's flat k ||V^T x|| under `ROW_SPACE_SHARE`.
    On the input it was built from the action is width-free, as the rules read it; on an independent input it falls
    with width (a CLT sum, a row space of rank 4 << n), so the premise really fails there, and the derivation states
    it on the weight."""
    from tensor_engine import MUON, SGD
    from tensor_engine.assumptions import ROW_SPACE_SHARE, UPDATE_INPUT_ALIGNMENT
    from tensor_engine.claims.positivity import READINGS
    optimizer, premise, claim = {"sgd": (SGD, UPDATE_INPUT_ALIGNMENT, "aligned_update_action"),
                                 "muon": (MUON, ROW_SPACE_SHARE, "flat_update_action")}[optimizer]
    assert premise in READINGS[("linear", "delta", claim, 0, "factor+gain+mu+x0")]
    (d, own_small, small), (_, own_large, large) = (_fresh_over_own(optimizer, n, range(CAPTURE_SEEDS))
                                                    for n in (32, 512))
    assert premise in d.param_stated["fc.weight"]
    assert bands.within(bands.log_ratio(own_large, own_small, tests=CAPTURE_BANDS))
    fall = bands.log_ratio(large, small, tests=CAPTURE_BANDS)
    assert fall[0] + fall[1] < 0, fall
