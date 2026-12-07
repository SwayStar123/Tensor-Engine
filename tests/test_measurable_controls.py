"""Executed negative controls of the readings `measurable` and `route.spreads` discharge (the assumption-removal bar):
for each, a graph just outside the guard where the assumption really fails, measured through the shipped ops
(`GraphModel`), on which the engine still states it."""
import math

import pytest
import torch
from scipy import integrate

from tensor_engine import ADAM, measurable
from tensor_engine.assumptions import SYMMETRIC_ACT_INPUT, VANISHING_Z_DOT
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import of
from tensor_engine.primitives.route import SPREAD_ROUTING
from tensor_engine.solve import derive_for
from tests import bands
from tests.test_claims_positivity import _divided
from tests.test_measurable import build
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


def _read_past_bias(biased: bool, n: int, seeds: range):
    """x -> W1 (+ b, zero-init, if ``biased``) -> W2, its derivation and the executed ms(W2 h) over the CLT reading
    k^2 s^2 n ms(h), pooled over seeds, after the bias steps once along its gradient (W2^T g summed over the batch) to
    the size of h at init (the grown size the rules read it at: `Facts.grown`)."""
    from tensor_engine.calculus import SGD
    from tensor_engine.graph import Graph
    from tensor_engine.parameterization import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    g = Graph()
    din, w, out = g.dim("din", width=1), g.dim("w", width=1), g.dim("out")
    h = g.linear(g.input("x", din, encoding="dense"), w, "W1")
    h = g.bias(h, "b") if biased else h
    y = g.linear(h, out, "W2")
    g.loss(y)
    d = derive_for(g, SGD)
    num = den = 0.0
    for seed in seeds:
        torch.manual_seed(seed)
        m = GraphModel(g, d, parameterize(d, SGD), Shape({"din": n, "w": n, "out": 4}, {"width": 1.0}, {})).double()
        xs = torch.randn(8, 1, n, dtype=torch.float64)
        logits, rec = m(None, inputs={"x": xs}, record=True)
        (logits[0] * torch.randn_like(logits[0])).sum().backward()
        if biased:
            with torch.no_grad():
                b = dict(m.named_parameters())["params.b__0"]
                b -= b.grad * rec[h.name][0].pow(2).mean().sqrt() / b.grad.pow(2).mean().sqrt()
        with torch.no_grad():
            _, rec = m(None, inputs={"x": xs}, record=True)
        num += rec["W2"][0].pow(2).mean().item()
        den += m.factor(y.producer) ** 2 * m.weight_std(y.producer) ** 2 * n * rec[h.name][0].pow(2).mean().item()
    return d, num / den


def test_a_zero_init_bias_keeps_the_next_weights_forward_premises_stated():
    """x -> W1 -> + b (zero init) -> W2: b is read at the size it grows to, built through W2^T, so W2 h is not a CLT sum:
    executed after one step, ms(W2 h) over the CLT reading grows ~n / 8. W2 is not independent of its input where the
    rules read it (`measurable.independent_of_weight` refuses a grown input): `random forward independence` and
    `vanishing Z-dot` stay stated. Control: without the bias both are decided and the statistic reads 1."""
    from tensor_engine.assumptions import RANDOM_FORWARD_INDEPENDENCE
    premises = {RANDOM_FORWARD_INDEPENDENCE.name, VANISHING_Z_DOT.name}
    for biased in (True, False):
        d, _ = _read_past_bias(biased, 32, range(1))
        assert (premises <= {s.name for s in d.stated}) is biased, biased
        assert (premises <= {x.name for x in d.decided if "W2" in x.reason}) is not biased, biased
    small, large = (_read_past_bias(True, n, range(5))[1] for n in (32, 256))
    assert small > 2 and large > 4 * small, (small, large)
    for n in (32, 256):
        ratio = _read_past_bias(False, n, range(20))[1]
        assert abs(ratio - 1) < 0.3, (n, ratio)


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
    the executed ms(scores) over the product-law reading k^2 n ms(q) ms(k), pooled over seeds."""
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
    num = den = 0.0
    for seed in seeds:
        torch.manual_seed(seed)
        m = GraphModel(g, derived, parameterize(derived, SGD), Shape({"d": n, "hd": n}, {"width": 1.0}, {})).double()
        xs = torch.randn(4, 8, n, dtype=torch.float64)
        if zero_query:
            out = m(None, inputs={"x": xs})[0]
            out = out[0] if isinstance(out, (tuple, list)) else out
            (out * torch.randn_like(out)).sum().backward()
            with torch.no_grad():
                dict(m.named_parameters())["params.Wq__0"].sub_(0.1 * dict(m.named_parameters())["params.Wq__0"].grad)
        with torch.no_grad():
            _, rec = m(None, inputs={"x": xs}, record=True)
        num += rec["scores"][0].pow(2).mean().item()
        den += m.factor(scores.producer) ** 2 * n * rec["Wq"][0].pow(2).mean().item() * rec["Wk"][0].pow(2).mean().item()
    return derived, num / den


def test_a_grown_operand_keeps_the_contraction_product_law_stated():
    """A zero-init query is read at the size it grows to, built through the key's weights, so the scores are not the
    product-law CLT sum: after one step ms(scores) / k^2 n ms(q) ms(k) grows ~n / 8. The premise stays stated there
    (`contract._distinct_sources` refuses a grown operand). Control: with Wq a fresh draw it is decided and reads 1."""
    from tensor_engine.assumptions import CONTRACT_FORWARD_PRODUCT_LAW as LAW
    (d, small), (_, large) = (_score_ratio(True, n, range(5)) for n in (32, 256))
    assert LAW.name in {s.name for s in d.stated} and LAW.name not in {x.name for x in d.decided}
    assert small > 2 and large > 4 * small, (small, large)
    for n in (32, 256):
        d, ratio = _score_ratio(False, n, range(20))
        assert LAW.name in {x.name for x in d.decided} and LAW.name not in {s.name for s in d.stated}
        assert abs(ratio - 1) < 0.3, (n, ratio)
