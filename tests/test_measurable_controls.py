"""Executed negative controls of the readings `measurable` and `route.spreads` discharge (the assumption-removal bar):
for each, a graph just outside the guard where the assumption really fails, measured through the shipped ops
(`GraphModel`), on which the engine still states it."""
import math
from fractions import Fraction as F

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
    states (the symmetric input reading of relu's, silu's and gelu's rows stays beside it)."""
    how, claim = attainment.attains_table()[("act", "backward", "act_backward", 0, f"{fn}: in0: g")]
    assert (how, claim) == ("lower", "act_backward_lower")
    stated = derive_for(M.mlp(act=fn), ADAM).stated
    assert ACT_GRADIENT_INDEPENDENCE in stated
    assert (SYMMETRIC_ACT_INPUT in stated) == (fn == "relu")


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
