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
