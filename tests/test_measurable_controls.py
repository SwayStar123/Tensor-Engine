"""Executed controls where a stated premise fails in the shipped ops."""
import math
from types import SimpleNamespace

import pytest
import torch
from scipy import integrate

from tensor_engine import ADAM, Graph, measurable, torch_ops
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.assumptions import ATTAINED_ACT_CHANGE, ATTAINED_ACT_FORWARD, ATTAINED_ACT_VJP, VANISHING_Z_DOT
from tensor_engine.claims import ACT_RELU6_LOWER, ACT_TANH_LOWER, positivity
from tensor_engine.claims.attainment import Key, Reading
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo import models as M
from tensor_engine.nondegeneracy import RowInfo, row_status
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
def test_shifted_pre_activation_breaks_the_symmetric_law_quarter_bound(fn):
    """phi(z - 3) with z a fresh random map's output (no sign flip negates z - 3): the pairing bound
    E phi(u)^2 >= E u^2 / 4 fails at every width (measured mean square ratio below 1/4 at widths 16 and 256); the
    engine states the realized energy reading there."""
    def graph():
        return _divided(lambda g, h: g.act(g.offset(h, "shift", value=-3.0), fn, "act"))
    for n in (16, 256):
        rec = _recorded(graph(), {"d": n, "flat": n}, batch=16, seq=8)
        u, y = rec["shift"][0], rec["act"][0]
        assert y.pow(2).mean() < u.pow(2).mean() / 4, (fn, n, y.pow(2).mean().item(), u.pow(2).mean().item())
    assert ATTAINED_ACT_FORWARD in derive_for(graph(), ADAM).stated


def test_hardswish_shared_sign_preserves_the_marginal_bound_but_zeros_a_realized_divisor():
    for width in (64, 1024):
        draws = torch.tensor([-4.0, 4.0])[:, None].expand(2, width)
        out = torch_ops.act(draws, "hardswish")
        assert torch.equal(draws[0], -draws[1])
        assert (draws.square().mean(dim=1) == 16).all()
        assert (out.square().mean(dim=0) == 8).all()
        assert torch.count_nonzero(torch_ops.norm(out, (-1,))[0]) == 0

    d = derive_for(_divided(lambda g, h: g.act(h, "hardswish", "act")), ADAM)
    key = ("act", "forward", "act_bounded_forward", 0, "hardswish: x0")
    assert positivity.READINGS[key] is ATTAINED_ACT_FORWARD and ATTAINED_ACT_FORWARD in d.stated


def test_tanh_marginal_fourth_moment_does_not_control_each_realized_energy_share():
    for width in (128, 512):
        dense, sparse = torch.ones(width, dtype=torch.float64), torch.zeros(width, dtype=torch.float64)
        sparse[0] = width ** 0.25
        # The law picks the dense or sparse draw with equal probability and randomizes the spike position.
        m2 = (dense.square().mean() + sparse.square().mean()) / 2
        m4 = (dense.pow(4).mean() + sparse.pow(4).mean()) / 2
        assert 0.5 <= m2 <= 1 and m4 <= 4 * m2 ** 2
        assert torch_ops.act(sparse, "tanh").square().sum() / sparse.square().sum() < width ** -0.5
    d = derive_for(_divided(lambda g, h: g.act(h, "tanh", "act")), ADAM)
    key = ("act", "forward", "act_bounded_forward", 0, "tanh: x0")
    assert positivity.READINGS[key] is ATTAINED_ACT_FORWARD and ATTAINED_ACT_FORWARD in d.stated


def test_relu_backward_control_cotangent_lives_on_the_inactive_half():
    x = torch.randn(1024, generator=torch.Generator().manual_seed(0), dtype=torch.float64, requires_grad=True)
    a, b = torch_ops.act(x, "relu"), torch_ops.act(-x, "relu")
    incoming, passed = torch.autograd.grad((a * b).sum(), (a, x))
    assert (x > 0).any() and incoming.square().mean() > 0
    torch.testing.assert_close(incoming, b, atol=0, rtol=0)
    assert torch.count_nonzero(incoming[x > 0]) == 0
    assert torch.count_nonzero(passed) == 0

    g = Graph()
    z = g.input("x", g.dim("d", width=1), encoding="dense")
    a = g.act(z, "relu", "a")
    b = g.act(g.scale(z, ONE, "neg", base_factor=-1.0), "relu", "b")
    g.loss(g.linear(g.mul(a, b), g.dim("out"), "W_out"))
    assert ATTAINED_ACT_VJP in derive_for(g, ADAM).stated


def test_relu_backward_control_broadcast_gaussian_has_no_sample_lower_bound():
    z = torch.randn((), generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    for width in (64, 1024):
        moments = []
        for draw in (z, -z):
            x = draw.expand(width).detach().requires_grad_()
            g = torch.ones_like(x)
            (passed,) = torch.autograd.grad(torch_ops.act(x, "relu"), x, g)
            moments.append(passed.square().mean().item())
        assert sorted(moments) == [0, 1]


def test_relu_forward_control_can_erase_all_input_energy():
    """The failure its forward premise excludes: an all-nonpositive input leaves no energy, so the row is attained
    only given `ATTAINED_ACT_FORWARD`, never unconditionally."""
    for width in (64, 1024):
        x = -torch.ones(width)
        assert x.square().mean() == 1
        assert torch.count_nonzero(torch_ops.act(x, "relu")) == 0
    key = ("act", "forward", "act_relu_forward", 0, "relu: x0")
    assert positivity.attains(*key) == ("conditional", ATTAINED_ACT_FORWARD.name)
    assert positivity.READINGS[key] is ATTAINED_ACT_FORWARD


@pytest.mark.parametrize("fn, claim, cap, premise", [
    ("tanh", ACT_TANH_LOWER, 2, ATTAINED_ACT_FORWARD),
    ("relu6", ACT_RELU6_LOWER, 36, ATTAINED_ACT_FORWARD),
])
def test_forward_lower_control_symmetric_spikes(fn, claim, cap, premise):
    for width in (128, 512):
        x = torch.zeros(width, dtype=torch.float64)
        x[0], x[1] = math.sqrt(width / 2), -math.sqrt(width / 2)
        assert x.square().mean().item() == pytest.approx(1)
        assert x.pow(4).mean().item() == pytest.approx(width / 2)
        assert torch.equal(x.sort().values, (-x).sort().values)
        lower = claim.value("min_coef" if fn == "tanh" else "lower_coef")
        assert 0 < torch_ops.act(x, fn).square().mean() <= cap / width < float(lower)

    g = Graph()
    x = g.input("x", g.dim("d", width=1), encoding="dense")
    g.loss(g.linear(g.act(x, fn, "act"), g.dim("out"), "W_out"))
    assert premise in derive_for(g, ADAM).stated


def test_relu6_symmetric_marginals_do_not_give_realized_forward_attainment():
    for width in (64, 1024):
        draws = torch.tensor([-1.0, 1.0]).unsqueeze(1).expand(2, width)
        out = torch_ops.act(draws, "relu6")
        assert (draws.pow(2).mean(dim=1) == 1).all() and (draws.pow(4).mean(dim=0) == 1).all()
        assert torch.equal(draws[0], -draws[1])
        assert torch.equal(out.pow(2).mean(dim=1), torch.tensor([0.0, 1.0]))
        keep = (0 < draws) & (draws <= 6)
        assert torch.equal(out, draws * keep)


@pytest.mark.parametrize("direction", ["forward", "delta", "backward"])
def test_an_activation_constant_on_the_line_reads_upper_only(direction, monkeypatch):
    """No energy share survives a function constant on R (zero on it, forward), so no premise yields a lower bound:
    `positivity.act_lower` reads its row upper_only; a nonconstant one's conditional."""
    line = ((-math.inf, math.inf),)
    monkeypatch.setitem(ACTIVATIONS, "flat_probe", SimpleNamespace(zero_pieces=line, flat=line))
    assert positivity.act_lower(direction, "flat_probe: x0").startswith("upper_only")
    assert positivity.act_lower(direction, "relu: x0").startswith("conditional")


def test_activation_premises_match_the_lower_rows():
    """Every activation row without an unconditional claim is attained given its direction's premise: none of the
    registered functions vanishes identically (`positivity.act_lower`)."""
    premises = {"forward": ATTAINED_ACT_FORWARD, "delta": ATTAINED_ACT_CHANGE, "backward": ATTAINED_ACT_VJP}
    rows = {key for key, how in positivity.ATTAINS.items() if key[0] == "act"}
    unconditional = {key for key in rows if positivity.attains(*key)[0] in ("exact", "lower")}
    assert all(positivity.attains(*key)[0] != "upper_only" for key in rows)
    assert {fn.split(" (")[0] for fn in (key[4].split(":")[0] for key in rows)} <= ACTIVATIONS.keys()
    expected = {premise: {key for key in rows - unconditional if premises[key[1]] is premise}
                for premise in premises.values()}
    for premise, conditional in expected.items():
        selected = {key for key, reading in positivity.READINGS.items() if reading is premise}
        assert selected == conditional
        for key in selected:
            how, basis = positivity.attains(*key)
            claim = key[2]
            assert (how, basis) == ("conditional", premise.name)
            read = Reading(((Key(*key),),), frozenset({claim}))
            row = RowInfo(0, "activation reading", "init" if key[1] == "forward" else "local",
                          None, "a", "a", "act", key[1] == "forward", cites=((read,),))
            assert row_status(row) == ("conditional", [premise.name])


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
