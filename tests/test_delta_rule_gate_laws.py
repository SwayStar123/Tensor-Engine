"""Delta-rule gate laws (`channel_law`, `primitives.delta_rule.gate_laws`): a gate made by weights fixed across positions
has persistent channel laws. Along a chain of Gaussian maps from a dense input each channel's variance is the pooled one
times prod_j chi^2_{n_j} / n_j over the maps' fan-ins, and `DeltaRule.predict` averages the channels' energies over
that law. Checked against the executed scan: Kimi Delta Attention's fixed-rank bottleneck and a per-head decay of fixed
fan-in, where the pooled reading misses, and a per-channel decay of growing fan-in, where it does not."""
import math

import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.channel_law import ISOTROPIC_SOURCE, ChannelLaw, channel_law
from tensor_engine.primitives import delta_rule, of
from tensor_engine.primitives.delta_rule import CHANNEL_COUPLING, POOLED_GATE_ENERGY, gate_laws
from tensor_engine.torch_model import GraphModel, Shape
from tests.test_recurrence import POWER_RESOLUTION, _mean_band

BASE = {"heads": 4, "dk": 4, "dv": 4, "hv": 16, "out": 4, "c": 8, "rank": 4, "wide": 16}
# the decay source's RMS (wide pre-activations, where the channel laws move the energy by more than the band), the
# sequence, and the sampling: sequences per run, runs, and the width ratio
SCALE, T, BATCH, SEEDS, RATIO = 4.0, 16, 128, 64, 8.0
STATEMENTS = (POOLED_GATE_ENERGY, ISOTROPIC_SOURCE, CHANNEL_COUPLING)


def graph(decay: str, erase: bool = True, normed_beta: bool = False) -> Graph:
    """Dense q, k (L2), v and write strength, independent of the decay, which reads a dense c through: "bottleneck"
    (KDA's f_up(f_down(c)), a fixed rank), "head" (one per head, a fixed fan-in), "wide" (per channel, a growing
    fan-in), "input" (c itself), "normed" (a linear of normed c), "shared" (the bottleneck, f_down also making v)."""
    g = Graph()
    heads, dk, dv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    q, k = (g.norm(g.input(f"{n}_in", (heads, dk), encoding="dense"), n, gain=False, over=(dk,), kind="l2")
            for n in "qk")
    b_in = g.input("b_in", (heads,), encoding="dense")
    beta = g.act(g.linear(g.norm(b_in, "b_norm"), heads, "W_beta") if normed_beta else b_in, "sigmoid", "beta")
    c = g.input("c", g.dim("wide", width=1) if decay == "wide" else (heads, dk) if decay == "input" else g.dim("c"),
                encoding="dense")
    v = g.input("v", (heads, dv), encoding="dense")
    if decay in ("bottleneck", "shared"):
        code = g.linear(c, g.dim("rank"), "f_down")
        pre = g.linear(code, (heads, dk), "f_up")
        if decay == "shared":
            v = g.linear(code, (heads, dv), "W_v")
    else:
        pre = {"head": lambda: g.linear(c, heads, "a_proj"), "wide": lambda: g.linear(c, (heads, dk), "f_up"),
               "input": lambda: c, "normed": lambda: g.linear(g.norm(c, "c_norm"), (heads, dk), "f_up")}[decay]()
    o = g.delta_rule(q, k, v, g.act(pre, "bounded_decay", "decay"), beta, "o", erase=erase)
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "W_out"))
    return g


def test_the_bottleneck_law_reads_both_maps_fan_ins():
    g = graph("bottleneck")
    law = channel_law(g.tensors["decay"])
    assert [tuple(d.name for d in dims) for dims in law.fan_ins] == [("c",), ("rank",)]
    assert law.params == {"f_down", "f_up"} and law.act is g.tensors["decay"].producer


@pytest.mark.parametrize("fan_ins", [(4,), (4, 8), (1, 64, 1024)])
def test_the_law_is_a_product_of_independent_chi_squares(fan_ins):
    """E[S] = 1 and E[S^2] = prod_j (1 + 2 / n_j): the Gauss rule is exact on polynomials of degree 2 per factor."""
    ratio, weight = ChannelLaw(fan_ins=tuple((n,) for n in fan_ins)).scales(lambda dims: dims[0])
    assert float(weight.sum()) == pytest.approx(1, rel=1e-12)
    assert float(weight @ ratio) == pytest.approx(1, rel=1e-12)
    assert float(weight @ ratio ** 2) == pytest.approx(math.prod(1 + 2 / n for n in fan_ins), rel=1e-12)


@pytest.mark.parametrize("decay, erase, normed_beta, stated", [
    ("bottleneck", True, False, {ISOTROPIC_SOURCE, CHANNEL_COUPLING}),
    ("bottleneck", False, False, {ISOTROPIC_SOURCE}),
    ("head", True, False, {ISOTROPIC_SOURCE}),          # one decay per head: its channels do not couple unequally
    ("input", True, False, set()),                      # one law: the pooled reading is exact
    ("normed", True, False, {POOLED_GATE_ENERGY}),      # a norm on the chain: no law derived
    ("shared", True, False, {POOLED_GATE_ENERGY}),      # f_down also makes v: the laws are not independent
    ("input", True, True, {POOLED_GATE_ENERGY}),        # the erasure reads the write strength's law, not derived
    ("input", False, True, set()),                      # without erasure the energy is linear in it
])
def test_the_scan_states_what_its_gate_laws_leave(decay, erase, normed_beta, stated):
    op = graph(decay, erase, normed_beta).tensors["o"].producer
    assert {s for s in of(op).stated(op) if s in STATEMENTS} == stated


def _measured(g, d, rules) -> list[float]:
    """The executed scan's mean square per run (fresh weights and inputs)."""
    out = []
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        model = GraphModel(g, d, rules, Shape(BASE, {"width": RATIO}, {}))
        inputs = {t.name: torch.randn(BATCH, T, model.ctx.numel(t.dims)).reshape(
            BATCH, T, *(model.ctx.numel((dim,)) for dim in t.dims)) * (SCALE if t.name == "c" else 1.0)
                  for t in g.tensors.values() if t.producer is None}
        with torch.no_grad():
            _, rec = model(None, record=True, inputs=inputs)
        out.append(rec["o"][0].double().pow(2).mean().item())
    return out


@pytest.mark.parametrize("erase", [True, False])
@pytest.mark.parametrize("decay", ["bottleneck", "head", "wide"])
def test_the_init_energy_follows_the_gate_law_where_the_pooled_one_misses(monkeypatch, decay, erase):
    """The executed mean square is the derived law's within its band; the pooled reading (every gate law dropped)
    lies outside it for a fixed fan-in on the chain (KDA's rank, a per-head decay's fixed input) and inside it for a
    per-channel decay of growing fan-in, whose law concentrates."""
    g = graph(decay, erase)
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(BASE, {"width": RATIO}, {}))
    derived = model.predicted_rms(T, inputs={"c": SCALE ** 2})["o"][0] ** 2
    laws = gate_laws
    monkeypatch.setattr(delta_rule, "gate_laws", lambda op: dict.fromkeys(laws(op)))
    pooled = model.predicted_rms(T, inputs={"c": SCALE ** 2})["o"][0] ** 2
    mean, band = _mean_band(_measured(g, d, parameterize(d, ADAM)), 2)
    assert band < POWER_RESOLUTION * derived and abs(mean - derived) < band, (mean, derived, band)
    assert (abs(mean - pooled) > band) == (decay != "wide"), (mean, pooled, band)
