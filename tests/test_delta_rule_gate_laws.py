"""Delta-rule gate laws (`channel_law`, `defn.scan.gate_laws`): a gate made by weights fixed across positions
has persistent channel laws. Along a chain of Gaussian maps from a dense input each channel's variance is the pooled one
times prod_j chi^2_{n_j} / n_j over the maps' fan-ins, and `DeltaRule.predict` averages the channels' energies over
that law. Checked against the executed scan: Kimi Delta Attention's fixed-rank bottleneck and a per-head decay of fixed
fan-in, where the pooled reading misses, and a per-channel decay of growing fan-in, where it does not."""
import math
from dataclasses import replace

import pytest
import torch
from scipy import stats

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.errors import DerivationError
from tensor_engine.channel_law import ISOTROPIC_SOURCE, NORM_LIMIT, ChannelLaw, channel_law, sphere_moment
from tensor_engine.primitives import delta_rule, of
from tensor_engine.primitives.delta_rule import CHANNEL_COUPLING, POOLED_GATE_ENERGY
from tensor_engine.defn import scan
from tensor_engine.defn.scan import gate_laws
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import ERROR_RATE
from tests import bands

pytestmark = pytest.mark.torch_threads(1)

# the relative error the mean square's band must resolve (stated): below the few-percent misses of a dropped erasure,
# decay or gate-mean term at these laws
POWER_RESOLUTION = 0.01


def _mean_band(values, comparisons):
    """The mean and its two-sided Student-t half-width at `validate.ERROR_RATE` split over ``comparisons``."""
    x = torch.tensor(values, dtype=torch.float64)
    k = stats.t.ppf(1 - ERROR_RATE / (2 * comparisons), len(x) - 1)
    return x.mean().item(), k * (x.std() / len(x) ** 0.5).item()

BASE = {"heads": 4, "dk": 4, "dv": 4, "hv": 16, "out": 4, "c": 8, "rank": 4, "wide": 16}
# the decay source's RMS (wide pre-activations, where the channel laws move the energy by more than the band), the
# sequence, and the sampling: sequences per run, runs, and the width ratio
SCALE, T, BATCH, SEEDS, RATIO = 4.0, 16, 128, 64, 8.0
STATEMENTS = (POOLED_GATE_ENERGY, ISOTROPIC_SOURCE, CHANNEL_COUPLING, NORM_LIMIT)


def graph(decay: str, erase: bool = True, normed_beta: bool = False) -> Graph:
    """Dense q, k (L2), v and write strength, independent of the decay, which reads a dense c through: "bottleneck"
    (KDA's f_up(f_down(c)), a fixed rank), "head" (one per head, a fixed fan-in), "wide" (per channel, a growing
    fan-in), "input" (c itself), "normed" (a linear of c normed over its fixed dim), "shared" (the bottleneck, f_down
    also making v), "sphere" (one per head reading c widened and normed, as `DeltaRule.conformance_graph`'s h), "kda"
    (the bottleneck reading c widened and normed, as `test_delta_mixers_gate.mixer(True)`). With
    ``normed_beta`` the write strength reads its own input normed over a fixed dim."""
    g = Graph()
    heads, dk, dv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    q, k = (g.norm(g.input(f"{n}_in", (heads, dk), encoding="dense"), n, gain=False, over=(dk,), kind="l2")
            for n in "qk")
    b_in = g.input("b_in", g.dim("c") if normed_beta else (heads,), encoding="dense")
    beta = g.act(g.linear(g.norm(b_in, "b_norm"), heads, "W_beta") if normed_beta else b_in, "sigmoid", "beta")
    c = g.input("c", g.dim("wide", width=1) if decay == "wide" else (heads, dk) if decay == "input" else g.dim("c"),
                encoding="dense")
    v = g.input("v", (heads, dv), encoding="dense")
    if decay == "sphere":
        pre = g.linear(g.norm(g.linear(c, g.dim("wide", width=1), "W_in"), "h", constant_gain=SCALE), heads, "a_proj")
    elif decay in ("bottleneck", "shared", "kda"):
        if decay == "kda":          # f_down's readout init n^-1 takes its input's n^1/2 back: the gain restores SCALE
            wide = g.dim("wide", width=1)
            c = g.norm(g.linear(c, wide, "W_in"), "h", constant_gain=SCALE * math.sqrt(BASE["wide"] * RATIO))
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


@pytest.mark.parametrize("fan_ins", [(4,), (4, 8), (1, 64, 1024), (2, 3, 4, 5, 8)])
def test_the_law_is_a_product_of_independent_chi_squares(fan_ins):
    """E[S] = 1 and E[S^2] = prod_j (1 + 2 / n_j), to the log grid's resolution (the Gauss rule in log S is exact on
    its discretised law's polynomials, not on S's)."""
    ratio, weight = ChannelLaw(fan_ins=tuple((n,) for n in fan_ins)).scales(lambda dims: dims[0])
    assert float(weight.sum()) == pytest.approx(1, rel=1e-12)
    assert float(weight @ ratio) == pytest.approx(1, rel=1e-8)
    assert float(weight @ ratio ** 2) == pytest.approx(math.prod(1 + 2 / n for n in fan_ins), rel=1e-8)


@pytest.mark.parametrize("fan_ins", [(8, 4), (2, 3, 4, 5, 8), (1, 1, 2, 2, 3, 4)])
def test_the_gate_moment_over_many_fan_ins_meets_monte_carlo(fan_ins):
    """The act's mean square averaged over the law's atoms (`DeltaRule.predict`'s per-channel g) against a sampled
    product of chi-squares and Gaussians, within the sample mean's band."""
    import numpy as np
    from tensor_engine.activations import ACTIVATIONS
    from tensor_engine.constants import act_rms
    ratio, weight = ChannelLaw(fan_ins=tuple((n,) for n in fan_ins)).scales(lambda dims: dims[0])
    quadrature = sum(w * act_rms("bounded_decay", SCALE * math.sqrt(r)) ** 2 for r, w in zip(ratio, weight))
    rng = np.random.default_rng(0)
    draws = math.prod(rng.chisquare(n, 1_000_000) / n for n in fan_ins)
    sample = ACTIVATIONS["bounded_decay"].numpy(SCALE * np.sqrt(draws) * rng.standard_normal(len(draws))) ** 2
    assert abs(quadrature - sample.mean()) < bands.mean(sample)


@pytest.mark.parametrize("n", [1, 2, 3, 8])
def test_the_sphere_projection_has_its_moments(n):
    """sqrt(n) u_1 has mean square 1 and fourth moment 3n / (n + 2) (u uniform on the sphere of R^n)."""
    assert sphere_moment(lambda x: x, [1.0], n, 2)[0] == pytest.approx(1, rel=1e-12)
    assert sphere_moment(lambda x: x, [1.0], n, 4)[0] == pytest.approx(3 * n / (n + 2), rel=1e-12)


@pytest.mark.parametrize("decay, erase, normed_beta, stated", [
    ("bottleneck", True, False, {ISOTROPIC_SOURCE, CHANNEL_COUPLING}),
    ("bottleneck", False, False, {ISOTROPIC_SOURCE}),
    ("head", True, False, {ISOTROPIC_SOURCE}),          # one decay per head: its channels do not couple unequally
    ("input", True, False, set()),                      # one law: the pooled reading is exact
    ("sphere", True, False, {ISOTROPIC_SOURCE, NORM_LIMIT}),
    ("kda", True, False, {ISOTROPIC_SOURCE, CHANNEL_COUPLING, NORM_LIMIT}),
    ("normed", True, False, {POOLED_GATE_ENERGY}),      # a norm over a fixed dim: no law derived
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
@pytest.mark.parametrize("decay", ["bottleneck", "head", "wide", "sphere", "kda"])
def test_the_init_energy_follows_the_gate_law_where_the_pooled_one_misses(monkeypatch, decay, erase):
    """The executed mean square is the derived law's within its band. Where the two readings differ by more than
    twice the band the pooled one (every gate law dropped) then lies outside it (implied: |mean - pooled| >
    |derived - pooled| - band); the readings differ so for a fixed fan-in on the chain (KDA's rank, a per-head decay's
    fixed input, KDA behind a norm), not for a growing one (the law concentrates) nor a per-head decay behind a norm
    (the sphere projection's light tails offset its chi^2_n0 spread)."""
    g = graph(decay, erase)
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    model = GraphModel(g, d, rules, Shape(BASE, {"width": RATIO}, {}))
    derived = model.predicted_rms(T, inputs={"c": SCALE ** 2})["o"][0] ** 2
    mean, band = _mean_band(_measured(g, d, rules), 2)
    laws = gate_laws
    monkeypatch.setattr(scan, "gate_laws", lambda op: dict.fromkeys(laws(op)))
    pooled = model.predicted_rms(T, inputs={"c": SCALE ** 2})["o"][0] ** 2
    assert band < POWER_RESOLUTION * derived and abs(mean - derived) < band, (mean, derived, band)
    separated = abs(derived - pooled) > 2 * band
    assert separated == (decay in ("bottleneck", "head", "kda")), (derived, pooled, band)
    assert not separated or abs(mean - pooled) > band, (mean, pooled, band)


def test_a_derived_gate_law_outside_a_prediction_pass_refuses():
    """The law reads its act's input moments from the pass (`ctx.moments`): called alone, `predict` refuses."""
    g = graph("bottleneck")
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(BASE, {"width": RATIO}, {}))
    op = g.tensors["o"].producer
    moments = [(1.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.5, 0.9), (0.3, 0.8)]
    with pytest.raises(DerivationError, match="prediction pass"):
        of(op).predict(op, moments, replace(model.ctx, seq_len=T))


def test_the_growth_guard_is_the_coupled_steps_spectral_radius():
    """`energy_grows` under the mean-field coupling agrees with the explicit step matrix's spectral radius, on atoms
    straddling 1, including cases the product of the atoms' maxima misreads."""
    import numpy as np
    rng = np.random.default_rng(0)
    misread = 0
    for _ in range(400):
        atoms = int(rng.integers(1, 6))
        wa = rng.dirichlet(np.ones(atoms))
        sa, lam, coupling = rng.uniform(0.3, 1.1, atoms), rng.uniform(0.6, 1.0, 2), rng.uniform(0.0, 0.5, 2)
        radius = max(abs(np.linalg.eigvals(np.diag(l * sa) + c * np.outer(np.ones(atoms), wa * sa))).max()
                     for l, c in zip(lam, coupling))
        if abs(radius - 1) < 1e-9:
            continue
        assert delta_rule.energy_grows(lam, coupling, sa, wa, True) == (radius > 1)
        misread += (sa.max() * (lam + coupling).max() > 1) != (radius > 1)
    assert misread > 0


def test_the_growth_guard_reads_the_decays_certified_moments_at_their_growing_end(monkeypatch):
    """`DeltaRule.predict` decides growth at the high end of each atom's certified E[alpha^2] (`act_moment_range`):
    the same model predicts at the enclosures the core gives and is refused once their high ends could grow."""
    from tensor_engine import constants
    from tensor_engine.errors import FirstStepRefused
    g = graph("head")
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(BASE, {"width": RATIO}, {}))
    assert model.predicted_rms(T, inputs={"c": SCALE ** 2})["o"][0] > 0
    certified = constants.act_moment_range
    monkeypatch.setattr(constants, "act_moment_range",
                        lambda fn, p, r: (lambda lo, hi: (lo, 4 * hi if fn == "bounded_decay" else hi))(
                            *certified(fn, p, r)))
    with pytest.raises(FirstStepRefused, match="radius > 1"):
        model.predicted_rms(T, inputs={"c": SCALE ** 2})
