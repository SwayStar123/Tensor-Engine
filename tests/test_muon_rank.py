"""Muon's rank regime derived from the graph (`calculus.Orthogonal(rank="auto")`: `calculus.read_rank` at the declared
base counts) and checked against the executed Newton-Schulz direction (`newton_schulz.orthogonalise`), float64 on CPU,
three seeds.

* The rank cap R of a flat update is the parameter's hard per-step outer-product count (batch x positions): the term
  of min(R, fan_in, fan_out) of smallest exponent in the limit, through the exponent algebra of `Orthogonal.entry`; a
  fixed R reads R exactly at every width, above the fans at the base too (holding past the crossover where they reach
  it); R growing faster than the fans reads the full-rank flat one; no threshold is chosen.
* The executed direction obeys the proved rank cap (`claims.muon_batch.MUON_RANK_CAP`): ||O||_F^2 <= (121/100)^2 rank(G),
  and >= (17/25)^2 x the number of normalised singular values >= 1/500 (after >= 5 steps).
* The measured effective rank r_eff = ||O||_F^2 of G = A B^T (K independent uses, Gaussian) is within a factor 2 of
  min(K, n) at every K/n, saturates at K ~ n (the switch), and the entry slope along rays K = n^rho is the engine's
  rho/2 - 1 (rho <= 1), -1/2 beyond.
* The lr / eps table of a Muon hidden matrix does not depend on the regime (the rank only splits the same product
  between the entry scale and the gain); the regime shows in the stored update size mu.
* Fixed-K Newton-Schulz has two branches on a flat rank-r spectrum (values r^-1/2): polar for r << a^(2K), linear
  (times a^K) for r >> a^(2K). The linear rule (`Orthogonal(branch="linear")`) keeps mu and eps and raises the lr by
  r^1/2; the shipped quintic, dense `orthogonalise` and the momentum horizon's polar-lifted count are checked here.
"""
from __future__ import annotations

import dataclasses
import functools
import math
from fractions import Fraction as F

import numpy as np
import pytest
import torch

from tensor_engine import Graph, Mono, MultiplierFree, derive_for, format_table, parameterize
from tensor_engine.assumptions import CROSS_ENTROPY_SHIFT, NOMINAL_SHAPE_RMS, ExactRank, Structure
from tensor_engine.calculus import (CAPPED_RANK_GRADIENT, FLAT_SPECTRUM, FULL_RANK_GRADIENT, LAG_LIFT, MUON,
                                    RANK_READING, Chain, Elementwise, Grafted, Identity, Kronecker, MemoryClass,
                                    MemoryClocks, Momentum, Orthogonal, Rotated, read_rank)
from tensor_engine.capture import Law
from tensor_engine.claims import MUON_RANK_CAP, NEWTON_SCHULZ_BAND
from tensor_engine.exponents import ONE
from tensor_engine.errors import DerivationError, UnsupportedMeasurementError
from tensor_engine.newton_schulz import (NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, ORTHOGONAL_LINEAR_BRANCH,
                                         newton_schulz_polynomial, orthogonal_saturated_branch, orthogonalise,
                                         spectrum_status)
from tensor_engine.param_geometry import param_geometry
from tensor_engine.sde import TrainingScale
from tensor_engine.update_norms import RANK_ONE_GRADIENT, UnitRMS
from tensor_engine.premise_checks import full_rank_gradient
from tensor_engine.validate import ShippedModel
from tensor_engine.model_zoo import models as M
from .rank_counts import with_base_counts
from . import slope_null
from . import bands
from .known_misses import listed
from .slope_null import SETS, Mean, log_slope
from .tp_checks import GAIN, linear_cubic, linear_quintic
from .tp_models import dense_tanh_mlp
from .derivation_grid import BASE as GRID_BASE, _rank_graph

D = torch.float64
AUTO = Chain(Orthogonal(rank="auto"), "muon")
ONE_RANK = Chain(Orthogonal(rank="one"), "muon")
SHAMPOO_AUTO = Chain(Kronecker(rank="auto"))
SEEDS = (0, 1, 2)
SWITCH_SEEDS = 8
DELTA, LO, HI = (float(MUON_RANK_CAP.value(k)) for k in ("delta", "lo", "hi"))


# ----- the derivation -----------------------------------------------------------------------------------------------

def _mu(graph, optimizer, name="W_o"):
    d = derive_for(graph, optimizer)
    return d, d.params[name].mu


BASE = {"vocab": 256, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 128}


def _transformer_with_uses(uses=ONE, positions=ONE, base_uses=8):
    """The deep transformer at the base sizes `BASE`, every use counted ``base_uses`` at the base (None: unknown),
    growing like ``uses``."""
    graph = M.deep_transformer(positions=positions)
    for op in graph.ops:
        if op.param is not None:
            op.attrs["uses"] = uses
    return with_base_counts(graph, BASE, base_uses)


def test_uses_is_the_largest_hard_count_not_effective_positions():
    g = Graph(positions=Mono.of(seq=1), uses=Mono.of(batch=1))
    d_in, n = g.dim("in"), g.dim("hidden", width=1)
    h = g.linear(g.input("x", d_in), n, "W_a")
    h = g.act(h, "relu", name="h")
    g.loss(g.linear(h, g.dim("out"), "W_b", uses=Mono.of(batch=1, seq=1)))
    geometry = param_geometry(g)
    assert geometry["W_a"].uses == Mono.of(batch=1)
    assert geometry["W_b"].uses == Mono.of(batch=1, seq=1)
    assert geometry["W_a"].uses != g.positions
    assert param_geometry(M.mlp(2))["W_h1"].uses == ONE      # undeclared hard counts stay fixed, as before


def test_shrinking_hard_use_count_is_rejected_with_its_operation():
    graph = Graph(uses=Mono.of(batch=-1))
    inp, out = graph.dim("in"), graph.dim("out")
    graph.linear(graph.input("x", inp), out, "weight")
    with pytest.raises(ValueError, match=r"parameter 'weight'.*linear .*hard use count B\^-1 must not shrink"):
        param_geometry(graph)


def test_shared_incomparable_use_counts_resolve_on_the_requested_ray():
    graph = Graph()
    inp, out = graph.dim("in", width=1), graph.dim("out", width=1)
    x = graph.input("x", inp)
    first = graph.linear(x, out, "weight", uses=Mono.of(batch=1))
    graph.loss(graph.linear(first, inp, "tied", shared="weight", uses=Mono.of(seq=1)))
    with pytest.raises(DerivationError, match="parameter 'weight'.*hard use counts.*incomparable"):
        param_geometry(graph)

    geometry = param_geometry(with_base_counts(graph.along({"batch": F(1), "seq": F(1)}), {"in": 64, "out": 64}, 4))
    assert geometry["weight"].uses == Mono.of(t=1) and geometry["weight"].base_uses == 8     # summed over both uses
    # the ray fixes the fans (64): they bound R ~ t in the limit
    assert Orthogonal(rank="auto").resolved(geometry["weight"]).rank == "full"


def test_auto_resolves_to_the_uses_growing_slower_than_the_fans_and_full_faster():
    """The limit's term: R ~ width^(1/2) or fixed (8, or 4096 above the fans at the base) reads R; R ~ width^2 reads
    "full"."""
    geometry = param_geometry(_transformer_with_uses(Mono.of(width=F(1, 2)), Mono.of(width=2)))["W_o"]
    assert Orthogonal(rank="auto").resolved(geometry).rank == ExactRank(Mono.of(width=F(1, 2)))
    assert Orthogonal(rank="auto").resolved(param_geometry(_transformer_with_uses())["W_o"]).rank == ExactRank(ONE)
    many = param_geometry(_transformer_with_uses(base_uses=4096))["W_o"]
    assert Orthogonal(rank="auto").resolved(many).rank == ExactRank(ONE)
    faster = param_geometry(_transformer_with_uses(Mono.of(width=2), Mono.of(width=2)))["W_o"]
    assert Orthogonal(rank="auto").resolved(faster).rank == "full"
    with pytest.raises(ValueError, match="rank 'auto' is unresolved"):     # unresolved: no regime claimed
        Orthogonal(rank="auto").cap
    with pytest.raises(DerivationError, match="unknown base"):
        Orthogonal(rank="auto").resolved(param_geometry(M.deep_transformer())["W_o"])
    with pytest.raises(ValueError):
        Orthogonal(rank="best")


def _centred_graph(tail: str | None):
    """dense 8 -> W (64, width) -> tanh -> head (8 classes), every use counted 256 at the base; ``tail``: "layer" a
    LayerNorm between W and the tanh, "softcap" a tanh after the logits."""
    g = Graph()
    x = g.input("x", g.dim("in", base_size=8), encoding="dense")
    h = g.linear(x, g.dim("d", width=1, base_size=64), "W", base_uses=256)
    h = g.norm(h, "ln", gain=False, kind="layer") if tail == "layer" else h
    logits = g.linear(g.act(h, "tanh", name="h"), g.dim("out", base_size=8), "head", base_uses=256)
    g.loss(g.act(logits, "tanh", name="capped") if tail == "softcap" else logits)
    return g


def test_a_centred_side_caps_the_counted_rank_one_below_its_size():
    """Every term of a gradient whose use's output the loss reads only up to one shift per position (`FEATURES`:
    softmax-minus-onehot rows sum to zero over classes; a LayerNorm's centring) is orthogonal to the all-ones vector
    there: r <= min(C - 1, d, R), resting on what the shift rests on (the cross-entropy's; not it for a LayerNorm's).
    A softcap after the logits passes no shift: no cap."""
    plain, layer, capped = (param_geometry(_centred_graph(tail)) for tail in (None, "layer", "softcap"))
    assert plain["head"].centred == ("out", (CROSS_ENTROPY_SHIFT,)) and plain["W"].centred is None
    assert layer["W"].centred[0] == "out" and CROSS_ENTROPY_SHIFT not in layer["W"].centred[1]
    assert capped["head"].centred is None
    assert read_rank(plain["head"], None).base == 7 and read_rank(capped["head"], None).base == 8

    def fan_out(geometry):
        return next(t.base for t in read_rank(geometry, None).terms if t.input == "fan_out")
    assert (fan_out(layer["W"]), fan_out(plain["W"])) == (63, 64)
    assert CROSS_ENTROPY_SHIFT in read_rank(plain["head"], None).premises


def test_the_full_rank_check_reads_the_centred_cap_on_the_shipped_model():
    """Shampoo on the rank models' cross-entropy head (8 classes): full-rank premise stated, the counted rank C - 1 =
    7, which every seed's gradient reaches; uncentred, the same gradients refute a counted rank of 8."""
    graph = _rank_graph("dense", 8, Mono.of(seq=1))
    d = derive_for(graph, SHAMPOO_AUTO)
    assert {FULL_RANK_GRADIENT, CROSS_ENTROPY_SHIFT} <= set(d.param_stated["head"])
    found = full_rank_gradient(ShippedModel(d, SHAMPOO_AUTO, GRID_BASE))
    assert "head" not in found.refuted and found.margins["head"] == (1.0, 1.0, 1.0)
    d.params["head"].geometry = dataclasses.replace(d.params["head"].geometry, centred=None)
    found = full_rank_gradient(ShippedModel(d, SHAMPOO_AUTO, GRID_BASE))
    assert found.refuted == ("head",) and found.margins["head"] == (7 / 8,) * 3


@pytest.mark.parametrize("uses,momentum,rank,structure", [
    (1, None, ExactRank(ONE), Structure.FLAT), (1, 0, "one", Structure.ALIGNED),
    (16, None, ExactRank(ONE), Structure.FLAT), (16, 0, ExactRank(ONE), Structure.FLAT),
])
def test_muon_reads_the_base_count_of_fixed_uses(uses, momentum, rank, structure):
    """Only a single fixed use without momentum is aligned below both fans."""
    optimizer = MUON.with_settings(rank="auto", momentum=momentum)
    graph = _transformer_with_uses(base_uses=uses)
    param, geometry = graph.params["W_o"], param_geometry(graph)["W_o"]
    reading = read_rank(geometry, optimizer.transform)
    resolved = optimizer.transform_for(param, geometry)
    assert (reading.rank, reading.base, resolved.rank, resolved.structure) == (rank, uses, rank, structure)
    if isinstance(rank, ExactRank):
        assert reading.rank.read and resolved.cap.read


@pytest.mark.parametrize("base_uses,explicit", [
    (1, MUON.with_settings(rank=ExactRank(ONE))), (1, ONE_RANK.with_settings(momentum=0)),
    (8, MUON.with_settings(rank=ExactRank(ONE))), (4096, MUON.with_settings(rank=ExactRank(ONE))),
])
def test_auto_equals_the_regime_it_reads(base_uses, explicit):
    """One use without momentum reads aligned, and one or eight uses with momentum read flat. At 4096 uses, above the
    fans at the base, the fixed count is the limit's rank too, past where the fans reach it; the unembedding's fixed
    vocabulary is below it ("full"). The readings agree with the explicit regimes."""
    auto = AUTO.with_settings(momentum=explicit.transform.momentum)
    graph = lambda: _transformer_with_uses(base_uses=base_uses)
    a, b = derive_for(graph(), auto), derive_for(_transformer_with_uses(base_uses=None), explicit)
    geometry = param_geometry(graph())
    readings = {name: read_rank(geometry[name], auto.transform) for name, p in graph().params.items() if p.is_matrix}
    lookups = {name for name, g in geometry.items() if g.lookup_only}
    exact = {"unembed"} if base_uses == 4096 else set()
    assert lookups == {"embed"}
    assert {name: r.rank for name, r in readings.items()} == {
        name: "full" if name in exact else explicit.transform.rank for name in readings}
    if base_uses != 4096:
        assert {r.base for r in readings.values()} == {base_uses}
    assert ({n: r.mu for n, r in a.params.items() if n not in exact}
            == {n: r.mu for n, r in b.params.items() if n not in exact})
    assert ({n: r.structure for n, r in a.params.items() if n not in lookups}
            == {n: r.structure for n, r in b.params.items() if n not in lookups})
    rules_a, rules_b = parameterize(a, auto, MultiplierFree()), parameterize(b, explicit, MultiplierFree())
    assert (format_table({n: r for n, r in rules_a.items() if n not in exact})
            == format_table({n: r for n, r in rules_b.items() if n not in exact}))
    full_rank = MUON.with_settings(momentum=explicit.transform.momentum)
    undeclared = derive_for(_transformer_with_uses(base_uses=None), full_rank)
    rules_full = parameterize(undeclared, full_rank, MultiplierFree())
    assert format_table({n: rules_a[n] for n in exact}) == format_table({n: rules_full[n] for n in exact})
    assert RANK_READING in a.stated
    for name in readings.keys() - lookups - exact:
        assert {RANK_READING, LAG_LIFT} <= set(a.param_stated[name])
        own = [x for x in a.param_stated[name] if x not in (RANK_READING, RANK_READING.remainder, LAG_LIFT)]
        # a declared rank's premise (rank one, or a capped rank, and its remainder) is the reading's RANK_READING /
        # LAG_LIFT here
        premises = (RANK_ONE_GRADIENT, CAPPED_RANK_GRADIENT)
        declared = [x for x in b.param_stated[name] if x not in (*premises, *(p.remainder for p in premises))]
        assert own == declared and RANK_ONE_GRADIENT not in own, name
        assert (FLAT_SPECTRUM in own) == (explicit.transform.structure is Structure.FLAT), name
        assert a.params[name].structure is explicit.transform.structure
    assert any(r.crossings for r in readings.values()) == (base_uses == 4096)
    for name, reading in readings.items():
        for op in graph().ops:
            if op.param is not None and op.param.name == name:
                found = a.crossovers.get(("delta", op.output.name), ())
                assert set(reading.crossovers_at(op.output.name)) <= set(found)


@pytest.mark.parametrize("rho", [F(0), F(1, 4), F(1, 2), F(1), F(2)])
def test_stored_update_size_follows_the_limit_regime_of_uses_and_width(rho):
    """mu of a hidden matrix = sqrt(r / (fan_in fan_out)), r = min(R, width) in the limit, R = width^rho (8 at the
    base, below the fans' 64): width^(min(rho, 1)/2 - 1), an explicit cap's. Past rho = 1 the fans' regime holds above
    the crossover at (64 / 8)^(1 / (rho - 1)), below which the base sizes read R. The explicit cap is given on
    undeclared uses: declared, they read it or refuse one."""
    def graph(base_uses=8):
        return _transformer_with_uses(Mono.of(width=rho), positions=Mono.of(width=2), base_uses=base_uses)
    explicit = Chain(Orthogonal(rank=Mono.of(width=rho)), "muon")
    d, mu = _mu(graph(), AUTO)
    assert mu == Mono.of(width=min(rho, F(1)) / 2 - 1) == _mu(graph(None), explicit)[1]
    crossings = read_rank(param_geometry(graph())["W_o"], AUTO.transform).crossings
    assert [(c.holds, c.ratio) for c in crossings] == ([("above", pytest.approx((64 / 8) ** (1 / float(rho - 1))))]
                                                       if rho > 1 else [])
    assert d.params["W_o"].structure is Structure.FLAT


@pytest.mark.parametrize("rho", [F(1, 2), F(2)])
def test_lr_and_eps_do_not_depend_on_the_rank_regime(rho):
    def graph(base_uses):       # an explicit rank without the uses, whose reading refuses rank one (`check_rank_one`)
        return _transformer_with_uses(Mono.of(width=rho), positions=Mono.of(width=2), base_uses=base_uses)
    tables = {name: format_table(parameterize(derive_for(graph(base_uses), opt), opt, MultiplierFree()))
              for name, opt, base_uses in [("full", MUON, None), ("one", ONE_RANK, None), ("auto", AUTO, 8)]}
    assert tables["auto"] == tables["full"] == tables["one"]


# ----- the executed Newton-Schulz direction ------------------------------------------------------------------------

def test_executed_muon_step_matches_the_fixed_rank_reading_across_widths():
    """A shipped Muon step on sixteen orthogonal terms has the quintic's spectrum and the predicted RMS scale."""
    from tensor_engine.torch_model import param_groups
    from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS, EngineOptimizer
    from tensor_engine.validate import _model_and_inputs, at_measurement

    graph = Graph()
    width, out = graph.dim("d", width=1), graph.dim("out", base_size=8)
    hidden = graph.linear(graph.input("x", width, encoding="dense"), width, "W")
    graph.loss(graph.linear(hidden, out, "head"))
    batch, seq, base = 1, 16, {"d": 32, "out": 8}
    graph = at_measurement(graph, base, {}, batch=batch, seq=seq)
    optimizer = MUON.with_settings(rank="auto")
    d = derive_for(graph, optimizer)
    r = d.params["W"]
    reading = read_rank(r.geometry, optimizer.transform)
    transform = optimizer.transform_for(r.param, r.geometry)
    assert (reading.rank, reading.base, r.structure) == (ExactRank(ONE), seq, Structure.FLAT)
    rank = reading.base
    slope = transform.entry(r.grad, r.geometry.read_fan_in, r.geometry.fan_out).get("width")
    delta, lo, hi = (float(NEWTON_SCHULZ_BAND.value(k)) for k in ("delta", "lo", "hi"))
    ratios, rms = (1, 4, 16), []
    for ratio in ratios:
        model, inputs = _model_and_inputs(graph, optimizer, base, {"width": ratio}, batch=batch, seq=seq, seed=0,
                                         base_depth=None, data=None, derivation=d, init_independent_of=("depth",))
        frame = torch.linalg.qr(inputs["x"][0].T).Q.T.unsqueeze(0)
        _, rec = model(None, inputs={"x": frame}, record=True, retain_grad=True)
        strengths = torch.arange(1, seq + 1, dtype=frame.dtype)
        rec[hidden.name][0].backward(frame * strengths.view(1, seq, 1))
        groups = param_groups(model, 1e-3, DEFAULT_EPS, optimizer=optimizer, base_betas=DEFAULT_BETAS)
        group = next(g for g in groups if g["name"] == "W__0")
        step, lr = group["transform"], group["lr"]
        assert step.form is Momentum.NESTEROV and step.memory_class is MemoryClass.FIXED
        first_singular = strengths * abs(model.multiplier("W")) * (1 + step.momentum)
        normalised = first_singular / (first_singular.norm() + group["eps"])
        assert normalised.min() >= delta and normalised.max() <= 1
        weight = model.params["W__0"]
        before = weight.detach().clone()
        EngineOptimizer(groups).step()
        update = weight.detach() - before
        singular = torch.linalg.svdvals(update) / lr
        assert torch.all((lo <= singular[:rank]) & (singular[:rank] <= hi))
        # Account for small singular values amplified by the quintic and for rounding in the stored subtraction.
        roundoff = torch.finfo(D).eps * (GAIN * max(weight.shape) + before.norm().item() / lr)
        assert torch.all(singular[rank:] <= roundoff)
        mapped = newton_schulz_polynomial(normalised).sort(descending=True).values
        torch.testing.assert_close(singular[:rank], mapped, rtol=0, atol=roundoff)
        absolute_rms = update.square().mean().sqrt().item()
        scale = lr * math.sqrt(rank / weight.numel())
        assert lo * scale <= absolute_rms <= hi * scale
        rms.append(absolute_rms / lr)
    for ratio, value in zip(ratios[1:], rms[1:]):
        expected = float(ratio ** slope)
        assert lo / hi <= value / (rms[0] * expected) <= hi / lo


def _direction(n, K, seed, eps=1e-8):
    """O = orthogonalise(A B^T) for K independent uses (Gaussian backward signals A and inputs B), n x n."""
    gen = torch.Generator().manual_seed(1000 * seed + K)
    A, B = torch.randn(n, K, generator=gen, dtype=D), torch.randn(n, K, generator=gen, dtype=D)
    G = A @ B.T
    O = orthogonalise(G, eps=eps)
    sv = torch.linalg.svdvals(G / (torch.linalg.norm(G) + eps))
    return float((O ** 2).sum()), int((sv >= DELTA).sum()), int(torch.linalg.matrix_rank(G))


@pytest.mark.parametrize("n", [48, 96])
def test_executed_direction_obeys_the_proved_rank_cap_and_band(n):
    assert NEWTON_SCHULZ_STEPS >= 5
    for K in [1, 2, 3, 5, 8, n // 2, n - 1, n, n + 1, 2 * n, 8 * n]:
        for seed in SEEDS:
            r_eff, above, rank = _direction(n, K, seed)
            assert r_eff <= HI ** 2 * rank + 1e-9                              # muon_rank_cap (1)
            assert r_eff >= LO ** 2 * above - 1e-9                             # muon_rank_cap (2)


@pytest.mark.parametrize("n", [64, 128])
def test_effective_rank_is_min_of_uses_and_width_with_a_switch_at_k_equals_n(n):
    ks = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    ks = [k for k in ks if k <= 16 * n]
    per_seed = [{k: _direction(n, k, s)[0] for k in ks} for s in range(SWITCH_SEEDS)]
    r = {k: np.mean([p[k] for p in per_seed]) for k in ks}
    for k in ks:
        assert 0.45 <= r[k] / min(k, n) <= 1.3, (k, r[k])               # r_eff ~ min(K, n) at every K / n
    plateau = np.mean([r[k] for k in ks if k >= 2 * n])
    assert all(abs(r[k] / plateau - 1) < 0.05 for k in ks if k >= 2 * n)     # saturated: independent of K
    # r = min(c1 K, c2 n) meets at K* = c2/c1 n <= n (K cannot exceed the rank cap's width): per seed, c2 n / c1 over n
    kstar = [np.mean([p[k] for k in ks if k >= 2 * n]) / n / np.mean([p[k] / k for k in ks if 4 <= k <= n // 4])
             for p in per_seed]
    band = bands.mean(kstar, tests=2)
    assert np.mean(kstar) - band <= 1.0 and np.mean(kstar) + band >= 0.5, (np.mean(kstar), band)
    assert min(k for k in ks if r[k] >= 0.95 * plateau) <= n               # the switch: where K reaches the width
    assert band < (0.9 / 0.5 - 1) / 4        # power: the wrong law 0.5K below n, 0.9n above (K* = 1.8 n) sits > 4 bands out


@functools.cache
def _k_slopes(n, first=0):
    """Over SETS seeds from ``first``, one seed per set."""
    lo = [k for k in (4, 8, 16, 32, 64, 128) if k <= n // 2]
    return Mean.of([log_slope(lo, [_direction(n, k, seed)[0] for k in lo]) for seed in range(first, first + SETS)])


def _branches():
    """The exponents of the rank along K of the engine's unsaturated and saturated entry branches (rank = n^2
    entry^2)."""
    entry = _entry(Orthogonal(rank=Mono.of(k=1)))
    return [2 * float(next(t for t in entry.terms if cond(t.get("k"))).get("k"))
            for cond in (lambda e: e > 0, lambda e: e == 0)]


K_OFFSET = listed("muon rank k offsets")


def test_rank_grows_like_the_unsaturated_branch_below_the_switch():
    """Below the switch the rank grows with K, not like the saturated branch: the slope over K = 4 .. n / 2 rejects the
    saturated exponent with power, and is the engine's unsaturated one at its recorded offset (`K_OFFSET`)."""
    below, above = _branches()
    mean = _k_slopes(256)
    assert mean.rejects(above, at=below), (mean, above, below)
    assert not slope_null.misses({"K": mean}, {"K": below}, K_OFFSET)


def _entry(orthogonal):
    return orthogonal.entry(Mono.of(gradient=1), Mono.of(width=1), Mono.of(width=1))


WIDTHS = [32, 64, 128, 256, 512]


@functools.cache
def _ray_curves(rho, first=0):
    """Over SETS seeds from ``first``, undamped (eps = 0): the normalisation's damping eps / |G|, |G| ~ n, would add its
    own width dependence."""
    return [[math.sqrt(_direction(n, max(1, round(n ** rho)), seed, eps=0.0)[0] / (n * n)) for n in WIDTHS]
            for seed in range(first, first + SETS)]


def _ray_exponents(rho):
    """The engine's entry exponent along K = width^rho, and the nearest exponent of the other rank regimes (one, the
    full width), None where there is none."""
    rank = Mono.of(width=F(rho).limit_denominator(4)) if rho > 0 else "one"
    engine = float(_entry(Orthogonal(rank=rank)).get("width"))
    others = {float(_entry(Orthogonal(rank=rank)).get("width")) for rank in ("one", Mono.of(width=1))} - {engine}
    return engine, min(others, key=lambda e: abs(e - engine)) if others else None


# the last slope (widths 256 .. 512) off the engine's exponent beyond the band, measured on held-out seeds
# (`_ray_curves(rho, SETS)`): `tests/known_misses.py`
RAY_OFFSETS = listed("muon rank ray offsets")


@pytest.mark.parametrize("rho", [0.0, 0.5, 1.0, 1.5])
def test_entry_slope_along_rays_is_the_engines_entry_exponent(rho):
    """RMS entry of the executed direction ~ width^(min(rho,1)/2 - 1) along K = width^rho: its last slope over widths
    32 .. 512, over independent seeds, rejects the nearest other rank regime (one, the full width) with power and is the
    engine's exponent at its recorded offset (`RAY_OFFSETS`)."""
    engine, other = _ray_exponents(rho)
    last = slope_null.windows(_ray_curves(rho), WIDTHS)[-1]
    if other is not None:
        assert last.rejects(other, at=engine), (last, engine, other)
    offsets = {rho: RAY_OFFSETS[rho]} if rho in RAY_OFFSETS else {}
    assert not slope_null.misses({rho: last}, {rho: engine}, offsets)


# ----- the fixed-depth Newton-Schulz branches ------------------------------------------------------------------------

KNEE = GAIN ** 2                                    # a flat rank-r spectrum reaches a^-K at r = a^(2K)
LINEAR = Chain(Orthogonal(branch="linear"), "muon")


ROUNDING = 64 * np.finfo(float).eps     # a bound on the float evaluation's rounding (8 u per Newton-Schulz step)


def _majorant_tail(s: float, terms: int) -> float:
    """A bound on |p_K(s) / (a^K s)| past its first ``terms`` (at most 3) terms in s^2: the same tail of the K-fold
    composition of a x + |b| x^3 + |c| x^5 (composing series of nonnegative coefficients majorises each coefficient),
    in exact rational arithmetic."""
    a, b, c = (F(abs(v)) for v in NEWTON_SCHULZ)
    x = y = F(s)
    head = (F(1), F(0), F(0))
    for _ in range(NEWTON_SCHULZ_STEPS):
        x = a * x + b * x ** 3 + c * x ** 5
        A, B, C = head
        head = (a * A, a * B + b * A ** 3, a * C + 3 * b * A * A * B + c * A ** 5)
    return float(x / (head[0] * y) - sum(h / head[0] * y ** (2 * j) for j, h in enumerate(head[:terms])))


def _lifted(values) -> int:
    return int(((values >= LO) & (values <= HI)).sum())


def test_flat_spectrum_is_polar_below_and_linear_above_the_absolute_crossover():
    polar = np.unique(np.round(np.logspace(0, math.log10(KNEE / 10), 400)))
    assert all(spectrum_status([r ** -0.5], [1.0]).polar_like for r in polar)
    ranks = np.logspace(math.log10(100 * KNEE), 9, 9)
    s = ranks ** -0.5
    p = newton_schulz_polynomial(s)
    assert not any(spectrum_status([x], [1.0]).polar_like for x in s)
    # the linear branch multiplies the spectrum by a^K, so p has s's own exponent in the rank within the polynomial's
    # derived remainder (`slope_null.bounded`), not the polar branch's flat one
    local = lambda values: np.diff(np.log(values)) / np.diff(np.log(ranks))     # noqa: E731
    deviations = [-math.log(1 - _majorant_tail(x, 1)) + ROUNDING for x in s]
    slope_null.bounded(ranks, p, local(s)[0], deviations, 0.0)
    # p / (a^K s) is 1 + c s^2 + e s^4 (`linear_cubic`, `linear_quintic`) within its tail past s^4, each bound below
    # half the quintic term (a quintic off by half itself fails)
    residual = p / (GAIN * s) - 1 - linear_cubic() * s ** 2 - linear_quintic() * s ** 4
    tail = np.array([_majorant_tail(x, 3) for x in s]) + ROUNDING
    assert np.all(np.abs(residual) <= tail) and np.all(tail < abs(linear_quintic()) * s ** 4 / 2), (residual, tail)


def test_dense_orthogonalise_is_the_quintic_on_singular_values_down_to_the_linear_branch():
    """orthogonalise(U diag(s) V^T) = U diag(p_K(s / |s|)) V^T, with the shipped polynomial, for a flat bulk and a tail
    below a^-K that it multiplies by a^K."""
    gen = torch.Generator().manual_seed(5)
    u = torch.linalg.qr(torch.randn(64, 48, generator=gen, dtype=D))[0]
    v = torch.linalg.qr(torch.randn(48, 48, generator=gen, dtype=D))[0]
    tail = torch.logspace(-7, -5, 16, dtype=D)
    s = torch.cat([torch.full((32,), math.sqrt((1 - tail.square().sum().item()) / 32), dtype=D), tail])
    out = u.T @ orthogonalise(u @ torch.diag(s) @ v.T, eps=0.0) @ v
    assert torch.allclose(out, torch.diag(newton_schulz_polynomial(s)), atol=1e-12)
    assert torch.allclose(torch.diag(out)[32:] / (GAIN * tail), 1 + linear_cubic() * tail ** 2, rtol=0, atol=1e-7)
    assert spectrum_status(s.numpy()).mapped_fraction == pytest.approx(32 / 48)


def test_linear_branch_keeps_mu_and_eps_and_raises_the_lr_by_root_counted_rank():
    """On a derived diffuse input law (`tp_models.dense_tanh_mlp`); a frame or a mean refuses it (`capture`)."""
    g = dense_tanh_mlp()
    geometry = param_geometry(g)
    polar, linear = derive_for(g, MUON), derive_for(g, LINEAR)
    polar_rules, linear_rules = parameterize(polar, MUON), parameterize(linear, LINEAR)
    grown = 0
    for name, param in g.params.items():
        if not param.is_matrix or polar_rules[name].lr is None:
            continue
        rank = Orthogonal().counted(geometry[name].read_fan_in, geometry[name].fan_out)
        assert linear.params[name].mu == polar.params[name].mu, name
        assert linear_rules[name].eps == polar_rules[name].eps, name
        assert linear_rules[name].lr == polar_rules[name].lr + rank / 2, name
        assert linear_rules[name].weight_decay == polar_rules[name].weight_decay - rank / 2, name
        branch = orthogonal_saturated_branch() if rank == ONE else ORTHOGONAL_LINEAR_BRANCH   # a fixed rank stays polar
        assert branch in linear.param_stated[name], name
        grown += rank != ONE
        assert linear.capture[name] == polar.capture[name], name      # the gradient's flat spectrum: same capture
    assert grown == 1
    for frame_or_mean in (M.mlp(depth=2), M.deep_transformer()):
        with pytest.raises(DerivationError, match="diffuse input law"):
            derive_for(frame_or_mean, LINEAR)
    linear = Orthogonal(branch="linear")
    for wrapped in (UnitRMS(linear, by="actual"), Grafted(Elementwise(), linear)):      # wrappers keep the need
        assert wrapped.input_law == Law.DIFFUSE
        with pytest.raises(DerivationError, match="diffuse input law"):
            derive_for(M.mlp(depth=2), Chain(wrapped))


@pytest.mark.parametrize("rho", [F(1, 2), F(1), F(2)])
def test_linear_branch_entries_do_not_depend_on_the_rank(rho):
    n = Mono.of(width=1)
    linear = Orthogonal(rank=Mono.of(width=rho), branch="linear").entry(Mono.of(gradient=1), n, n)
    polar = Orthogonal(rank=Mono.of(width=rho)).entry(Mono.of(gradient=1), n, n)
    assert linear == Mono.of(width=-1)
    assert polar - linear == Mono.of(width=min(rho, 1) / 2)
    for fixed_rank in ("one", ONE, ExactRank(ONE)):
        with pytest.raises(ValueError, match="only the polar branch"):
            Orthogonal(rank=fixed_rank, branch="linear")
        fixed = Orthogonal(rank=fixed_rank)
        assert orthogonal_saturated_branch() in fixed.assumes and fixed.input_law is None
        assert Orthogonal(branch="linear").at_rank(fixed_rank) == fixed
    geometry = param_geometry(_transformer_with_uses())["W_o"]
    assert Orthogonal(rank="auto", branch="linear").resolved(geometry) == Orthogonal(rank=ExactRank.reading(ONE))
    fixed_fans = Orthogonal(rank=Mono.of(width=1), branch="linear").resolved(param_geometry(M.mlp(2))["W_in"])
    assert fixed_fans.branch == "polar" and ORTHOGONAL_LINEAR_BRANCH not in fixed_fans.assumes


def test_linear_branch_refuses_shape_matched_rms():
    """The linear rule's RMS a^K / sqrt(rows cols) is executed only for min(rows, cols) >> a^(2K): below it the
    executed map is polar, ~sqrt(min(rows, cols)) / a^K away, so `UnitRMS(by="shape")` has nothing to divide by and
    does not execute (its exponents, read off `full_rank`'s entry under the linear premise, still derive)."""
    g = torch.randn(64, 64, generator=torch.Generator().manual_seed(0), dtype=D)
    executed = orthogonalise(g, eps=0.0).square().mean().sqrt().item()
    assert executed <= HI * Orthogonal().full_rank_rms(64, 64)    # muon_rank_cap (1): polar-sized
    assert executed < GAIN / 64 / 50                    # the linear rule's a^K / sqrt(rows cols) is ~60x it
    assert Orthogonal(branch="linear").full_rank_rms(64, 64) is None
    assert not UnitRMS(Orthogonal(branch="linear")).executable
    with pytest.raises(UnsupportedMeasurementError, match="no torch execution"):        # refused at execution
        UnitRMS(Orthogonal(branch="linear")).execute(g, {}, 1, None, 0.0)
    assert derive_for(dense_tanh_mlp(), Chain(UnitRMS(Orthogonal(branch="linear")))).params
    actual = UnitRMS(Orthogonal(branch="linear"), by="actual").execute(g, {}, 1, None, 0.0)
    assert actual.square().mean().sqrt().item() == pytest.approx(0.2)
    # a counted rank that is fixed at these fans resolves to polar, whose RMS the shape fixes
    shaped = UnitRMS(Orthogonal(rank=Mono.of(width=1), branch="linear"))
    assert shaped.resolved(param_geometry(M.mlp(2))["W_in"]).executable


@pytest.mark.parametrize("inner", [Orthogonal(branch="linear"), Orthogonal(rank=Mono.of(width=1), branch="linear"),
                                   Orthogonal(), Identity(memory_class=MemoryClass.FIXED)], ids=str)
def test_a_shape_rms_without_a_shape_fixed_rms_states_its_nominal_reading(inner):
    """`UnitRMS(by="shape")` derives over an inner whose resolved step has no shape-fixed RMS by reading rho off the
    full-rank entry; `NOMINAL_SHAPE_RMS` is stated on exactly those matrices, never on a vector (which runs the inner's
    vector rule, not divided by rho) and never by "actual". For Muon they are the matrices left on the linear branch."""
    graph = dense_tanh_mlp(hidden_bias=True)
    geometry = param_geometry(graph)
    assert any(g.vector for g in geometry.values())
    # the engine's own `full_rank_rms` probe; only the Orthogonal case below derives the set independently
    unfixed = {name for name, g in geometry.items()
               if not g.vector and inner.resolved(g).full_rank_rms(1, 1) is None}
    if isinstance(inner, Orthogonal):
        assert unfixed == {name for name, g in geometry.items() if not g.vector
                           and inner.resolved(g).branch == "linear"}
    for by, expected in (("shape", unfixed), ("actual", set())):
        d = derive_for(graph, Chain(UnitRMS(inner, by=by)))
        assert {name for name, stated in d.param_stated.items() if NOMINAL_SHAPE_RMS in stated} == expected, by
        assert (NOMINAL_SHAPE_RMS in d.stated) == bool(expected), by
    if inner == Orthogonal(branch="linear"):
        assert unfixed                      # not vacuous: a growing matrix keeps the linear branch


def test_whether_a_full_rank_rms_exists_does_not_depend_on_the_shape():
    """`UnitRMS` probes `full_rank_rms(1, 1)` for every shape: each executed transform (and its resolution at every
    parameter of a model, and the linear Muon branch) returns None at all shapes or at none."""
    from tensor_engine.calculus import executed_transforms
    shapes = ((1, 1), (3, 7), (64, 64), (512, 8), (10 ** 6, 10 ** 6))
    geometry = param_geometry(_transformer_with_uses())
    transforms = (*executed_transforms(), Orthogonal(branch="linear"), UnitRMS(Orthogonal(branch="linear")),
                  Orthogonal(rank="auto", branch="linear"))
    checked = 0
    for transform in transforms:
        for variant in (transform, *(transform.resolved(g) for g in geometry.values() if not g.vector)):
            assert len({variant.full_rank_rms(*shape) is None for shape in shapes}) == 1, variant
            checked += 1
    assert checked > len(transforms)


def test_momentum_history_rank_and_its_lifted_count():
    """After t steps the executed Nesterov-filtered gradient of B P outer products per step has rank t B P (fresh
    orthonormal directions reach the bound), but its geometric weights h_k (`momentum_filter`) lift only the lags
    with h_k / (||h|| sqrt(B P)) >= DELTA for sure and none with a^K times that below LO: the lifted count stops
    growing at k* lags, independent of t. Executed at B P = 1 and 2 (k* falls from one to the other) and on the
    polynomial at B P up to 64 (k* falls strictly). So `uses` needs no step count at a fixed momentum."""
    n, steps = 256, 128
    transform = Orthogonal()
    filt = transform.momentum_filter(None)

    def normalised(t, uses):
        h = torch.tensor(filt(np.arange(t)), dtype=D)
        return h / (h.norm() * math.sqrt(uses))
    gen = torch.Generator().manual_seed(3)
    left = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=D))[0]
    right = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=D))[0]
    lags = {}
    for bp in (1, 2):
        state, lifted = {}, {}
        for t in range(1, steps + 1):
            block = slice((t - 1) * bp, t * bp)
            out = transform.execute(left[:, block] @ right[:, block].T, state, t, None, 0.0)
            if t in (1, 50, 110, steps):
                sv = torch.linalg.svdvals(out)
                assert int((sv > 1e-10).sum()) == t * bp
                s = normalised(t, bp)
                lifted[t] = _lifted(sv)
                assert bp * int((s >= DELTA).sum()) <= lifted[t] <= bp * int((GAIN * s >= LO).sum())
        assert lifted[1] == bp and lifted[50] == 50 * bp
        assert lifted[110] == lifted[steps] < steps * bp
        lags[bp] = lifted[steps] // bp
    polynomial = [_lifted(newton_schulz_polynomial(normalised(1000, uses))) for uses in (1, 2, 4, 16, 64)]
    assert all(a > b for a, b in zip(polynomial, polynomial[1:]))
    assert lags[1] > lags[2] and [lags[1], lags[2]] == polynomial[:2]


@pytest.mark.parametrize("rank", ["one", "auto", ONE, Mono.of(width=1)])
def test_a_counted_rank_under_slow_memory_derives_along_the_graph_and_is_refused_along_the_horizon(rank):
    """The betas do not scale with the graph's axes, so a slow memory's lag lift is a constant there: the derivation
    is the fixed one's. Along batch and duration the clocks move the lift (`LAG_LIFT`), which the schedule does not
    derive: one shared refusal for every transform counting a rank under non-fixed memory, none at "full". A rank one
    is given on undeclared uses (the 8 declared refuse it, `check_rank_one`)."""
    graph = _transformer_with_uses(base_uses=None if rank in ("one", ONE) else 8)
    slow, fixed = Chain(Orthogonal(rank=rank, memory_class="slow")), Chain(Orthogonal(rank=rank))
    d = derive_for(graph, slow)
    assert {n: (r.mu, r.structure) for n, r in d.params.items()} == {
        n: (r.mu, r.structure) for n, r in derive_for(graph, fixed).params.items()}
    for counted in (slow, Chain(Kronecker(rank=rank)), Chain(Rotated(rank=rank))):
        assert counted.transform.memory_class == "slow"
        with pytest.raises(DerivationError, match="counts a rank R under slow memory"):
            parameterize(d if counted is slow else derive_for(graph, counted), counted, training=TrainingScale())
    full, undeclared = Chain(Kronecker()), _transformer_with_uses(base_uses=None)  # declared, "full" is read
    parameterize(derive_for(undeclared, full), full, training=TrainingScale())
    # a growing first-moment clock declared on the descriptor contradicts the fixed class wherever it is read
    growing = Chain(Orthogonal(rank=rank), "muon", memory_clocks=MemoryClocks(Mono.of(tokens=1), ONE))
    with pytest.raises(ValueError, match="first-moment clock D contradicts fixed memory"):
        parameterize(derive_for(graph, growing), growing, training=TrainingScale())
