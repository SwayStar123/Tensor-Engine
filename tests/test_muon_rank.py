"""Muon's rank regime derived from the graph (`calculus.Orthogonal(rank="auto")`, `ParamGeometry.uses`) and checked
against the executed Newton-Schulz direction (`newton_schulz.orthogonalise`), float64 on CPU, three seeds.

* The rank cap R of a flat update is the parameter's hard per-step outer-product count (batch x positions): with R
  fixed the update is the rank-one-like one, with R >> width the full-rank flat one, and the regime follows from
  min(R, fan_in, fan_out), the exponent algebra of `Orthogonal.entry`; no threshold is chosen.
* The executed direction obeys the proved rank cap (`claims.muon_batch.MUON_RANK_CAP`): ||O||_F^2 <= (121/100)^2 rank(G),
  and >= (17/25)^2 x the number of normalised singular values >= 1/500 (after >= 5 steps).
* The measured effective rank r_eff = ||O||_F^2 of G = A B^T (K independent uses, Gaussian) is within a factor 2 of
  min(K, n) at every K/n, saturates at K ~ n (the switch), and the entry slope along rays K = n^rho is the engine's
  rho/2 - 1 (rho <= 1), -1/2 beyond.
* The lr / eps table of a Muon hidden matrix does not depend on the regime (the rank only splits the same product
  between the entry scale and the gain); the regime shows in the stored update size mu.
"""
from __future__ import annotations

import math
from fractions import Fraction as F

import numpy as np
import pytest
import torch

from tensor_engine import Graph, Mono, MultiplierFree, derive_for, format_table, parameterize
from tensor_engine.calculus import MUON, Chain, Orthogonal
from tensor_engine.claims import MUON_RANK_CAP
from tensor_engine.exponents import ONE
from tensor_engine.newton_schulz import NEWTON_SCHULZ_STEPS, orthogonalise
from tensor_engine.param_geometry import param_geometry
from tensor_engine.model_zoo import models as M

D = torch.float64
AUTO = Chain(Orthogonal(rank="auto"), "muon")
ONE_RANK = Chain(Orthogonal(rank="one"), "muon")
SEEDS = (0, 1, 2)
DELTA, LO, HI = (float(MUON_RANK_CAP.value(k)) for k in ("delta", "lo", "hi"))


# ----- the derivation -----------------------------------------------------------------------------------------------

def _mu(graph, optimizer, name="W_o"):
    d = derive_for(graph, optimizer)
    return d, d.params[name].mu


def _transformer_with_uses(uses, positions=ONE):
    graph = M.deep_transformer(positions=positions)
    for op in graph.ops:
        if op.param is not None:
            op.attrs["uses"] = uses
    return graph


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
    with pytest.raises(ValueError, match="parameter 'weight'.*hard use counts.*incomparable"):
        param_geometry(graph)

    geometry = param_geometry(graph.along({"batch": F(1), "seq": F(1)}))["weight"]
    assert geometry.uses == Mono.of(t=1)
    assert Orthogonal(rank="auto").resolved(geometry).rank == Mono.of(t=1)


def test_auto_resolves_to_the_uses_and_fixed_uses_are_rank_one():
    g = M.deep_transformer(positions=Mono.of(width=2))
    for op in g.ops:
        if op.param is not None:
            op.attrs["uses"] = Mono.of(width=F(1, 2))
    geometry = param_geometry(g)["W_o"] if "W_o" in param_geometry(g) else next(
        v for k, v in param_geometry(g).items() if k.startswith("W_o"))
    resolved = Orthogonal(rank="auto").resolved(geometry)
    assert resolved.rank == Mono.of(width=F(1, 2))
    fixed = param_geometry(M.deep_transformer())
    assert Orthogonal(rank="auto").resolved(next(iter(fixed.values()))).rank == "one"
    assert Orthogonal(rank="auto").cap is None            # unresolved: uncapped, like "full"
    with pytest.raises(ValueError):
        Orthogonal(rank="best")


def test_auto_with_fixed_uses_equals_rank_one():
    graph = M.deep_transformer
    a, b = derive_for(graph(), AUTO), derive_for(graph(), ONE_RANK)
    assert {n: (r.mu, r.structure) for n, r in a.params.items()} == {n: (r.mu, r.structure) for n, r in b.params.items()}
    assert format_table(parameterize(a, AUTO, MultiplierFree())) == format_table(parameterize(b, ONE_RANK, MultiplierFree()))
    assert [s.name for s in a.stated] == [s.name for s in b.stated]       # no flat-spectrum assumption at rank one


@pytest.mark.parametrize("rho", [F(0), F(1, 4), F(1, 2), F(1), F(2)])
def test_stored_update_size_follows_min_of_uses_and_width(rho):
    """mu of a hidden matrix = sqrt(r / (fan_in fan_out)), r = min(R, width) with R = width^rho: width^(min(rho,1)/2 - 1)."""
    graph = lambda: _transformer_with_uses(Mono.of(width=rho), positions=Mono.of(width=2))
    explicit = Chain(Orthogonal(rank=Mono.of(width=rho)), "muon")
    d, mu = _mu(graph(), AUTO)
    assert mu == Mono.of(width=min(rho, 1) / 2 - 1)
    assert mu == _mu(graph(), explicit)[1]
    flat = rho > 0
    assert (d.params["W_o"].structure.value == "flat") == flat or rho == 0


@pytest.mark.parametrize("rho", [F(1, 2), F(2)])
def test_lr_and_eps_do_not_depend_on_the_rank_regime(rho):
    graph = lambda: _transformer_with_uses(Mono.of(width=rho), positions=Mono.of(width=2))
    tables = {name: format_table(parameterize(derive_for(graph(), opt), opt, MultiplierFree()))
              for name, opt in [("full", MUON), ("one", ONE_RANK), ("auto", AUTO)]}
    assert tables["auto"] == tables["full"] == tables["one"]


# ----- the executed Newton-Schulz direction ------------------------------------------------------------------------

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
    r = {k: np.mean([_direction(n, k, s)[0] for s in SEEDS]) for k in ks}
    for k in ks:
        assert 0.45 <= r[k] / min(k, n) <= 1.3, (k, r[k])               # r_eff ~ min(K, n) at every K / n
    plateau = np.mean([r[k] for k in ks if k >= 2 * n])
    assert all(abs(r[k] / plateau - 1) < 0.05 for k in ks if k >= 2 * n)     # saturated: independent of K
    ratio_small = np.mean([r[k] / k for k in ks if 4 <= k <= n // 4])
    assert abs(math.log(plateau / n / ratio_small)) < math.log(1.6)        # the two branches meet at K* = c2/c1 n
    kstar = min(k for k in ks if r[k] >= 0.95 * plateau)
    assert 0.5 <= kstar / n <= 1.0 + 1e-9, (kstar, n)                      # the switch: where K reaches the width
    # below the switch the rank grows like K, above it it does not
    lo = [k for k in ks if 4 <= k <= n // 2]
    assert abs(np.polyfit(np.log(lo), np.log([r[k] for k in lo]), 1)[0] - 1) < 0.15


@pytest.mark.parametrize("rho", [0.0, 0.5, 1.0, 1.5])
def test_entry_slope_along_rays_matches_the_engines_entry_exponent(rho):
    """RMS entry of the executed direction ~ width^(min(rho,1)/2 - 1) along K = width^rho."""
    widths = [32, 64, 128, 256]
    slopes = []
    for seed in SEEDS:
        vals = []
        for n in widths:
            r_eff, _, _ = _direction(n, max(1, round(n ** rho)), seed)
            vals.append(math.sqrt(r_eff / (n * n)))
        slopes.append(np.polyfit(np.log(widths), np.log(vals), 1)[0])
    engine = Orthogonal(rank=Mono.of(width=F(rho).limit_denominator(4)) if rho > 0 else "one").entry(
        Mono.of(gradient=1), Mono.of(width=1), Mono.of(width=1))
    assert abs(np.mean(slopes) - float(engine.get("width"))) < 0.1, (np.mean(slopes), engine)
    assert np.std(slopes) < 0.05
