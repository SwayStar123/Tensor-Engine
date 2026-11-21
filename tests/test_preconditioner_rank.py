"""Shampoo's and SOAP's gradient rank (`calculus.Kronecker` / `Rotated`, ``rank="auto"``): the shared reading
(`calculus.read_rank`) of r = min(R, b_in, b_out) at the declared base counts, and the executed statistics.

* R above both fans at the base reads "full", with its crossover; R below them reads its counted exponent.
  The lag lift is underived, so even a single fixed use reads flat. Undeclared counts refuse "auto".
* On a zoo transformer at batch x positions >> width, the executed L = G G^T (Shampoo) and SOAP's rotated second moment
  move with width as the derived eps exponent says, and not as the rank-one one does; at one example and position the
  rank-one exponent is the one that fits. float64 on CPU, 24 seeds.
"""
from __future__ import annotations

import copy
from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest
import torch

from tensor_engine import Mono, derive_for, format_table, parameterize
from tensor_engine.errors import DerivationError
from tensor_engine.assumptions import ExactRank, Structure
from tensor_engine.calculus import (DAMPING_ABOVE_ROUNDOFF, EIGENBASIS_DIAGONAL_GRADIENT, FLAT_GRADIENT_SPECTRUM,
                                    FULL_RANK_GRADIENT, LAG_LIFT, RANK_ONE_GRADIENT, RANK_READING, SHAMPOO, SHAMPOO2,
                                    SOAP, SPECTRUM_SIZED_EPS, Chain, counted_rank, read_rank)
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo import models as M
from tensor_engine.param_geometry import param_geometry
from tensor_engine.torch_model import GraphModel, Shape, loss_fn
from tests.cached import cache

from .rank_counts import with_base_counts

PRESETS = {"shampoo": SHAMPOO, "shampoo2": SHAMPOO2, "soap": SOAP}
HIDDEN = ("W_q0", "W_o0", "W_up1", "W_down1")
# a U V^T step (SOAP; Shampoo at e_left + e_right = 1/2) reads the spectrum for its eps only
SPECTRUM = {"shampoo": SPECTRUM_SIZED_EPS, "shampoo2": FLAT_GRADIENT_SPECTRUM, "soap": SPECTRUM_SIZED_EPS}
BASE = {"vocab": 1024, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 32}   # vocab above every width: see below


def _ranked(preset, rank):
    return Chain(replace(preset.transform, rank=rank), preset.name)


def _derived(graph, optimizer):
    d = derive_for(graph, optimizer)
    return d, parameterize(d, optimizer)


def _counted(base_uses, uses=None):
    """The zoo transformer at the base sizes `BASE`, every use counted ``base_uses`` at the base (growing like
    ``uses``)."""
    graph = M.transformer()
    if uses is not None:
        for op in graph.ops:
            if op.param is not None:
                op.attrs["uses"] = uses
    return with_base_counts(graph, BASE, base_uses)


@cache
def _rank_one_rules(name):
    return _derived(_counted(None), _ranked(PRESETS[name], "one"))[1]


def _crossovers_follow_the_reading(d, graph, transform):
    """Each hidden use's change row carries its parameter's reading's crossovers (`read_rank`, declared counts), lifted by
    none: Shampoo's filters are the param group's betas, SOAP has no per-lag response (`calculus.LAG_LIFT`). Step one's
    are exact (constant 1); past it R moves by an unknown factor, so a crossing it may move is unknown (crossover and
    constant None) and each step-one-only crossing has such a counterpart."""
    geometry = param_geometry(graph)
    for w in HIDDEN:
        expected = read_rank(geometry[w], transform).crossovers_at(w)
        assert set(expected) <= set(d.crossovers.get(("delta", w), ())), w
        assert {(c.regime, c.constant) for c in expected if c.crossover is not None} <= {("step one", 1.0),
                                                                                        ("any", 1.0)}, w
        assert all((c.regime, c.constant) == ("past step one", None) for c in expected if c.crossover is None), w
        assert {(c.axis, c.holds) for c in expected if c.regime == "step one"} <= {
            (c.axis, c.holds) for c in expected if c.regime == "past step one"}, w


def _same_where_expressible(graph, rules, explicit, transform):
    """The rules equal ``explicit``'s for every matrix whose reading a cap expresses ("full", "one", or a read rank no
    fan's exponent is below); each other's transform counts the read rank itself."""
    geometry = param_geometry(graph)
    readings = {w: read_rank(geometry[w], transform) for w, p in graph.params.items() if p.is_matrix}
    exact = {w for w, r in readings.items()
             if isinstance(r.rank, ExactRank) and counted_rank(r.rank.r, geometry[w].read_fan_in, geometry[w].fan_out)
             != r.rank.r}
    assert format_table({w: r for w, r in rules.items() if w not in exact}) == format_table(
        {w: r for w, r in explicit.items() if w not in exact})
    for w in exact:
        resolved = transform.resolved(geometry[w])
        assert counted_rank(resolved.cap, geometry[w].read_fan_in, geometry[w].fan_out) == readings[w].rank.r, w
    return exact


# ----- the derivation -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", PRESETS)
def test_uses_above_the_fans_read_full_rank_with_its_crossover(name):
    """R = 512 above every fan at the base (32): "full", stated, equal to an explicit "full"; the crossover is where
    the fans reach R (512 / 32 = 16x the base width), below which the derived exponents hold."""
    preset, graph = PRESETS[name], lambda: _counted(512)
    d, rules = _derived(graph(), _ranked(preset, "auto"))
    _, full = _derived(graph(), _ranked(preset, "full"))
    one = _rank_one_rules(name)      # declared, the counts refuse "one"
    # the unembedding and the embedding (a step reads 512 of its 1024 rows): the width side (32) below R and the
    # fixed vocab side: their rank grows with the width up to 16x
    assert _same_where_expressible(graph(), rules, full, _ranked(preset, "auto").transform) == {"unembed", "embed"}
    assert all(rules[w].eps != one[w].eps for w in HIDDEN)
    assert {FULL_RANK_GRADIENT, RANK_READING} <= set(d.stated) and RANK_ONE_GRADIENT not in d.stated
    assert all({FULL_RANK_GRADIENT, RANK_READING} <= set(d.param_stated[w]) for w in HIDDEN)
    assert all((DAMPING_ABOVE_ROUNDOFF in d.param_stated[w]) == (name == "soap") for w in HIDDEN)
    _crossovers_follow_the_reading(d, graph(), _ranked(preset, "auto").transform)
    for w in HIDDEN:
        (crossing,) = read_rank(param_geometry(graph())[w], SHAMPOO.transform).crossings
        g = param_geometry(graph())[w]
        assert (crossing.holds, crossing.ratio) == ("below", 512 / min(g.base_read_fan_in, g.base_fan_out))


@pytest.mark.parametrize("rho", [Mono.of(width=F(1, 2)), Mono.of(width=2)])
@pytest.mark.parametrize("name", PRESETS)
def test_uses_below_the_fans_read_the_use_count(name, rho):
    """R = 4 width^rho, below the fans at the base: R exactly, equal to an explicit ``rank=R`` where no fan grows slower
    (else the base regime, not min(R, fans) by exponents), nothing stated about a full or rank-one gradient at the
    hidden matrices, and the reading's crossovers."""
    preset, graph = PRESETS[name], lambda: _counted(4, rho)
    d, rules = _derived(graph(), _ranked(preset, "auto"))
    _, explicit = _derived(graph(), _ranked(preset, rho))
    _, full = _derived(_counted(None, rho), _ranked(preset, "full"))     # declared, "full" is read like "auto"
    _, one = _derived(_counted(None, rho), _ranked(preset, "one"))      # declared, the counts refuse "one"
    exact = _same_where_expressible(graph(), rules, explicit, _ranked(preset, "auto").transform)
    assert ("W_q0" in exact) == (rho == Mono.of(width=2))
    assert not {FULL_RANK_GRADIENT, RANK_ONE_GRADIENT} & {s for w in HIDDEN for s in d.param_stated[w]}
    assert RANK_READING in d.stated
    geometry = param_geometry(graph())
    _crossovers_follow_the_reading(d, graph(), _ranked(preset, "auto").transform)
    for w in HIDDEN:
        assert read_rank(geometry[w], SHAMPOO.transform).rank == ExactRank(rho)
        fans = geometry[w].fan_in.min(geometry[w].fan_out)
        counted = rho
        assert d.params[w].structure is Structure.FLAT
        assert (rules[w].eps == full[w].eps) == (counted == fans)
        assert (rules[w].eps == one[w].eps) == (counted == ONE)


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("uses", [1, 4])
def test_fixed_uses_below_the_fans_read_the_counted_rank(name, uses):
    """With underived lag lift, fixed uses give the flat spectrum and coefficients of an explicit fixed rank."""
    preset = PRESETS[name]
    rank = ExactRank(ONE)
    graph, auto = _counted(uses, ONE), _ranked(preset, "auto")
    d, rules = _derived(graph, auto)
    _, explicit = _derived(_counted(None, ONE), _ranked(preset, rank))
    assert format_table(rules) == format_table(explicit)
    for w in HIDDEN:
        reading = read_rank(d.params[w].geometry, auto.transform)
        assert (reading.rank, reading.base, d.params[w].structure) == (rank, uses, Structure.FLAT)
        assert {RANK_READING, LAG_LIFT, EIGENBASIS_DIAGONAL_GRADIENT, SPECTRUM[name]} <= set(d.param_stated[w])
        assert not {RANK_ONE_GRADIENT, FULL_RANK_GRADIENT} & set(d.param_stated[w])
        assert (DAMPING_ABOVE_ROUNDOFF in d.param_stated[w]) == (name == "soap")


@pytest.mark.parametrize("name", PRESETS)
def test_auto_refuses_undeclared_counts(name):
    with pytest.raises(DerivationError, match="rank 'auto': unknown base"):
        derive_for(M.transformer(), _ranked(PRESETS[name], "auto"))


@pytest.mark.parametrize("name", PRESETS)
def test_explicit_rank_one_is_stated_and_is_the_counted_rank_one(name):
    """rank="one" (Qiu et al.'s model) and a rank ONE state `RANK_ONE_GRADIENT` and derive the same rules (the claims'
    r = 1 case, `tests/test_claims_calculus.py`)."""
    preset = PRESETS[name]
    d, rules = _derived(M.transformer(), _ranked(preset, "one"))
    _, counted = _derived(M.transformer(), _ranked(preset, ONE))
    assert format_table(rules) == format_table(counted)
    assert RANK_ONE_GRADIENT in d.stated and FULL_RANK_GRADIENT not in d.stated


# ----- the executed statistics ------------------------------------------------------------------------------------------

WIDTHS = (32, 64, 128)
SEEDS = range(24)
BETAS = (0.9, 0.99)
TOLERANCE = 0.3


def _gradient(graph, d, rules, width, seed, batch, seq, name):
    """The stored gradient of ``name`` (rows = its out dims) after one backward pass on random tokens."""
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width / WIDTHS[0]}, {})).double()
    gen = torch.Generator().manual_seed(1000 + seed)
    tokens, targets = (torch.randint(0, BASE["vocab"], (batch, seq), generator=gen) for _ in range(2))
    (logits,), _ = model(tokens)
    loss_fn([logits], targets).backward()
    grad = model.params[f"{name}__0"].grad          # its one layer's stored tensor
    return grad.reshape(-1, grad.shape[-1])


# the values the damping is compared with in the transform's own first-step state (bias-corrected): Shampoo adds eps to
# the eigenvalues of L, SOAP to the rotated gradient's root second moment
SCALES = {"shampoo": lambda state: torch.linalg.eigvalsh(state["L"] / (1 - BETAS[1])),
          "soap": lambda state: (state["v"] / (1 - BETAS[1])).sqrt().flatten()}


def _executed_scale(name, transform, G):
    """The typical nonzero such value: the median over the gradient's numerical rank."""
    state = {}
    transform.execute(G, state, 1, BETAS, 1e-30)
    rank = int(torch.linalg.matrix_rank(G))
    return SCALES[name](state).sort(descending=True).values[:rank].median().item()


def _slopes(name, optimizer, graph, d, rules, batch, seq, param="W_up1"):
    """Per seed, the width slope of the executed scale under ``optimizer``'s derived parameterisation."""
    transform = optimizer.transform_for(graph.params[param], param_geometry(graph)[param])
    scales = [[_executed_scale(name, transform, _gradient(graph, d, rules, width, seed, batch, seq, param))
               for width in WIDTHS] for seed in SEEDS]
    return np.array([np.polyfit(np.log(WIDTHS), np.log(row), 1)[0] for row in scales])


@pytest.mark.parametrize("name", ["shampoo", "soap"])
@pytest.mark.parametrize("batch,seq,other", [(8, 64, "one"), (1, 1, "full")])
def test_executed_statistics_follow_the_derived_eps(name, batch, seq, other):
    """At 512 uses the full-rank eps exponent fits and the rank-one exponent is rejected; at one use the fixed-rank
    exponent fits and the stated full-rank exponent is rejected. The vocabulary is larger than every width."""
    optimizer, rejected = (_ranked(PRESETS[name], r) for r in ("auto", other))
    counted = _counted(batch * seq)
    d, rules = _derived(counted, optimizer)
    samples = _slopes(name, optimizer, counted, d, rules, batch, seq)
    predicted = float(rules["W_up1"].eps.get("width"))
    stated = copy.deepcopy(counted)
    stated.base_uses.clear()
    wrong = float(_derived(stated, rejected)[1]["W_up1"].eps.get("width"))
    if other == "full":
        assert format_table(_derived(counted, rejected)[1]) == format_table(rules)
    standard_error = samples.std(ddof=1) / np.sqrt(len(samples))
    assert abs(samples.mean() - predicted) + 2.2 * standard_error < TOLERANCE, (samples.mean(), predicted)
    assert abs(samples.mean() - wrong) - 2.2 * standard_error > TOLERANCE, (samples.mean(), wrong)
