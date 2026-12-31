"""Shampoo's and SOAP's gradient rank (`calculus.Kronecker` / `Rotated`, ``rank="auto"``): the shared reading
(`calculus.read_rank`) of r = min(R, b_in, b_out) in the limit at the declared base counts.

* A fixed R is the rank in the limit, above the fans at the base too, holding past where they reach it; R growing
  slower than the fans reads its counted exponent, faster reads "full" past its crossover. The lag lift is underived,
  so even a single fixed use reads flat. Undeclared counts refuse "auto".
"""
from __future__ import annotations

import copy
from dataclasses import replace
from fractions import Fraction as F

import pytest
import torch

from tensor_engine import Graph, Mono, derive_for, format_table, parameterize, trace
from tensor_engine.parameterization import COEFFICIENTS
from tensor_engine.errors import DerivationError
from tensor_engine.assumptions import ExactRank, Structure
from tensor_engine.calculus import (DAMPING_ABOVE_ROUNDOFF, EIGENBASIS_DIAGONAL_GRADIENT, FLAT_GRADIENT_SPECTRUM,
                                    FULL_RANK_GRADIENT, LAG_LIFT, RANK_ONE_GRADIENT, RANK_READING, SHAMPOO, SHAMPOO2,
                                    SOAP, SPECTRUM_SIZED_EPS, Assignment, Chain, counted_rank, read_rank)
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo import models as M
from tensor_engine.param_geometry import param_geometry

from .rank_counts import with_base_counts

PRESETS = {"shampoo": SHAMPOO, "shampoo2": SHAMPOO2, "soap": SOAP}
HIDDEN = ("W_q0", "W_o0", "W_up1", "W_down1")
# a U V^T step (SOAP; Shampoo at e_left + e_right = 1/2) reads the spectrum for its eps only
SPECTRUM = {"shampoo": SPECTRUM_SIZED_EPS, "shampoo2": FLAT_GRADIENT_SPECTRUM, "soap": SPECTRUM_SIZED_EPS}
BASE = {"vocab": 1024, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 32}   # vocab above every width: see below
VOCAB_CAPPED = {"W_q0", "W_k0", "W_v0"}   # growing fans on position-wise reads of the fixed vocabulary


WIDE = Mono.of(width=1)    # a declared cap growing like the fans: the full-rank exponents, past any vocabulary cap


def _ranked(preset, rank):
    return Chain(replace(preset.transform, rank=rank), preset.name)


def _ranked_with_vocab_cap(preset, rank):
    return Assignment([(lambda p, g: p.name in VOCAB_CAPPED, _ranked(preset, ExactRank(ONE)), None),
                       (lambda p, g: True, _ranked(preset, rank), None)], preset.name)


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


def _coefficients(rules):
    """Each rule's coefficients: a reading's rules equal a declared rank's but alone carry its crossovers
    (`parameterization.rank_crossovers`)."""
    return {name: [getattr(r, c) for c in COEFFICIENTS] for name, r in rules.items()}


# ----- the derivation -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", PRESETS)
def test_fixed_uses_above_the_fans_hold_their_fixed_rank_past_the_crossover(name):
    """R = 512 fixed, above every fan at the base (32): the fixed rank in the limit, as for fewer uses
    (`test_fixed_uses_read_the_counted_rank`), holding above where the fans reach R, 512 / 32 = 16x the base width.
    Below it is the crossover's full-rank side, whose eps (a cap ~ width, `WIDE`) differs at every hidden matrix."""
    preset, graph = PRESETS[name], _counted(512)
    auto = _ranked(preset, "auto")
    d, rules = _derived(graph, auto)
    # Declaring "full" with the same counts also resolves through the shared reading.
    assert format_table(rules) == format_table(_derived(graph, _ranked(preset, "full"))[1])
    _, full = _derived(_counted(None), _ranked(preset, WIDE))
    assert all(rules[w].eps != full[w].eps for w in HIDDEN)
    assert _coefficients(rules) == _coefficients(_derived(_counted(None), _ranked(preset, ExactRank(ONE)))[1])
    assert RANK_READING in d.stated and not {FULL_RANK_GRADIENT, RANK_ONE_GRADIENT} & set(d.stated)
    _crossovers_follow_the_reading(d, graph, auto.transform)
    geometry = param_geometry(graph)
    one = _ranked(preset, "one").transform
    for w, param in graph.params.items():
        if param.is_matrix:
            g = geometry[w]
            read = auto.transform_for(param, g)
            assert read.cap == ExactRank(ONE)
            assert counted_rank(read.cap, g.read_fan_in, g.fan_out) == ONE
    for w in HIDDEN:
        g = geometry[w]
        read = auto.transform_for(graph.params[w], g)
        # Fixed rank and rank one give the same damping exponent at a common gradient scale.
        fans = (g.read_fan_in, g.fan_out)
        assert read.eps(ONE, *fans) == one.eps(ONE, *fans)
        stated = set(d.param_stated[w])
        assert {RANK_READING, LAG_LIFT, EIGENBASIS_DIAGONAL_GRADIENT, SPECTRUM[name]} <= stated
        assert not {FULL_RANK_GRADIENT, RANK_ONE_GRADIENT} & stated
        assert d.params[w].structure is Structure.FLAT
        assert read_rank(g, auto.transform).base == min(512, g.base_read_fan_in, g.base_fan_out)
        assert (DAMPING_ABOVE_ROUNDOFF in stated) == (name == "soap")
        (crossing,) = read_rank(g, auto.transform).crossings
        base_fan = min(g.base_read_fan_in, g.base_fan_out)
        assert (crossing.holds, crossing.ratio, crossing.other) == ("above", 512 / base_fan, 1)


# Shampoo shares SOAP's spectrum statement and Shampoo2's reading; it is read above the fans, at fixed uses and on Llama
RANKED = ("shampoo2", "soap")


@pytest.mark.parametrize("name", RANKED)
def test_uses_below_the_fans_read_the_use_count(name):
    """R = 4 width^(1/2), below the fans at the base and in the limit: R exactly, a hidden matrix's rules those of an
    explicit ``rank=R`` on undeclared counts (the fixed vocabulary V = 1024's where a matrix reads its tokens
    position-wise, W_q0: V is below R in the limit), nothing stated about a full or rank-one gradient at the hidden
    matrices, and the reading's crossovers."""
    rho = Mono.of(width=F(1, 2))
    preset, graph = PRESETS[name], _counted(4, rho)
    d, rules = _derived(graph, _ranked(preset, "auto"))
    undeclared = _counted(None, rho)
    _, explicit = _derived(undeclared, _ranked_with_vocab_cap(preset, rho))
    full, one = (_derived(undeclared, _ranked(preset, rank))[1] for rank in (WIDE, "one"))
    assert _coefficients(rules) == _coefficients(explicit)
    assert not {FULL_RANK_GRADIENT, RANK_ONE_GRADIENT} & {s for w in HIDDEN for s in d.param_stated[w]}
    assert RANK_READING in d.stated
    geometry = param_geometry(graph)
    _crossovers_follow_the_reading(d, graph, _ranked(preset, "auto").transform)
    for w in HIDDEN:
        capped = w in VOCAB_CAPPED
        assert (geometry[w].input_set is not None) == capped
        assert read_rank(geometry[w], SHAMPOO.transform).rank == (ExactRank(ONE) if capped else ExactRank(rho))
        assert d.params[w].structure is Structure.FLAT
        if not capped:
            assert rules[w].eps != full[w].eps and rules[w].eps != one[w].eps


@pytest.mark.parametrize("name", RANKED)
def test_uses_growing_faster_than_the_fans_read_full_past_their_crossover(name):
    """R = 4 width^2, below the fans (32) at the base, past them from 32 / 4 = 8x: "full" in the limit, the rules of a
    cap ~ width (`WIDE`), holding above that crossover; a hidden matrix reading the fixed vocabulary's tokens
    position-wise (W_q0: V = 1024) reads V's fixed rank instead, holding above where the fans reach it."""
    rho = Mono.of(width=2)
    preset, graph = PRESETS[name], _counted(4, rho)
    d, rules = _derived(graph, _ranked(preset, "auto"))
    undeclared = _counted(None, rho)
    _, explicit = _derived(undeclared, _ranked_with_vocab_cap(preset, WIDE))
    _, one = _derived(undeclared, _ranked(preset, "one"))
    assert _coefficients(rules) == _coefficients(explicit)
    assert RANK_READING in d.stated
    _crossovers_follow_the_reading(d, graph, _ranked(preset, "auto").transform)
    geometry = param_geometry(graph)
    capped = {w for w in HIDDEN if geometry[w].input_set is not None}
    assert capped == {"W_q0"}
    for w in HIDDEN:
        g = geometry[w]
        reading = read_rank(g, SHAMPOO.transform)
        base_fan = min(g.base_read_fan_in, g.base_fan_out)
        stated = set(d.param_stated[w])
        assert {RANK_READING, EIGENBASIS_DIAGONAL_GRADIENT, SPECTRUM[name]} <= stated
        assert d.params[w].structure is Structure.FLAT and RANK_ONE_GRADIENT not in stated
        assert (FULL_RANK_GRADIENT in stated) == (w not in capped)
        assert (DAMPING_ABOVE_ROUNDOFF in stated) == (name == "soap")
        floors = [(c.axis, c.holds, c.crossover) for c in d.crossovers.get(("delta", w), ())
                  if c.tensor == w and c.claim == DAMPING_ABOVE_ROUNDOFF.name]
        assert floors == ([("width", "below", None)] if name == "soap" and w not in capped else [])
        if w in capped:
            assert reading.rank == ExactRank(ONE) and [(c.holds, c.ratio, c.other) for c in reading.crossings] == [
                ("above", g.input_set[1] / base_fan, 1)]
            continue
        (crossing,) = reading.crossings
        assert reading.rank == "full" and rules[w].eps != one[w].eps
        assert (crossing.holds, crossing.ratio, crossing.other) == ("above", base_fan / 4, 2)


@pytest.mark.parametrize("name, uses", [("shampoo", 1), ("shampoo2", 1), ("shampoo2", 4), ("soap", 1), ("soap", 4)])
def test_fixed_uses_read_the_counted_rank(name, uses):
    """With underived lag lift, fixed uses below the fans, even one, give the flat spectrum and coefficients of an
    explicit fixed rank (above the fans: `test_fixed_uses_above_the_fans_hold_their_fixed_rank_past_the_crossover`)."""
    preset = PRESETS[name]
    rank = ExactRank(ONE)
    graph, auto = _counted(uses, ONE), _ranked(preset, "auto")
    d, rules = _derived(graph, auto)
    _, explicit = _derived(_counted(None, ONE), _ranked(preset, rank))
    assert _coefficients(rules) == _coefficients(explicit)
    for w in HIDDEN:
        reading = read_rank(d.params[w].geometry, auto.transform)
        g = d.params[w].geometry
        assert (reading.rank, reading.base, d.params[w].structure) == (
            rank, min(uses, g.base_read_fan_in, g.base_fan_out), Structure.FLAT)
        assert {RANK_READING, LAG_LIFT, EIGENBASIS_DIAGONAL_GRADIENT, SPECTRUM[name]} <= set(d.param_stated[w])
        assert not {RANK_ONE_GRADIENT, FULL_RANK_GRADIENT} & set(d.param_stated[w])
        assert (DAMPING_ABOVE_ROUNDOFF in d.param_stated[w]) == (name == "soap")


def _llama():
    """The release Llama (GQA: wk, wv have n / 4 rows; QK-norm) traced as the demos trace it, at widths 256 and 512 and
    depths 1 and 2 on 8 x 32 = 256 tokens per step, a vocabulary above every width."""
    from experiments.models.llama import Llama
    torch.manual_seed(0)
    return trace(lambda **sizes: Llama(**sizes, vocab=1024, seq=32, head_dim=64, qk_norm=True, mixers=("attention",)),
                 lambda model: (torch.randint(0, 1024, (8, 32)),), None, {"idx": "BT"},
                 axes={"width": (256, 512), "depth": (1, 2)}).graph


def test_llama_kv_projections_read_the_fixed_token_count_past_their_fan_out():
    """A blind Llama preconditioner case: wk / wv's fan-out (64, 128 at the trace widths) is below the 256 tokens per
    step at every
    trace width, but the fixed token count is their gradient's rank in the limit. Shampoo's eps there is an explicit
    fixed rank's, as at wq (whose fans reach the token count), not the full-rank one the trace widths alone read, and
    the reading reports where its regime starts: 256 / 64 = 4x the base width."""
    graph = _llama()
    d, rules = _derived(graph, SHAMPOO)         # traced counts: "full" is read like "auto"
    undeclared = copy.deepcopy(graph)
    undeclared.base_uses.clear()
    fixed, full = (_derived(undeclared, optimizer)[1] for optimizer in (_ranked(SHAMPOO, ExactRank(ONE)), SHAMPOO))
    geometry = param_geometry(graph)
    queries = [name for name in rules if name.endswith("mixer.wq.weight")]
    kv = [name for name in rules if name.endswith(("mixer.wk.weight", "mixer.wv.weight"))]
    assert len(kv) == 2 * len(queries) > 0
    for name in kv:
        g = geometry[name]
        assert g.base_fan_out < g.base_uses <= g.base_read_fan_in
        assert rules[name].eps == fixed[name].eps != full[name].eps
        assert rules[name].eps == rules[name.replace(name.split(".")[-2], "wq")].eps
        (crossing,) = read_rank(g, SHAMPOO.transform).crossings
        assert (crossing.axis, crossing.holds, crossing.ratio) == ("width", "above", g.base_uses / g.base_fan_out)
        assert RANK_READING in d.param_stated[name] and FULL_RANK_GRADIENT not in d.param_stated[name]


@pytest.mark.parametrize("name", PRESETS)
def test_a_fan_fixed_below_the_token_count_stays_the_rank(name):
    """Negative control: a head with a fixed fan-out of 8 below 512 fixed uses per step reads its fan-out ("full") at
    every width, with no crossover: the fixed fan is the smaller term in the limit too, and its rules are an explicit
    "full"'s."""
    graph = Graph(uses=ONE)
    d_model, classes = graph.dim("d", width=1, base_size=32), graph.dim("classes", base_size=8)
    graph.loss(graph.linear(graph.act(graph.input("x", d_model, encoding="dense"), "tanh", name="h"), classes, "head",
                            base_uses=512))
    geometry = param_geometry(graph)["head"]
    reading = read_rank(geometry, PRESETS[name].transform)
    expected = ("full", 8, (("width", reading.terms[2]),), ())
    assert (reading.rank, reading.base, reading.limits, reading.crossings) == expected
    assert reading.terms[2].input == "fan_out"
    undeclared = copy.deepcopy(graph)
    undeclared.base_uses.clear()
    assert _coefficients(_derived(graph, _ranked(PRESETS[name], "auto"))[1]) == _coefficients(
        _derived(undeclared, _ranked(PRESETS[name], "full"))[1])


@pytest.mark.parametrize("name", PRESETS)
def test_auto_refuses_undeclared_counts(name):
    with pytest.raises(DerivationError, match="rank 'auto': unknown base"):
        derive_for(M.transformer(), _ranked(PRESETS[name], "auto"))


@pytest.mark.parametrize("name", ["shampoo", "soap"])     # one Kronecker, one Rotated
def test_explicit_rank_one_is_stated_and_is_the_counted_rank_one(name):
    """rank="one" (Qiu et al.'s model) and a rank ONE state `RANK_ONE_GRADIENT` and derive the same rules (the claims'
    r = 1 case, `tests/test_claims_calculus.py`)."""
    preset = PRESETS[name]
    d, rules = _derived(M.transformer(), _ranked(preset, "one"))
    _, counted = _derived(M.transformer(), _ranked(preset, ONE))
    assert format_table(rules) == format_table(counted)
    assert RANK_ONE_GRADIENT in d.stated and FULL_RANK_GRADIENT not in d.stated
