"""Shampoo's and SOAP's gradient rank (`calculus.Kronecker` / `Rotated`, ``rank="auto"``): derived from the graph's use
count where it grows, stated where the graph does not fix it, and checked against the executed statistics.

* A use count fixed along every scaling axis reads "full", stated (`FULL_RANK_GRADIENT`); a growing one is the rank R,
  with the regime from r = min(R, b_in, b_out); an explicit "one" is Qiu et al.'s rank-one model, stated.
* On a zoo transformer at batch x positions >> width, the executed L = G G^T (Shampoo) and SOAP's rotated second moment
  move with width as the derived eps exponent says, and not as the rank-one one does; at one example and position the
  rank-one exponent is the one that fits. float64 on CPU, 24 seeds.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest
import torch

from tensor_engine import Mono, derive_for, format_table, parameterize
from tensor_engine.assumptions import Structure
from tensor_engine.calculus import FULL_RANK_GRADIENT, RANK_ONE_GRADIENT, SHAMPOO, SHAMPOO2, SOAP, Chain
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo import models as M
from tensor_engine.param_geometry import param_geometry
from tensor_engine.torch_model import GraphModel, Shape, loss_fn

PRESETS = {"shampoo": SHAMPOO, "shampoo2": SHAMPOO2, "soap": SOAP}
HIDDEN = ("W_q0", "W_o0", "W_up1", "W_down1")


def _ranked(preset, rank):
    return Chain(replace(preset.transform, rank=rank), preset.name)


def _derived(graph, optimizer):
    d = derive_for(graph, optimizer)
    return d, parameterize(d, optimizer)


def _with_uses(uses):
    graph = M.transformer()
    for op in graph.ops:
        if op.param is not None:
            op.attrs["uses"] = uses
    return graph


# ----- the derivation -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", PRESETS)
def test_fixed_use_count_reads_full_rank_stated(name):
    preset = PRESETS[name]
    d, rules = _derived(M.transformer(), preset)
    _, full = _derived(M.transformer(), _ranked(preset, "full"))
    _, one = _derived(M.transformer(), _ranked(preset, "one"))
    assert format_table(rules) == format_table(full)
    assert all(rules[w].eps != one[w].eps for w in HIDDEN)
    assert FULL_RANK_GRADIENT in d.stated and RANK_ONE_GRADIENT not in d.stated
    assert all(FULL_RANK_GRADIENT in d.param_stated[w] for w in HIDDEN)


@pytest.mark.parametrize("rho", [Mono.of(width=F(1, 2)), Mono.of(width=2)])
@pytest.mark.parametrize("name", PRESETS)
def test_growing_use_count_is_the_rank(name, rho):
    """R = width^rho: equal to an explicit ``rank=R``, nothing stated about the rank, and the regime is min(R, fans):
    the full-rank tables where R reaches both fans, neither full nor rank one between."""
    preset, graph = PRESETS[name], lambda: _with_uses(rho)
    d, rules = _derived(graph(), preset)
    _, explicit = _derived(graph(), _ranked(preset, rho))
    _, full = _derived(graph(), _ranked(preset, "full"))
    _, one = _derived(graph(), _ranked(preset, "one"))
    assert format_table(rules) == format_table(explicit)
    assert FULL_RANK_GRADIENT not in d.stated and RANK_ONE_GRADIENT not in d.stated
    geometry = param_geometry(graph())
    for w in HIDDEN:
        fans = geometry[w].fan_in.min(geometry[w].fan_out)
        counted = fans.min(rho)
        assert d.params[w].structure is Structure.FLAT
        assert (rules[w].eps == full[w].eps) == (counted == fans)
        assert (rules[w].eps == one[w].eps) == (counted == ONE)


@pytest.mark.parametrize("name", PRESETS)
def test_explicit_rank_one_is_stated_and_is_the_counted_rank_one(name):
    """rank="one" (Qiu et al.'s model) states `RANK_ONE_GRADIENT`, and its rules are those of the general counted-rank
    path at R = 1 (the claims' r = 1 case, `tests/test_claims_calculus.py`)."""
    preset = PRESETS[name]
    d, rules = _derived(M.transformer(), _ranked(preset, "one"))
    _, counted = _derived(M.transformer(), _ranked(preset, ONE))
    assert format_table(rules) == format_table(counted)
    assert RANK_ONE_GRADIENT in d.stated and FULL_RANK_GRADIENT not in d.stated


# ----- the executed statistics ------------------------------------------------------------------------------------------

BASE = {"vocab": 1024, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 32}   # vocab above every width: see below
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


def _slopes(name, optimizer, batch, seq, param="W_up1"):
    """Per seed, the width slope of the executed scale under ``optimizer``'s derived parameterisation."""
    graph = M.transformer()
    d, rules = _derived(graph, optimizer)
    transform = optimizer.transform_for(graph.params[param], param_geometry(graph)[param])
    scales = [[_executed_scale(name, transform, _gradient(graph, d, rules, width, seed, batch, seq, param))
               for width in WIDTHS] for seed in SEEDS]
    return np.array([np.polyfit(np.log(WIDTHS), np.log(row), 1)[0] for row in scales])


@pytest.mark.parametrize("name", ["shampoo", "soap"])
@pytest.mark.parametrize("batch,seq,rank,other", [(8, 64, "auto", "one"), (1, 1, "one", "auto")])
def test_executed_statistics_follow_the_derived_eps(name, batch, seq, rank, other):
    """batch x positions = 512 above every width (32..128; a fixed count, so "auto" reads the stated "full"): the
    derived eps exponent fits and the rank-one one is rejected; one example at one position: the reverse. The inputs
    come from a vocabulary larger than every width: a fixed-size input set bounds the gradient's rank too, which the
    use count does not see."""
    optimizer, rejected = (_ranked(PRESETS[name], r) for r in (rank, other))
    samples = _slopes(name, optimizer, batch, seq)
    predicted, wrong = (float(_derived(M.transformer(), o)[1]["W_up1"].eps.get("width")) for o in (optimizer, rejected))
    standard_error = samples.std(ddof=1) / np.sqrt(len(samples))
    assert abs(samples.mean() - predicted) + 2.2 * standard_error < TOLERANCE, (samples.mean(), predicted)
    assert abs(samples.mean() - wrong) - 2.2 * standard_error > TOLERANCE, (samples.mean(), wrong)
