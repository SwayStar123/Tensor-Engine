"""Width slopes of the shipped Lipschitz weight norms at init and after Adam steps."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tensor_engine import lipschitz as L, lipschitz_growth as G
from tensor_engine.liveness import liveness
from tensor_engine.model_zoo import models
from tensor_engine.primitives import of
from tensor_engine.torch_model import param_groups
from tensor_engine.validate import draw_inputs

from . import slope_null
from .cached import cache
from .known_misses import listed
from .lipschitz_harness import HEADS, SEQ, _adam_setup, _logits, build
from .slope_null import SETS, Mean

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    "test_weight_scales_at_the_band_edge",
    "test_weight_scales_match_the_measured_norms",
})


NORM_CASES = {"mlp": (models.mlp, None), "gpt": (models.gpt, HEADS)}
NORM_RATIOS = (16, 32)
NORM_STEPS = (((1, 2), 1), ((4, SEQ), 3))
STEPS_PART = 2      # the change three steps make: the step part bounds it


def _norm_model(name, ratio, seed):
    builder, base = NORM_CASES[name]
    graph, d, rules = _adam_setup(builder)
    return build(graph, base, derivation=d, rules=rules, seed=seed, ratios={"width": float(ratio)})


@cache
def _norm_geometry(name, ratio):
    """Symbolic certificate and structurally dead parameters at each batch shape."""
    model = _norm_model(name, ratio, 0)
    certificate = L.certify(model, SEQ)
    # These graphs have value-independent tapes. Liveness reads their shapes and treats graph input entries as varying.
    dead = {samples: frozenset(liveness(model, inputs=draw_inputs(model, *samples)).dead)
            for samples, _ in NORM_STEPS}
    return certificate, dead


def _norm_changes(name, seed, *, read_sizes=False):
    """At each width, measure the init norm and the changes from the aligned step and the three-step run."""
    init, aligned, many = [], [], []
    sizes = {}
    for ratio in NORM_RATIOS:
        certificate, dead = _norm_geometry(name, ratio)
        model = _norm_model(name, ratio, seed)
        uses = {s: (op, layer, model.used_parameter(op, layer).detach().clone())
                for s, (_, op, layer) in certificate.weights.items()}
        init.append({s: of(op).weight_norm(op, w, model.ctx) for s, (op, _, w) in uses.items()})
        if read_sizes and ratio == NORM_RATIOS[-1]:
            sizes = {s: (w.numel(), bool((w == w.flatten()[0]).all())) for s, (_, _, w) in uses.items()}
        for (samples, count), measured in zip(NORM_STEPS, (aligned, many), strict=True):
            if measured is many:
                model = _norm_model(name, ratio, seed)
            opt = torch.optim.Adam(param_groups(model, 1e-2, 1e-8, base_betas=(0.9, 0.99)))
            inputs = draw_inputs(model, *samples)
            for _ in range(count):
                opt.zero_grad()
                _logits(model, inputs).pow(2).mean().backward()
                opt.step()
            measured.append({s: of(op).weight_norm(op, model.used_parameter(op, layer).detach() - w, model.ctx)
                             for s, (op, layer, w) in uses.items() if certificate.weights[s][0] not in dead[samples]})
            del opt, model
        del uses
    return sizes, (init, aligned, many)


def _norm_rows(name, first, count):
    """{(part, symbol): (last log-slopes, one per initialisation first .. first + count - 1, `weight_scales`' exponent,
    the use's (entry count, constant at init) at the last width)} of the live, nonzero parts: 0 the init norm, 1 one
    aligned Adam step, `STEPS_PART`."""
    sizes, initial = _norm_changes(name, first, read_sizes=True)
    runs = [initial]
    runs.extend(_norm_changes(name, seed)[1] for seed in range(first + 1, first + count))
    certificate, _ = _norm_geometry(name, NORM_RATIOS[-1])
    _, d, _ = _adam_setup(NORM_CASES[name][0])
    init_scales = G.weight_scales(certificate, d, steps=False)
    step_scales = G.weight_scales(certificate, d, init=False)
    out = {}
    for part, scales in enumerate((init_scales, step_scales, step_scales)):
        for s, scale in scales.scales.items():
            assert not isinstance(scale, str), (s, scale)
            measured = [run[part] for run in runs]
            if s not in measured[0][-1]:
                continue                                          # dead: no step
            if scale is None:
                assert all(m[-1][s] == 0 for m in measured), s
                continue
            slopes = [math.log(m[-1][s] / m[-2][s]) / math.log(NORM_RATIOS[-1] / NORM_RATIOS[-2]) for m in measured]
            out[part, s] = np.array(slopes), float(scale.get("width")), sizes[s]
    return out


def _rounding(slopes, size) -> float | None:
    """The float64 rounding bound on a last slope (a norm summing ``size`` entries errs by at most size eps relative,
    Higham's summation bound; a slope between two widths by twice that over the log of their ratio) when ``slopes``
    agree across initialisations within it, else None."""
    bound = 2 * size * np.finfo(np.float64).eps / math.log(NORM_RATIOS[-1] / NORM_RATIOS[-2])
    return bound if float(np.ptp(slopes)) <= bound else None


def _norm_count(name):
    """The fresh initialisations a pilot of SETS (seeds 0 .. SETS - 1) plans for every varying row
    (`slope_null.planned`, band alone: no competing exponent)."""
    return max(slope_null.planned(Mean.of(slopes), exponent, None)
               for slopes, exponent, (size, _) in _norm_rows(name, 0, SETS).values() if _rounding(slopes, size) is None)


@cache
def _fresh_norm_rows(name):
    return _norm_rows(name, SETS, _norm_count(name))


# (case, part, symbol): last slopes off `weight_scales`' exponent beyond the band, at offsets recorded on held-out
# initialisations 1000 on (disjoint from the pilot and the gated ones), and band-edge rows: `tests/known_misses.py`
NORM_OFFSETS, NORM_EDGE = listed("lipschitz norm offsets"), listed("lipschitz norm edge")


def _norm_misses(name, keys):
    """`slope_null.misses` of the gated rows ``keys`` (their recorded offsets attached)."""
    rows = _fresh_norm_rows(name)
    return slope_null.misses({key: Mean.of(rows[key][0]) for key in keys}, {key: rows[key][1] for key in keys},
                             {tuple(key): offset for (case, *key), offset in NORM_OFFSETS.items()
                              if case == name and tuple(key) in keys})


@pytest.mark.parametrize("name", NORM_CASES)
def test_weight_scales_match_the_measured_norms(name):
    """`weight_scales` against weight norms measured at growing width (last log-slope, over the fresh initialisations
    `_norm_count` plans): its init part is each use's norm at init (a zero init part is a zero norm); its step part one
    Adam step at the derived rules on one example at two positions (lr times the sign of a rank-2 gradient: an aligned
    step that needs two positions to train attention's scores), and it bounds the change three steps on 4 examples
    make (the slope is not above it). Parameters the loss is invariant to (`liveness`: attention's key bias) train on
    rounding only and are left out of the step parts. Each slope is its exponent in its band, or at its recorded offset
    (`NORM_OFFSETS`), with a separate check for `NORM_EDGE`. A slope within float64 rounding (`_rounding`) is checked by
    exact agreement, allowed only for the init norm of a constant-init use (a gain: nothing drawn, so the same for
    every seed). Any other quantity without spread fails."""
    rows = _fresh_norm_rows(name)
    gated = []
    for key, (slopes, exponent, (size, constant)) in rows.items():
        if (bound := _rounding(slopes, size)) is not None:
            assert key[0] == 0 and constant, f"{key}: no spread over its initialisations, yet it is drawn: {slopes}"
            assert np.all(np.abs(slopes - exponent) <= bound), (key, exponent, slopes, bound)
        elif key[0] == STEPS_PART:
            mean = Mean.of(slopes)
            assert mean.conforms(exponent) or mean.value < exponent, (key, exponent, mean)
        elif (name, *key) not in NORM_EDGE:
            gated.append(key)
    assert not _norm_misses(name, gated)


@pytest.mark.parametrize("edge", sorted(NORM_EDGE), ids=str)
def test_weight_scales_at_the_band_edge(edge):
    """A `NORM_EDGE` row: a strict expected miss of its gate (`slope_null.expected_miss`)."""
    name, *key = edge
    slope_null.expected_miss(_norm_misses(name, [tuple(key)]), f"at the band's edge ({slope_null.FINDING})")
