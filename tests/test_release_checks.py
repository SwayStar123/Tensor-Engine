"""Executed checks on every release model (`experiments.release_models`, at its CPU sizes), so that a release model's
wrong coefficient is a failing test or a listed miss (`tests/known_misses.py`, its model named: the miss fails every
coefficient of that model and blocks the release).

Conformance: `validate.module_conformance` on the traced module as released, width to 16 times its base. First step:
each parameter group stepped alone on the shipped executor (`validate.measure_first_step`, the released rules), the
change of the group's layer outputs along width against the derivation with that group alone stepped
(`slope_null.alone`). A check misses where it fails `validate.SMALL_SIZES` plus its seed margin, Bonferroni over the
model's checks, or is underpowered there (`validate.misses`: unresolved, so not passed). The margin's null is
calibrated at the same sizes on a held-out seed block; a perturbed coefficient fires both gates."""
import math
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats

from experiments.release_models import names, release
from tensor_engine import ADAM, Mono
from tensor_engine.validate import (ERROR_RATE, SMALL_SIZES, STACK_RATIOS, Check, fit, measure_first_step,
                                    module_conformance, n_tests)
from tests import cached
from tests.known_misses import RELEASE_MODELS, listed
from tests.slope_null import alone, predicted

WIDTH_RATIOS = (1, 4, 16)
OTHER_RATIOS = (1, 2, 4)        # an axis neither width nor a stack's (experts, granularity)
SEEDS = 16                      # the Llamas' conformance checks all powered (the power rule at 8 seeds: <= 15)
STEP_SEEDS = 8                  # the Llamas' first-step checks all powered (the power rule at 4 seeds: <= 5)
PERTURBATION = Mono.of(width=Fraction(1, 2))    # the negative control's shift of one lr exponent
SLOW = ("minutes per Llama, an hour for DeepSeek-V4.1 (a 30-minute derivation): every check of a release model, "
        "seeds to power, widths to 16x")


def _ratios(traced):
    stacks = set(traced.stacks.values())
    return {axis: WIDTH_RATIOS if axis == "width" else STACK_RATIOS if axis in stacks else OTHER_RATIOS
            for axis in traced.build_axes}


@cached.cache
def _release(model):
    return release(model, cpu=True)


def _rules(r, perturbed):
    rules = r.rules
    return rules if perturbed is None else {**rules, perturbed: replace(rules[perturbed],
                                                                       lr=rules[perturbed].lr + PERTURBATION)}


@cached.cache
def _conformance(model, first_seed=0, perturbed=None) -> dict:
    """{(axis, quantity, name): Check} of `module_conformance` on the model as released (``perturbed``: that
    parameter's lr exponent shifted by PERTURBATION, its derivation unchanged)."""
    r = _release(model)
    result = module_conformance(r.build, r.example, r.traced, r.derivation, _rules(r, perturbed), ADAM,
                                ratios=_ratios(r.traced), seeds=SEEDS, first_seed=first_seed)
    return {(axis, c.quantity, c.name): c for axis, checks in result.items() for c in checks}


def _layer_outputs(graph, name):
    """The tensors the parameter ``name`` writes: its ops' outputs, or its value's readers' where its op only holds
    it."""
    own = [op for op in graph.ops if op.param is not None and op.param.name == name]
    held = {op.output for op in own if not op.inputs}
    return sorted({op.output.name for op in own if op.inputs}
                  | {op.output.name for op in graph.ops if held & set(op.inputs)})


def _stepped(r):
    return [name for name, rule in r.rules.items() if rule.lr is not None and r.traced.graph.params[name].trainable]


@cached.cache
def _first_steps(model, first_seed=0, perturbed=None) -> dict:
    """{("width", "delta", "group -> tensor"): Check}: each stepped group's first step alone, its layer outputs'
    change slope along width against the derivation's with that group alone stepped."""
    r = _release(model)
    graph, d = r.traced.graph, r.derivation
    batch, seq = r.example(None)[0].shape
    groups = _stepped(r)
    rules = _rules(r, perturbed)
    runs = {ratio: [measure_first_step(graph, ADAM, r.traced.base_sizes, {"width": ratio}, batch=batch, seq=seq,
                                       seed=seed, derivation=d, rules=rules, groups={g: [g] for g in groups})
                    for seed in range(first_seed, first_seed + STEP_SEEDS)] for ratio in WIDTH_RATIOS}
    x = np.log(np.array(WIDTH_RATIOS, dtype=float))
    checks = {}
    for g in groups:
        engine = predicted(d, alone(d, g))
        for t in _layer_outputs(graph, g):
            slope = fit(x, [[m.changes[g][t] for m in runs[ratio]] for ratio in WIDTH_RATIOS], 1)
            name = f"{g} -> {t}"
            checks["width", "delta", name] = Check("delta", name, engine["delta", t], slope.mean, slope.se, STEP_SEEDS)
    return checks


def _missed(checks: dict, underpowered: bool = True) -> dict:
    """{(axis, quantity): {name: why}} of the checks failing SMALL_SIZES plus their margin or (``underpowered``)
    underpowered there, Bonferroni over all of them."""
    level = ERROR_RATE / n_tests(list(checks.values()))
    out = defaultdict(dict)
    for (axis, quantity, name), c in checks.items():
        why = c.failure(SMALL_SIZES, level)
        if why is None and underpowered and (n := c.seeds_needed(SMALL_SIZES, level)) is not None:
            why = f"{c}: underpowered, needs ~{n} seeds"
        if why is not None:
            out[axis, quantity][name] = why
    return dict(out)


def _ratchet(listed_misses, model, checks):
    """Every check passes, or misses and is listed (``listed_misses``: its group's, names by (model, axis,
    quantity)), and no listed one passes."""
    missed = _missed(checks)
    known = {key[1:]: set(value) for key, value in listed_misses.items() if key[0] == model}
    unlisted = {key: [why for name, why in found.items() if name not in known.get(key, ())]
                for key, found in missed.items()}
    closed = {key: sorted(names_ - set(missed.get(key, ()))) for key, names_ in known.items()}
    assert {key: v for key, v in unlisted.items() if v} == {}, "unlisted: add them to tests/known_misses.py"
    assert {key: v for key, v in closed.items() if v} == {}, "closed: remove them from tests/known_misses.py"


def test_the_release_models_are_the_known_miss_lists():
    assert names() == RELEASE_MODELS


@pytest.mark.slow       # SLOW
@pytest.mark.parametrize("model", RELEASE_MODELS)
def test_release_model_conforms_or_its_misses_are_listed(model):
    _ratchet(listed("release conformance"), model, _conformance(model))


@pytest.mark.slow       # SLOW
@pytest.mark.parametrize("model", RELEASE_MODELS)
def test_release_model_first_steps_move_their_layers_as_derived_or_are_listed(model):
    _ratchet(listed("release first step"), model, _first_steps(model))


def _disagreements(a: dict, b: dict) -> list[str]:
    """The checks whose two independent seed blocks' slopes differ beyond their two-sample t band (Welch), Bonferroni
    at ERROR_RATE over the checks: under the null (one process) the family rejects none at rate 1 - ERROR_RATE."""
    out = []
    for key, x in a.items():
        y = b[key]
        sx, sy = x.se ** 2, y.se ** 2
        if sx + sy == 0:        # an exact slope (a sign step's gain): equal blocks or a disagreement
            out += [] if x.measured == y.measured else [f"{key}: {x.measured} and {y.measured} at zero spread"]
            continue
        df = (sx + sy) ** 2 / (sx ** 2 / (x.seeds - 1) + sy ** 2 / (y.seeds - 1))
        band = stats.t.ppf(1 - ERROR_RATE / (2 * len(a)), df) * math.sqrt(sx + sy)
        if not abs(x.measured - y.measured) <= band:
            out.append(f"{key}: {x.measured:+.3f} and {y.measured:+.3f}, band {band:.3f}")
    return out


@pytest.mark.slow       # SLOW, twice: a second seed block of each measurement
@pytest.mark.parametrize("model", RELEASE_MODELS)
def test_the_seed_margin_is_calibrated_on_a_held_out_block(model):
    """The gate's margin reads the seeds' spread as the slope's whole noise: a held-out block at the same sizes
    agrees with the gated one within the two-sample band (`_disagreements`)."""
    assert _disagreements(_conformance(model), _conformance(model, first_seed=SEEDS)) == []
    assert _disagreements(_first_steps(model), _first_steps(model, first_seed=STEP_SEEDS)) == []


@pytest.mark.slow       # SLOW
def test_a_perturbed_coefficient_fires_both_gates():
    """On a release model, the first stepped parameter whose checks pass gets its lr exponent shifted by PERTURBATION,
    the derivation unchanged: its own update fails conformance and its first step fails at its layer outputs (failures
    beyond the margin, not underpowered checks, so noise cannot pass the control)."""
    model = RELEASE_MODELS[0]
    conformance, first = _conformance(model), _first_steps(model)
    missed = {(axis, quantity, name) for checks in (conformance, first)
              for (axis, quantity), found in _missed(checks).items() for name in found}
    target = next(g for g in _stepped(_release(model))
                  if ("width", "param", g) in set(conformance) - missed
                  and any(key[2].startswith(f"{g} -> ") for key in set(first) - missed))
    assert target in _missed(_conformance(model, perturbed=target), underpowered=False).get(("width", "param"), {})
    fired = _missed(_first_steps(model, perturbed=target), underpowered=False).get(("width", "delta"), {})
    assert any(name.startswith(f"{target} -> ") for name in fired)
