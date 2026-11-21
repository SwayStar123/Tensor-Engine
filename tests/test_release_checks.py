"""Executed checks on every release model (`experiments.release_models`, at its CPU sizes, whose rules are its traced
release config's), so that a wrong init, multiplier, lr or eps exponent is a failing test or a listed miss
(`tests/known_misses.py`, its model named: the miss fails every coefficient of that model and blocks the release,
`tools/release_tree.py`). Weight decay is not exercised: the checks claim nothing about it.

Conformance: `validate.module_conformance` on the traced module as released, width to 16 times its base. First step:
each parameter group stepped alone on the shipped executor (`validate.measure_first_step`, the released rules), the
change of the group's layer outputs along width against the derivation with that group alone stepped
(`slope_null.alone`). A check misses where it fails `validate.SMALL_SIZES` plus its seed margin, Bonferroni over the
model's checks, or is underpowered there (`validate.misses`: unresolved, so not passed). The margin's null is
calibrated at the same sizes on a held-out seed block; a perturbed coefficient fires both checks and the release gate.
Slow: minutes per Llama, more for DeepSeek-V4.1 (every check of a release model, seeds to power, widths to 16x)."""
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats

from experiments.release import arms
from experiments.release_models import names, release
from tensor_engine import ADAM, Mono
from tensor_engine.bounds import bounds
from tensor_engine.errors import MissingScale
from tensor_engine.validate import (ERROR_RATE, SMALL_SIZES, STACK_RATIOS, Check, compared, fit, measure_first_step,
                                    module_conformance, n_tests)
from tests import cached, known_misses
from tests.known_misses import RELEASE_MODELS, listed

WIDTH_RATIOS = (1, 4, 16)
OTHER_RATIOS = (1, 2, 4)        # an axis neither width nor a stack's (experts)
SEEDS = 48                      # the hybrids' conformance checks powered (the power rule at 16 seeds: <= 37)
STEP_SEEDS = 8                  # the Llamas' first-step checks all powered (the power rule at 4 seeds: <= 5)
PERTURBATION = Mono.of(width=Fraction(1, 2))    # the negative control's shift of one lr exponent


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
    change slope along width against the derivation with that group alone stepped (selections re-drawn, as the
    measured step re-draws them), read as conformance reads a change row (`validate.compared`: undetermined across a
    crossover or on violated requirements, one-sided where bounded)."""
    from tests.slope_null import alone, evaluated
    r = _release(model)
    graph, d = r.traced.graph, r.derivation
    batch, seq = r.example(None)[0].shape
    groups = _stepped(r)
    rules = _rules(r, perturbed)
    # its default eps is negligible against every gradient, so the step reads the lr alone (conformance's damps)
    runs = {ratio: [measure_first_step(graph, ADAM, r.traced.base_sizes, {"width": ratio}, batch=batch, seq=seq,
                                       seed=seed, base_depth=graph.base_depths, derivation=d, rules=rules,
                                       groups={g: [g] for g in groups})
                    for seed in range(first_seed, first_seed + STEP_SEEDS)] for ratio in WIDTH_RATIOS}
    x = np.log(np.array(WIDTH_RATIOS, dtype=float))
    checks = {}
    for g in groups:
        outputs = _layer_outputs(graph, g)
        assert outputs, f"{g} writes no tensor: its first step goes unchecked"
        slopes = {t: fit(x, [[m.changes[g][t] for m in runs[ratio]] for ratio in WIDTH_RATIOS], 1) for t in outputs}
        try:
            e = evaluated(d, alone(d, g))
        except MissingScale as need:    # a zero-init parameter frozen at zero has no scale (neither drawn nor grown)
            if need.args != ("grown",):
                raise
            for t, f in slopes.items():
                checks["width", "delta", f"{g} -> {t}"] = Check(
                    "delta", f"{g} -> {t}", math.nan, f.slope, f.se, STEP_SEEDS,
                    undetermined=f"the derivation cannot evaluate this step alone: a rule needs {need}")
            continue
        unsound = e.unsound_along({"width": Fraction(1)})
        crossed = e.crossed_along("width", WIDTH_RATIOS, step=1, tolerance=SMALL_SIZES)
        one_sided = bounds(e, e, "width", ADAM)
        for t, f in slopes.items():
            check = compared(("delta", t), e.delta[t], f, STEP_SEEDS, "width", WIDTH_RATIOS, unsound=unsound,
                             crossed=crossed, one_sided=one_sided, stated=e.stated)
            checks["width", "delta", f"{g} -> {t}"] = replace(check, name=f"{g} -> {t}")
    return checks


def _missed(checks: dict, underpowered: bool = True) -> dict:
    """{key: why} of the checks failing SMALL_SIZES plus their margin or (``underpowered``) underpowered there,
    Bonferroni over all of them."""
    level = ERROR_RATE / n_tests(list(checks.values()))
    out = {}
    for key, c in checks.items():
        why = c.failure(SMALL_SIZES, level)
        if why is None and underpowered and (n := c.seeds_needed(SMALL_SIZES, level)) is not None:
            why = f"{c}: underpowered, needs ~{n} seeds"
        if why is not None:
            out[key] = why
    return out


def _ratchet(listed_misses, checks):
    """Every check passes, or misses and is listed (``listed_misses``: `listed`'s), and no listed one passes."""
    missed, known = _missed(checks), set(listed_misses)
    unlisted, closed = {k: why for k, why in missed.items() if k not in known}, sorted(known - set(missed))
    assert not unlisted, "unlisted: add them to tests/known_misses.py\n" + "\n".join(map(repr, unlisted.items()))
    assert not closed, f"closed: remove them from tests/known_misses.py: {closed}"


def test_the_release_models_are_the_known_miss_lists():
    """A miss is charged to a release model exactly when it is in one of this file's groups, so a ratchet reads it."""
    assert names() == RELEASE_MODELS
    groups = {"release conformance", "release first step"}
    assert [m for m in known_misses.MISSES if (m.model in RELEASE_MODELS) != (m.group in groups)] == []


@pytest.mark.slow       # a release-size derivation: up to 2 minutes and 13 GiB (DeepSeek-V4.1)
@pytest.mark.parametrize("model", RELEASE_MODELS)
def test_the_checked_rules_are_the_traced_release_rules(model):
    """The CPU sizes' rules equal the release config's as traced here (`release_models`: V4.1 at V41_TRACE_SEQ, not its
    training sequence) but for their shape labels."""
    released = release(model).rules
    arms._cached_engine.cache_clear()        # a release-size trace holds gigabytes
    checked = _release(model).rules
    assert checked.keys() == released.keys()
    assert {name: replace(rule, shape=released[name].shape) for name, rule in checked.items()} == released


@pytest.mark.slow
@pytest.mark.parametrize("model", RELEASE_MODELS)
def test_release_model_conforms_or_its_misses_are_listed(model):
    _ratchet(listed("release conformance", model), _conformance(model))


@pytest.mark.slow
@pytest.mark.parametrize("model", RELEASE_MODELS)
def test_release_model_first_steps_move_their_layers_as_derived_or_are_listed(model):
    _ratchet(listed("release first step", model), _first_steps(model))


def _disagreements(a: dict, b: dict) -> list[str]:
    """The checks whose two independent seed blocks' slopes differ beyond their two-sample t band (Welch), Bonferroni
    at ERROR_RATE over the checks: under the null (one process) the family rejects none at rate 1 - ERROR_RATE."""
    out = []
    for key, x in a.items():
        y = b[key]
        if not (math.isfinite(x.measured) and math.isfinite(y.measured)):    # an output the step leaves unchanged
            out += [] if not (math.isfinite(x.measured) or math.isfinite(y.measured)) else [
                f"{key}: {x.measured} and {y.measured}, undefined in one block only"]
            continue
        sx, sy = x.se ** 2, y.se ** 2
        if sx + sy == 0:        # an exact slope (a sign step's gain): equal blocks or a disagreement
            out += [] if x.measured == y.measured else [f"{key}: {x.measured} and {y.measured} at zero spread"]
            continue
        df = (sx + sy) ** 2 / (sx ** 2 / (x.seeds - 1) + sy ** 2 / (y.seeds - 1))
        band = stats.t.ppf(1 - ERROR_RATE / (2 * len(a)), df) * math.sqrt(sx + sy)
        if not abs(x.measured - y.measured) <= band:
            out.append(f"{key}: {x.measured:+.3f} and {y.measured:+.3f}, band {band:.3f}")
    return out


@pytest.mark.slow       # twice: a second seed block of each measurement
@pytest.mark.parametrize("model", RELEASE_MODELS)
@pytest.mark.parametrize("checks, seeds", [(_conformance, SEEDS), (_first_steps, STEP_SEEDS)],
                         ids=["conformance", "first_step"])
def test_the_seed_margin_is_calibrated_on_a_held_out_block(model, checks, seeds):
    """The gate's margin reads the seeds' spread as the slope's whole noise: a held-out block at the same sizes
    agrees with the gated one within the two-sample band (`_disagreements`)."""
    assert _disagreements(checks(model), checks(model, first_seed=seeds)) == []


@pytest.mark.slow
def test_a_planted_miss_fires_the_checks_and_the_release_gate(tmp_path, monkeypatch):
    """One model stands for the shared machinery: a parameter whose own checks pass, its lr exponent raised by
    PERTURBATION, fails an own change row of each kind upward (beyond the margin), unlisted for each ratchet, and
    listed it makes the release tree refuse."""
    from tests.test_release_tree import Rules
    from tools import release_tree
    model = RELEASE_MODELS[0]
    groups = {"release conformance": _conformance, "release first step": _first_steps}
    own = lambda keys, g: {k for k in keys if k[2] == g or k[2].startswith(f"{g} -> ")}  # noqa: E731
    def raised(checks, k):     # a determinate row whose finite slope rose
        before, after = checks(model)[k], checks(model, perturbed=target)[k]
        finite = math.isfinite(before.measured) and math.isfinite(after.measured)
        return after.undetermined is None and finite and after.measured > before.measured
    target = next(g for g in _stepped(_release(model))
                  if all(own(checks(model), g) and not own(_missed(checks(model)), g) for checks in groups.values()))
    fired = {group: _missed(checks(model, perturbed=target), underpowered=False) for group, checks in groups.items()}
    for group, checks in groups.items():
        planted_keys = {k for k in own(fired[group], target) if k[1] == "delta" and raised(checks, k)}
        assert planted_keys, fired[group]
        with pytest.raises(AssertionError, match="unlisted") as rejected:
            _ratchet(listed(group, model), checks(model, perturbed=target))
        assert all(repr(k) in str(rejected.value) for k in planted_keys)
    planted = tuple(known_misses.Miss(group, key, why, "planted", "none", model=model)
                    for group, found in fired.items() for key, why in found.items())
    others = tuple(m for m in known_misses.MISSES if not m.model)    # the gate is silent without release misses
    monkeypatch.setattr(release_tree, "private", lambda: Rules)
    monkeypatch.setattr(release_tree, "head_files", lambda: {"README.md": (0o644, b"readme\n"),
                                                             ".gitignore": (0o644, b"build/")})
    monkeypatch.setattr(known_misses, "MISSES", others)
    assert release_tree.main(tmp_path / "clean") == 0
    monkeypatch.setattr(known_misses, "MISSES", others + planted)
    assert release_tree.main(tmp_path / "planted") == 1 and not (tmp_path / "planted").exists()
