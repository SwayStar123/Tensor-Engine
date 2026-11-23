"""Executed checks on every release model (`experiments.release_models`, at its CPU sizes, whose rules are its traced
release config's), so that a wrong init, multiplier, lr or eps exponent is a failing test or a listed miss
(`tests/known_misses.py`, its model named: the miss fails every coefficient of that model and blocks the release,
`tools/release_tree.py`). Weight decay is not exercised: the checks claim nothing about it.

Conformance: `validate.module_conformance` on the traced module as released, width to 16 times its base, its gradient
and parameter rows (measured at init) read at the derivation's init gradients. Its change rows are every group's joint
step: the logits' row is not a check of the head's own rule. First step: each parameter group stepped alone on the
shipped executor (`validate.measure_first_step`, the released rules). A matrix's own output (`_law_uses`) is compared with
the sign step's finite-width law on its init kernels (`tests/sign_law.py`, allowance `FINITE_LAW`); every other layer
output with the derivation with that group alone stepped (`slope_null.alone`, allowance `validate.SMALL_SIZES`). A
check misses where it fails its allowance plus its seed margin, Bonferroni over the model's checks, or is underpowered
there (unresolved, so not passed). The margin's null is calibrated at the same sizes on a held-out seed block, the law
statistic's on the law's own model; perturbed coefficients fire both checks and the release gate.
Slow: minutes per Llama, more for DeepSeek-V4.1 (every check of a release model, seeds to power, widths to 16x)."""
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch
from scipy import stats

from experiments.release import arms
from experiments.release_models import CPU, names, release
from tensor_engine import ADAM, Mono
from tensor_engine.assumptions import GradientScale
from tensor_engine.bounds import bounds
from tensor_engine.errors import MissingScale
from tensor_engine.torch_model import AxisRatios
from tensor_engine.validate import (ERROR_RATE, SMALL_SIZES, STACK_RATIOS, Check, backward_pass, compared, fit,
                                    measure_first_step, module_conformance, n_tests)
from tests import cached, known_misses
from tests.known_misses import RELEASE_MODELS, listed
from tests.sign_law import FINITE_LAW, action, kernels, law_check

WIDTH_RATIOS = (1, 4, 16)
OTHER_RATIOS = (1, 2, 4)        # an axis neither width nor a stack's (experts)
SEEDS = 48                      # the hybrids' conformance checks powered (the power rule at 16 seeds: <= 37)
STEP_SEEDS = 8                  # the Llamas' first-step checks all powered (the power rule at 4 seeds: <= 5)
PERTURBATION = Mono.of(width=Fraction(1, 2))    # the negative control's shift of an lr exponent
LAW = "finite law"      # a first-step row's kind when `sign_law` predicts it (else "delta": the derivation's exponent)


def _ratios(traced):
    stacks = set(traced.stacks.values())
    return {axis: WIDTH_RATIOS if axis == "width" else STACK_RATIOS if axis in stacks else OTHER_RATIOS
            for axis in traced.build_axes}


@cached.cache
def _release(model):
    return release(model, cpu=True)


def _rules(r, perturbed: tuple):
    return {**r.rules, **{name: replace(r.rules[name], lr=r.rules[name].lr + PERTURBATION) for name in perturbed}}


@cached.cache
def _conformance(model, first_seed=0, perturbed=()) -> dict:
    """{(axis, quantity, name): Check} of `module_conformance` on the model as released, gradients read at init as
    measured (``perturbed``: those parameters' lr exponents shifted by PERTURBATION, the derivation unchanged)."""
    r = _release(model)
    result = module_conformance(r.build, r.example, r.traced, r.derivation, _rules(r, perturbed), ADAM,
                                ratios=_ratios(r.traced), seeds=SEEDS, first_seed=first_seed,
                                gradient_scale=GradientScale.INIT)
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


def _law_uses(graph) -> dict:
    """{parameter: its op} of the parameters the finite law reads: used by one op, a linear map of a computed tensor
    (not a graph input such as token ids)."""
    uses = {}
    for op in graph.ops:
        if op.param is not None:
            uses.setdefault(op.param.name, []).append(op)
    return {name: ops[0] for name, ops in uses.items()
            if len(ops) == 1 and ops[0].kind == "linear" and ops[0].inputs[0].producer is not None}


def _step_scale(d, rules, op) -> Mono:
    """How the move of ``op``'s output per unit sign step grows: its parameter's lr and multiplier times its fused
    factor (`GraphModel._multiplier_scale`)."""
    fused = (op.factor if op.factor is not None else d.factors[op.output.name]) if op.has_factor else Mono()
    rule = rules[op.param.name]
    return rule.lr + rule.multiplier + fused


def _actions(r, uses: dict, ratio, seed) -> dict:
    """{parameter: the law's action A} of the ``uses`` executed once, on the init kernels of the pass
    `measure_first_step` records at ``seed``."""
    graph = r.traced.graph
    batch, seq = r.example(None)[0].shape
    _, _, _, rec, _ = backward_pass(graph, ADAM, r.traced.base_sizes, {"width": ratio}, batch=batch, seq=seq,
                                    seed=seed, base_depth=graph.base_depths, data=None, derivation=r.derivation,
                                    init_independent_of=("depth",), rules=r.rules)
    out = {}
    for name, op in uses.items():
        (x,), (y,) = rec[op.inputs[0].name], rec[op.output.name]
        out[name] = action(x.shape[-1], *kernels(x.detach(), y.grad.detach()))
    return out


@cached.cache
def _first_steps(model, first_seed=0, perturbed=()) -> dict:
    """{("width", kind, "group -> tensor"): Check}: each stepped group's first step alone, its layer outputs' change
    slope along width. A `_law_uses` matrix's own output (kind LAW) against the finite law on that seed's init kernels
    times the derivation's lr and multiplier (the released rules: a perturbation moves the measurement alone); every
    other output (kind "delta") against the derivation with that group alone stepped (selections re-drawn, as the
    measured step re-draws them), read as conformance reads a change row (`validate.compared`: undetermined across a
    crossover or on violated requirements, one-sided where bounded)."""
    from tests.slope_null import alone, evaluated
    r = _release(model)
    graph, d = r.traced.graph, r.derivation
    batch, seq = r.example(None)[0].shape
    groups = _stepped(r)
    rules = _rules(r, perturbed)
    seeds = range(first_seed, first_seed + STEP_SEEDS)
    # its default eps is negligible against every gradient, so the step is lr sign(G): the law's step (conformance's
    # damps)
    runs = {ratio: [measure_first_step(graph, ADAM, r.traced.base_sizes, {"width": ratio}, batch=batch, seq=seq,
                                       seed=seed, base_depth=graph.base_depths, derivation=d, rules=rules,
                                       groups={g: [g] for g in groups})
                    for seed in seeds] for ratio in WIDTH_RATIOS}
    uses = {g: op for g, op in _law_uses(graph).items() if g in groups}
    actions = {ratio: [_actions(r, uses, ratio, seed) for seed in seeds] for ratio in WIDTH_RATIOS}
    x = np.log(np.array(WIDTH_RATIOS, dtype=float))
    checks = {}
    for g in groups:
        outputs = _layer_outputs(graph, g)
        assert outputs, f"{g} writes no tensor: its first step goes unchecked"
        measured = {t: [[m.changes[g][t] for m in runs[ratio]] for ratio in WIDTH_RATIOS] for t in outputs}
        if g in uses:
            t = uses[g].output.name
            scale = _step_scale(d, r.rules, uses[g])
            law = [[a[g] * scale.value(AxisRatios(width=ratio)) for a in actions[ratio]] for ratio in WIDTH_RATIOS]
            checks["width", LAW, f"{g} -> {t}"] = law_check(f"{g} -> {t}", x, measured.pop(t), law)
        if not measured:
            continue
        slopes = {t: fit(x, values, 1) for t, values in measured.items()}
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
    """{key: why} of the checks failing their allowance (FINITE_LAW for a LAW row, else SMALL_SIZES) plus their margin
    or (``underpowered``) underpowered there, Bonferroni over all of them."""
    level = ERROR_RATE / n_tests(list(checks.values()))
    out = {}
    for key, c in checks.items():
        allowance = FINITE_LAW if key[1] == LAW else SMALL_SIZES
        why = c.failure(allowance, level)
        if why is None and underpowered and (n := c.seeds_needed(allowance, level)) is not None:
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
    """Each head's own step is a LAW row (conformance's logits row is every group's joint step)."""
    checks = _first_steps(model)
    heads = [f"{t.producer.param.name} -> {t.name}" for t in _release(model).traced.graph.loss_inputs
             if t.producer is not None and t.producer.param is not None]
    assert heads and [h for h in heads if ("width", LAW, h) not in checks] == []
    _ratchet(listed("release first step", model), checks)


@pytest.mark.parametrize("tokens", (128, 512))      # the Llamas' and V4.1's CPU batches: 8 x 16, 8 x 64 positions
def test_the_finite_law_statistic_passes_its_own_model_and_rejects_the_limit(tokens):
    """The law's own model (token-collision Gaussian inputs over the CPU vocab, Gaussian cotangents, one sign step) at
    the first-step checks' fans and seeds, read by `law_check`: the law passes FINITE_LAW, the engine's limit reading
    (each step coherent from the base: A grows like the fan) fails it."""
    gen = torch.Generator().manual_seed(tokens)
    x = np.log(np.array(WIDTH_RATIOS, dtype=float))
    measured, law, limit = [], [], []
    for ratio in WIDTH_RATIOS:
        n = CPU["width"] * ratio
        drawn = []
        for _ in range(STEP_SEEDS):
            ids = torch.randint(0, CPU["vocab"], (tokens,), generator=gen)
            inputs = torch.randn(CPU["vocab"], n, generator=gen, dtype=torch.float64)[ids]
            cotangents = torch.randn(tokens, n, generator=gen, dtype=torch.float64)
            change = float((torch.sign(cotangents.T @ inputs) @ inputs.T).pow(2).mean().sqrt())
            drawn.append((change, action(n, *kernels(inputs, cotangents))))
        measured.append([c for c, _ in drawn])
        law.append([a for _, a in drawn])
        limit.append([n] * STEP_SEEDS)
    assert law_check("law", x, measured, law).failure(FINITE_LAW, ERROR_RATE) is None
    assert law_check("limit", x, measured, limit).failure(FINITE_LAW, ERROR_RATE) is not None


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
    """One model stands for the shared machinery: two parameters whose own checks pass, one whose first step the finite
    law reads and one read against the derivation, their lr exponents raised by PERTURBATION, each fail an own change
    row of each check upward (beyond the margin), unlisted for each ratchet, and listed they make the release tree
    refuse."""
    from tests.test_release_tree import Rules
    from tools import release_tree
    model = RELEASE_MODELS[0]
    groups = {"release conformance": _conformance, "release first step": _first_steps}
    own = lambda keys, g: {k for k in keys if k[2] == g or k[2].startswith(f"{g} -> ")}  # noqa: E731
    def raised(checks, k):     # a determinate row whose finite slope rose
        before, after = checks(model)[k], checks(model, perturbed=targets)[k]
        finite = math.isfinite(before.measured) and math.isfinite(after.measured)
        return after.undetermined is None and finite and after.measured > before.measured
    passing = [g for g in _stepped(_release(model))
               if all(own(checks(model), g) and not own(_missed(checks(model)), g) for checks in groups.values())]
    read = {k[2].split(" -> ")[0] for k in _first_steps(model) if k[1] == LAW}
    targets = (next(g for g in passing if g in read), next(g for g in passing if g not in read))
    fired = {group: _missed(checks(model, perturbed=targets), underpowered=False) for group, checks in groups.items()}
    for group, checks in groups.items():
        planted_keys = set()
        for target in targets:
            mine = {k for k in own(fired[group], target) if k[1] in ("delta", LAW) and raised(checks, k)}
            assert mine, (target, fired[group])
            planted_keys |= mine
        with pytest.raises(AssertionError, match="unlisted") as rejected:
            _ratchet(listed(group, model), checks(model, perturbed=targets))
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
