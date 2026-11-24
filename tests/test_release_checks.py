"""Executed checks on every release model (`experiments.release_models`, at its CPU sizes, whose rules are its traced
release config's), so that a wrong init, multiplier, lr or eps exponent is a failing test or a listed miss
(`tests/known_misses.py`, its model named: the miss fails every coefficient of that model and blocks the release,
`tools/release_tree.py`). Weight decay is not exercised: the checks claim nothing about it.

Conformance: `validate.module_conformance` on the traced module as released, width to 16 times its base, its gradient
and parameter rows (measured at init) read at the derivation's init gradients. Its change rows are every group's joint
step: the logits' row is not a check of the head's own rule. First step: each group the derivation steps, stepped alone
on the shipped executor (`validate.measure_first_step`, the released rules). A matrix's own output (`_law_uses`) is
compared with the sign step's finite-width law on its init kernels times the derivation's step scale
(`tests/sign_law.py`: exact under its premises, so its allowance is only the bias bound of the executed step's moves off
sign); every other layer output with the derivation with that group alone stepped (`slope_null.alone`, allowance
`validate.SMALL_SIZES`). The first steps run in the sign regime, so they test no eps exponent. A check misses where it
fails its allowance plus its seed margin, Bonferroni over the model's checks, or is underpowered there (unresolved, so
not passed); a listed miss must keep its category. The margin's null is calibrated at the same sizes on a held-out seed
block, the law statistic's on the law's own model; rendered coefficients perturbed fire both checks and the release
gate. Executed: conformance runs the traced module with `Traced.param_groups`, which the release arm's groups
(`arms.make_groups`) are tied to; the first steps run `GraphModel` with `torch_model.param_groups`, the same rules.
Slow: minutes per Llama, more for DeepSeek-V4.1 (every check of a release model, seeds to power, widths to 16x)."""
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch
from scipy import stats

from experiments.release import arms
from experiments.release_models import CPU, config, names, release
from tensor_engine import ADAM, Mono
from tensor_engine.assumptions import GradientScale
from tensor_engine.bounds import LOWER, bounds
from tensor_engine.errors import MissingScale
from tensor_engine.torch_model import AxisRatios, param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS
from tensor_engine.validate import (ERROR_RATE, SMALL_SIZES, STACK_RATIOS, Check, backward_pass, compared, fit,
                                    measure_first_step, module_conformance, n_tests)
from tests import cached, known_misses
from tests.known_misses import RELEASE_MODELS, listed
from tests.sign_law import LawCheck, law_check, mean_square

WIDTH_RATIOS = (1, 4, 16)
OTHER_RATIOS = (1, 2, 4)        # an axis neither width nor a stack's (experts)
SEEDS = 48                      # the hybrids' conformance checks powered (the power rule at 16 seeds: <= 37)
REPLICATIONS = 100              # the law null's independent runs per model
NULL_ALARM = 1e-3               # the law null test's own false-alarm rate (its binomial bound's tail)
NULL_OUTPUTS = 16               # the law null's outputs (the law is per output: any count)
STEP_SEEDS = 16                 # first-step checks: 8 under-read a few-output law row's spread (held-out calibration)
PERTURBATION = Mono.of(width=Fraction(1, 2))    # the negative control's shift of an lr exponent
NULL_TOKENS = (128, 512)    # the first steps' batches (the Llamas' 8 x 16, V4.1's 8 x 64): the law null's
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
    """The parameters the derivation steps (a step scale) and the graph trains: each needs a rendered lr and its rows."""
    graph = r.traced.graph
    return [name for name, p in r.derivation.params.items() if p.mu is not None and graph.params[name].trainable]


def _law_uses(graph) -> dict:
    """{parameter: its op} of the parameters the finite law reads: used by one op, a linear map of a computed tensor.
    The rest (shared or multi-use matrices, lookups of token ids) keep their derivation rows at SMALL_SIZES."""
    uses = {}
    for op in graph.ops:
        if op.param is not None:
            uses.setdefault(op.param.name, []).append(op)
    return {name: ops[0] for name, ops in uses.items()
            if len(ops) == 1 and ops[0].kind == "linear" and ops[0].inputs[0].producer is not None}


def _step_scale(d, op) -> Mono:
    """How the move of ``op``'s output per unit sign step grows, read off the derivation, not the rendered rules: its
    parameter's effective step entry (mu = multiplier x lr for a sign step) times the op's fused factor. Its batch and
    duration schedule factors do not act along width."""
    fused = (op.factor if op.factor is not None else d.factors[op.output.name]) if op.has_factor else Mono()
    return d.params[op.param.name].mu + fused


def _key(key: str) -> tuple:
    name, use = key.rsplit("__", 1)
    return name, int(use)


def _mean_squares(r, rules, uses: dict, ratio, seed, measured) -> dict:
    """{parameter: (the law's mean square (`sign_law.mean_square`), off)} of the ``uses`` on the init kernels of the
    pass ``measured`` (`measure_first_step` at ``seed`` with ``rules``) records: tied to it by bit-equal gradient norms
    (float64, one thread order) and the group's executed direction u (its transform, tied by the step's norm), with
    the log of u's output RMS over U's. The law's U is sign(G) on the rows whose gradient exceeds the group's eps
    somewhere; u differs by damped entries and by the rest's roundoff over eps."""
    graph = r.traced.graph
    batch, seq = r.example(None)[0].shape
    model, _, _, rec, _ = backward_pass(graph, ADAM, r.traced.base_sizes, {"width": ratio}, batch=batch, seq=seq,
                                        seed=seed, base_depth=graph.base_depths, data=None, derivation=r.derivation,
                                        init_independent_of=("depth",), rules=rules)
    norms = {_key(k): float(p.grad.pow(2).sum()) for k, p in model.params.items() if p.grad is not None}
    assert norms == measured.grad_f2, f"the kernels' pass is not the measured step's at width ratio {ratio}, seed {seed}"
    groups = {g["name"]: g for g in param_groups(model, 1.0, DEFAULT_EPS, optimizer=ADAM, base_betas=DEFAULT_BETAS)}
    out = {}
    for name, op in uses.items():
        (key,) = [k for k in model.params if _key(k)[0] == name]
        (x,), (y,) = rec[op.inputs[0].name], rec[op.output.name]
        n, grad = x.shape[-1], model.params[key].grad
        assert grad.shape[-1] == n, f"{name}: stored {tuple(grad.shape)}, not (outputs..., fan-in {n})"
        g, group = grad.reshape(-1, n), groups[key]
        u = group["transform"].execute(g, {}, 1, group["betas"], group["eps"], weight=model.params[key].detach()
                                       .reshape(len(g), -1))
        executed = measured.step_fro[_key(key)]
        assert math.isclose(group["lr"] * float(u.norm()), executed, rel_tol=1e-9), f"{name}: u is not its step"
        moved = (g.abs() > group["eps"]).any(1)
        X = x.detach().reshape(-1, n)
        off = math.log(float((X @ u.T).norm()) / float((X @ (torch.sign(g) * moved[:, None]).T).norm()))
        outputs = len(moved)
        trailing = [math.prod(y.shape[k:]) for k in range(y.dim())]
        assert outputs in trailing, f"{name}: its output's trailing dims {tuple(y.shape)} are not its {outputs} outputs"
        out[name] = mean_square(X, y.grad.detach().reshape(-1, outputs), moved), off
    return out


@cached.cache
def _first_steps(model, first_seed=0, perturbed=()) -> dict:
    """{("width", kind, "group -> tensor"): Check}: each stepped group's first step alone, its layer outputs' change
    slope along width. A `_law_uses` matrix's own output (kind LAW) against the finite law on that seed's init kernels
    times the derivation's step scale (`_step_scale`: the rendered rules, perturbed or not, are only executed); every
    other output (kind "delta") against the derivation with that group alone stepped (selections re-drawn, as the
    measured step re-draws them), read as conformance reads a change row (`validate.compared`: undetermined across a
    crossover or on violated requirements, one-sided where bounded)."""
    from tests.slope_null import alone, evaluated
    r = _release(model)
    graph, d = r.traced.graph, r.derivation    # release_derivation: todo O20 (#418's declared P_eff at this shape)
    batch, seq = r.example(None)[0].shape
    assert batch * seq in NULL_TOKENS, "the law statistic's null is not calibrated at this batch"
    groups = _stepped(r)
    rules = _rules(r, perturbed)
    assert [g for g in groups if rules[g].lr is None] == [], "a group the derivation steps has no rendered lr"
    seeds = range(first_seed, first_seed + STEP_SEEDS)
    runs = {ratio: [measure_first_step(graph, ADAM, r.traced.base_sizes, {"width": ratio}, batch=batch, seq=seq,
                                       seed=seed, base_depth=graph.base_depths, derivation=d, rules=rules,
                                       groups={g: [g] for g in groups})
                    for seed in seeds] for ratio in WIDTH_RATIOS}
    uses = {g: op for g, op in _law_uses(graph).items() if g in groups}
    squares = {ratio: [_mean_squares(r, rules, uses, ratio, seed, m) for seed, m in zip(seeds, runs[ratio])]
               for ratio in WIDTH_RATIOS}
    x = np.log(np.array(WIDTH_RATIOS, dtype=float))
    checks = {}
    for g in groups:
        outputs = _layer_outputs(graph, g)
        assert outputs, f"{g} writes no tensor: its first step goes unchecked"
        measured = {t: [[m.changes[g][t] for m in runs[ratio]] for ratio in WIDTH_RATIOS] for t in outputs}
        if g in uses:
            t = uses[g].output.name
            scale = _step_scale(d, uses[g])
            law = [[a[g][0] * scale.value(AxisRatios(width=ratio)) ** 2 for a in squares[ratio]]
                   for ratio in WIDTH_RATIOS]
            off = [[a[g][1] for a in squares[ratio]] for ratio in WIDTH_RATIOS]
            checks["width", LAW, f"{g} -> {t}"] = law_check(f"{g} -> {t}", x, measured.pop(t), law, off)
        if not measured:
            continue
        slopes = {t: fit(x, values, 1) for t, values in measured.items()}
        try:
            e = evaluated(d, alone(d, g))
        except MissingScale as need:    # a zero-init parameter frozen at zero has no scale (neither drawn nor grown)
            what, param = need.args
            if what != "grown" or param in (None, g) or d.scales[param].sigma is not None:
                raise
            for t, f in slopes.items():
                checks["width", "delta", f"{g} -> {t}"] = Check(
                    "delta", f"{g} -> {t}", math.nan, f.slope, f.se, STEP_SEEDS,
                    undetermined=f"frozen zero: {param}, zero-init and frozen, has no grown scale, so the "
                                 "derivation cannot evaluate this step alone")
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
    """{key: (category, why)} of the checks undetermined (with why), failing their allowance plus their margin ("miss")
    or (``underpowered``) not resolving SMALL_SIZES, Bonferroni over all of them. A LAW row's allowance is its executed
    step's bias bound off U (the law is exact under its premises); it must still resolve what an exponent row
    resolves."""
    level = ERROR_RATE / n_tests(list(checks.values()))
    out = {}
    for key, c in checks.items():
        allowance = c.allowance if isinstance(c, LawCheck) else SMALL_SIZES
        if isinstance(c, LawCheck) and c.undetermined is None and allowance >= SMALL_SIZES:
            c = replace(c, undetermined=f"off sign: its executed step's bias bound {allowance:.2f} reaches SMALL_SIZES")
        if c.undetermined is not None:
            out[key] = f"undetermined ({c.undetermined.split(':')[0]})", str(c)
        elif (why := c.failure(allowance, level)) is not None:
            out[key] = "miss", why
        elif underpowered and (n := c.seeds_needed(SMALL_SIZES, level)) is not None:
            out[key] = "underpowered", f"{c}: underpowered, needs ~{n} seeds"
    return out


def _ratchet(listed_misses, checks):
    """Every listed row is measured; every check passes, or misses and is listed (``listed_misses``: `listed`'s, key ->
    category) in its category; and no listed one passes."""
    missed, known = _missed(checks), set(listed_misses)
    absent = sorted(known - set(checks))
    assert not absent, f"listed rows not measured (a group or row vanished): {absent}"
    unlisted = {k: why for k, why in missed.items() if k not in known}
    assert not unlisted, "unlisted: add them to tests/known_misses.py\n" + "\n".join(map(repr, unlisted.items()))
    moved = {k: why for k, why in missed.items() if k in known and why[0] != listed_misses[k]}
    assert not moved, "listed in another category: re-diagnose\n" + "\n".join(map(repr, moved.items()))
    closed = sorted(known - set(missed))
    assert not closed, f"closed: remove them from tests/known_misses.py: {closed}"


def test_the_ratchet_rejects_unlisted_moved_closed_and_absent_rows():
    """`_ratchet` on hand-made checks: each way a list can go stale fails it, and an exact list passes."""
    passing, missing = Check("delta", "a", 0.0, 0.0, 0.01, 8), Check("delta", "b", 0.0, 1.0, 0.01, 8)
    checks = {("width", "delta", "a"): passing, ("width", "delta", "b"): missing}
    b = ("width", "delta", "b")
    _ratchet({b: "miss"}, checks)
    for listed_misses, stale in (({}, "unlisted"), ({b: "underpowered"}, "another category"),
                                 ({b: "miss", ("width", "delta", "a"): "miss"}, "closed"),
                                 ({b: "miss", ("width", "delta", "c"): "miss"}, "not measured")):
        with pytest.raises(AssertionError, match=stale):
            _ratchet(listed_misses, checks)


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


@pytest.mark.slow       # a CPU-size derivation and model per release model
@pytest.mark.parametrize("model", RELEASE_MODELS)
def test_the_release_arm_executes_the_checked_groups(model):
    """The release arm's optimizer groups (`arms.make_groups`: the config's base lr, eps, decay and betas, its lr
    overrides) are `Traced.param_groups` of the checked rules, which the checks execute, at the config's values."""
    cfg = config(model, cpu=True)
    module = arms.construct(cfg)
    info = arms.initialize(cfg, module)
    executed = arms.make_groups(cfg, module, info)
    checked = info["traced"].param_groups(module, _release(model).rules, arms.target_scale(cfg), 2 ** cfg.log2_lr,
                                          cfg.eps, base_weight_decay=cfg.weight_decay, base_betas=tuple(cfg.betas))
    hyperparameters = ("lr", "eps", "betas", "weight_decay")
    fields = lambda groups: {g["name"]: {k: g[k] for k in hyperparameters} for g in groups}  # noqa: E731
    assert fields(executed) == fields(checked)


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


def _inputs(law: str, tokens: int, n: int, gen) -> torch.Tensor:
    """A draw of the law's premise: n Gaussian columns over ``tokens`` rows, their covariance the CPU vocab's token
    collisions ("collisions") or one vector repeated at every row ("rank one": a rank-one Gram, 1/P_eff = 1)."""
    if law == "collisions":
        ids = torch.randint(0, CPU["vocab"], (tokens,), generator=gen)
        return torch.randn(CPU["vocab"], n, generator=gen, dtype=torch.float64)[ids]
    return torch.randn(1, n, generator=gen, dtype=torch.float64).expand(tokens, n)


def test_the_law_estimate_is_unbiased_under_its_premises():
    """`mean_square` averaged over draws of the law's premise (collision covariance, a small fan, where its
    leave-two-out factor matters most) matches the closed form within a z band at ERROR_RATE, and resolves that factor:
    the form without it (the coherent term times (n - 2)/(n - 4)) is rejected."""
    gen = torch.Generator().manual_seed(0)
    tokens, n, outputs, draws = 24, 9, 3, 20000
    ids = torch.randint(0, 8, (tokens,), generator=gen)
    sigma = (ids[:, None] == ids[None, :]).double()      # rows' covariance: token collisions
    D = torch.randn(tokens, outputs, generator=gen, dtype=torch.float64)
    diagonal = n * float(sigma.trace()) / tokens
    coherent = sum(float((sigma @ d).pow(2).sum() / (d @ sigma @ d)) for d in D.T) * 2 / math.pi * n * (n - 1) / (
        tokens * outputs)
    moved = torch.ones(outputs, dtype=torch.bool)
    estimates = torch.tensor([mean_square(torch.randn(8, n, generator=gen, dtype=torch.float64)[ids], D, moved)
                              for _ in range(draws)])
    band = stats.norm.ppf(1 - ERROR_RATE / 2) * float(estimates.std()) / math.sqrt(draws)
    mean = float(estimates.mean())
    assert abs(mean - (diagonal + coherent)) <= band
    assert abs(mean - (diagonal + coherent * (n - 2) / (n - 4))) > band


@pytest.mark.slow       # minutes: REPLICATIONS runs of 48 sign steps to width 512, per model
@pytest.mark.parametrize("tokens", NULL_TOKENS)
@pytest.mark.parametrize("law", ("collisions", "rank one"))
def test_the_finite_law_statistic_passes_its_own_model_and_rejects_the_limit(law, tokens):
    """The law's own premises (Gaussian input columns, `_inputs`; Gaussian cotangents independent of them; one sign
    step) at the first-step checks' fans and seeds, read by `law_check` at zero off sign (allowance 0) in REPLICATIONS
    independent runs: the law fails at most at the binomial bound of its level (this test's own false-alarm rate
    NULL_ALARM); on collisions the engine's limit reading (each step coherent from the base: the mean square grows like
    the fan squared) fails in every run (rank one makes every step coherent: there the limit differs from the law by
    its 1/n diagonal term alone, an RMS slope of about 0.006). It calibrates the rate at ERROR_RATE; the gate's
    Bonferroni tail rests on the t law, checked family-wise by the held-out block (`_disagreements`)."""
    gen = torch.Generator().manual_seed(tokens)
    x = np.log(np.array(WIDTH_RATIOS, dtype=float))
    rejected = {"law": 0, "limit": 0}
    for _ in range(REPLICATIONS):
        measured, predicted, limit = [], [], []
        for ratio in WIDTH_RATIOS:
            n = CPU["width"] * ratio
            drawn = []
            for _ in range(STEP_SEEDS):
                inputs = _inputs(law, tokens, n, gen)
                cotangents = torch.randn(tokens, NULL_OUTPUTS, generator=gen, dtype=torch.float64)
                change = float((torch.sign(cotangents.T @ inputs) @ inputs.T).pow(2).mean().sqrt())
                drawn.append((change, mean_square(inputs, cotangents, torch.ones(NULL_OUTPUTS, dtype=torch.bool))))
            measured.append([c for c, _ in drawn])
            predicted.append([p for _, p in drawn])
            limit.append([float(n) ** 2] * STEP_SEEDS)
        for name, law_values in (("law", predicted), ("limit", limit)):
            rejected[name] += law_check(name, x, measured, law_values, [0.0]).failure(0.0, ERROR_RATE) is not None
    assert rejected["law"] <= stats.binom.ppf(1 - NULL_ALARM, REPLICATIONS, ERROR_RATE), rejected
    assert law == "rank one" or rejected["limit"] == REPLICATIONS, rejected


def _disagreements(a: dict, b: dict) -> list[str]:
    """The checks whose two independent seed blocks' gated errors (slope less prediction: a LAW row's prediction is
    per seed, its se the paired one) differ beyond their two-sample t band (Welch), Bonferroni at ERROR_RATE over the
    checks: under the null (one process) the family rejects none at rate 1 - ERROR_RATE."""
    out = []
    for key, x in a.items():
        y = b[key]
        ex, ey = (c.measured - (c.engine if math.isfinite(c.engine) else 0) for c in (x, y))
        if not (math.isfinite(ex) and math.isfinite(ey)):    # an output the step leaves unchanged
            out += [] if not (math.isfinite(ex) or math.isfinite(ey)) else [
                f"{key}: {ex} and {ey}, undefined in one block only"]
            continue
        sx, sy = x.se ** 2, y.se ** 2
        if sx + sy == 0:        # an exact slope (a sign step's gain): equal blocks or a disagreement
            out += [] if ex == ey else [f"{key}: {ex} and {ey} at zero spread"]
            continue
        df = (sx + sy) ** 2 / (sx ** 2 / (x.seeds - 1) + sy ** 2 / (y.seeds - 1))
        band = stats.t.ppf(1 - ERROR_RATE / (2 * len(a)), df) * math.sqrt(sx + sy)
        if not abs(ex - ey) <= band:
            out.append(f"{key}: errors {ex:+.3f} and {ey:+.3f}, band {band:.3f}")
    return out


@pytest.mark.slow       # twice: a second seed block of each measurement
@pytest.mark.parametrize("model", RELEASE_MODELS)
@pytest.mark.parametrize("checks, seeds", [(_conformance, SEEDS), (_first_steps, STEP_SEEDS)],
                         ids=["conformance", "first_step"])
def test_the_seed_margin_is_calibrated_on_a_held_out_block(model, checks, seeds):
    """The gate's margin reads the seeds' spread as the slope's whole noise: a held-out block at the same sizes
    agrees with the gated one within the two-sample band (`_disagreements`). That checks the noise, not a LAW row's
    accuracy: a bias near its threshold (dense block 0's w2, -0.002 in three blocks) misses in some blocks only, and
    the list is the gated block's."""
    assert _disagreements(checks(model), checks(model, first_seed=seeds)) == []


@pytest.mark.slow
def test_a_planted_miss_fires_the_checks_and_the_release_gate(tmp_path, monkeypatch):
    """One model stands for the shared machinery: a renderer fault, two rendered rules whose own checks pass with their
    lr exponents raised by PERTURBATION (executed; every check reads the derivation): one read against the derivation
    fails an own change row of each check upward (beyond the margin),
    one the finite law reads fails its first-step LAW row (its joint conformance row sits below its exponent at these
    widths, so the shift only reaches SMALL_SIZES there); unlisted for each ratchet, and listed they make the release
    tree refuse."""
    from tests.test_release_tree import Rules
    from tools import release_tree
    model = RELEASE_MODELS[0]
    groups = {"release conformance": _conformance, "release first step": _first_steps}
    own = lambda keys, g: {k for k in keys if k[2] == g or k[2].startswith(f"{g} -> ")}  # noqa: E731
    def raised(checks, k):     # a determinate row whose finite slope rose
        before, after = checks(model)[k], checks(model, perturbed=targets)[k]
        finite = math.isfinite(before.measured) and math.isfinite(after.measured)
        return after.undetermined is None and finite and after.measured > before.measured
    def plantable(checks, g):  # own rows, all passing, one a change row closed above (an upward shift can fail it)
        mine = own(checks(model), g)
        return (not own(_missed(checks(model)), g)
                and any(k[1] in ("delta", LAW) and checks(model)[k].side != LOWER for k in mine))
    stepped = _stepped(_release(model))
    read = {k[2].split(" -> ")[0] for k in _first_steps(model) if k[1] == LAW}
    law = next(g for g in stepped if g in read and plantable(_first_steps, g)
               and not own(_missed(_conformance(model)), g))
    exponent = next(g for g in stepped if g not in read and all(plantable(checks, g) for checks in groups.values()))
    targets = (law, exponent)
    fired = {group: _missed(checks(model, perturbed=targets), underpowered=False) for group, checks in groups.items()}
    for group, checks in groups.items():
        planted_keys = set()
        for target in {"release conformance": (exponent,), "release first step": (exponent, law)}[group]:
            mine = {k for k in own(fired[group], target) if k[1] in ("delta", LAW) and raised(checks, k)}
            assert mine, (target, fired[group])
            planted_keys |= mine
        with pytest.raises(AssertionError, match="unlisted") as rejected:
            _ratchet(listed(group, model), checks(model, perturbed=targets))
        assert all(repr(k) in str(rejected.value) for k in planted_keys)
    planted = tuple(known_misses.Miss(group, key, why, "planted", "none", category, model=model)
                    for group, found in fired.items() for key, (category, why) in found.items())
    others = tuple(m for m in known_misses.MISSES if not m.model)    # the gate is silent without release misses
    monkeypatch.setattr(release_tree, "private", lambda: Rules)
    monkeypatch.setattr(release_tree, "head_files", lambda: {"README.md": (0o644, b"readme\n"),
                                                             ".gitignore": (0o644, b"build/")})
    monkeypatch.setattr(known_misses, "MISSES", others)
    assert release_tree.main(tmp_path / "clean") == 0
    monkeypatch.setattr(known_misses, "MISSES", others + planted)
    assert release_tree.main(tmp_path / "planted") == 1 and not (tmp_path / "planted").exists()
