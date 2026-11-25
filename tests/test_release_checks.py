"""Executed checks on every release model (`experiments.release_models`, at its CPU sizes, whose rules are its traced
release config's), so that a wrong init, multiplier or lr exponent is a failing test or a listed miss
(`tests/known_misses.py`, its model named: the miss fails every coefficient of that model and blocks the release,
`tools/release_tree.py`). Shown caught: lr faults (the renderer-fault plant). Eps exponents are not shown caught: no
eps fault is planted, the conformance and first-step runs are in the sign regime, and an eps fault reaches a LAW row
only through the isolated update's departure from sign, which the LAW row divides out up to OFF_SIGN_CAP. Weight decay
is not exercised: the checks claim nothing about it.

Conformance: `validate.module_conformance` on the traced module as released, width to 16 times its base, its gradient
and parameter rows (measured at init) read at the derivation's init gradients. Its change rows are every group's joint
step: the logits' row is not a check of the head's own rule. First step: each group the derivation steps, stepped alone
on the shipped executor (`validate.measure_first_step`, the released rules). A matrix's own output (`_law_uses`) is
compared, as U = sign(G)'s move (the measured one over the isolated update's departure from sign, capped at
OFF_SIGN_CAP), with the sign step's finite-width law on its init kernels times the derivation's step scale
(`tests/sign_law.py`: exact under its premises, so no allowance; its margin the null's own quantile at the row's
shape, seeds and level, `_null`; its input premise read and gated the same way); every other layer output with the
derivation with that group alone stepped (`slope_null.alone`, allowance `validate.SMALL_SIZES`). A check misses where
it fails its allowance plus its seed margin, Bonferroni over the model's checks; is underpowered where that does not
resolve its power target (a LAW row: LAW_POWER, and never passing where its shape's null is not powered); is undefined
where its measured slope is not finite and invalid where its prediction is not; a LAW row whose premise fails is
undetermined; and a listed miss must keep its category. The LAW gates' nulls are checked at each model's level and
LAW row shapes on independent pools of the law's own model, the margin's spread on a held-out seed block; a renderer
fault fires both checks and the release gate, its predictions unchanged. Executed: conformance runs the traced module
with `Traced.param_groups`, which the release arm's groups (`arms.make_groups`) are tied to; the first steps run
`GraphModel` with `torch_model.param_groups`, the same rules.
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
from tests import cached, known_misses, sign_law
from tests.known_misses import RELEASE_MODELS, listed
from tests.sign_law import (EXPECTED_TAIL, SERIES_SHARE, LawCheck, Null, _pair_sums, fourth_moment, law_check,
                             mean_square, statistic, studentized)

WIDTH_RATIOS = (1, 4, 16)
OTHER_RATIOS = (1, 2, 4)        # an axis neither width nor a stack's (experts)
SEEDS = 48                      # the hybrids' conformance checks powered (the power rule at 16 seeds: <= 37)
POOL = 1000                     # the law null's draws per size in each pool, which its resamples subsample
POOLS = 8                       # independent pools per row shape checking the gate's null: their spread is the pool's
NULL_SEEDS = range(POOLS, POOLS + 4)    # the gate's own null pools (pooled), independent of the checking pools
CHECK_TAIL = 100                # the calibration test's resamples per checking pool: this many over the level
RESAMPLE_BLOCK = 4096           # resamples per vectorised block
GATE_CHECKS = 64                # resamples per block the calibration test also reads through the shipped gate
CALIBRATION = 2                 # the declared size tolerance: the gate's false-alarm rate within twice its level
RESOLUTION = 0.01               # the LAW rows' declared slope resolution: the scale of the observed law gaps
LAW_POWER = RESOLUTION / 2      # powered: margin within it, so a missed RESOLUTION gap is a null alarm
POWERED_SHARE = 0.99            # a shape is powered where its null's planted RESOLUTION slope is powered this often
OFF_SIGN_CAP = RESOLUTION / 2   # the most the executed step's departure from sign may add (by design LAW_POWER)
ACTION_TIE = 1e-6               # change over action, equal across seeds within it (above a difference's roundoff)
STEP_SEEDS = 16                 # first-step checks: 8 under-read a few-output law row's spread (held-out calibration)
PERTURBATION = Mono.of(width=Fraction(1, 2))    # the negative control's shift of an lr exponent
NULL_TOKENS = (128, 512)    # the first steps' batches (the Llamas' 8 x 16, V4.1's 8 x 64): the law null's
LAW = "finite law"      # a first-step row's kind when `sign_law` predicts it (else "delta": the derivation's exponent)


def _ratios(traced):
    stacks = set(traced.stacks.values())
    return {axis: WIDTH_RATIOS if axis == "width" else STACK_RATIOS if axis in stacks else OTHER_RATIOS
            for axis in traced.build_axes}


@cached.cache
def _release(model, perturbed=()):
    """The model traced, derived and rendered as released; ``perturbed``: a renderer fault, those parameters' lr
    exponents shifted by PERTURBATION in what the renderer (`arms.parameterize`) returns, the derivation untouched."""
    if not perturbed:
        return release(model, cpu=True)
    render = arms.parameterize

    def faulty(*args, **kwargs):
        rules = render(*args, **kwargs)
        return {**rules, **{name: replace(rules[name], lr=rules[name].lr + PERTURBATION) for name in perturbed}}
    arms._cached_engine.cache_clear()
    arms.parameterize = faulty
    try:
        return release(model, cpu=True)
    finally:
        arms.parameterize = render
        arms._cached_engine.cache_clear()


@cached.cache
def _conformance(model, first_seed=0, perturbed=(), seeds=SEEDS) -> dict:
    """{(axis, quantity, name): Check} of `module_conformance` on the model as released (``perturbed``: `_release`'s
    renderer fault), gradients read at init as measured."""
    r = _release(model, perturbed)
    result = module_conformance(r.build, r.example, r.traced, r.derivation, r.rules, ADAM,
                                ratios=_ratios(r.traced), seeds=seeds, first_seed=first_seed,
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


def _mean_squares(r, uses: dict, ratio, seed, measured) -> dict:
    """{parameter: (the law's mean square (`sign_law.mean_square`), off, action, (fan-in, moved outputs), its input
    premise (`sign_law.fourth_moment`))} of the ``uses`` on the init kernels of the pass ``measured``
    (`measure_first_step` at ``seed``) records, tied to it by bit-equal gradient norms (float64, one thread order). U =
    sign(G), independent of the rendered eps; its zeros are structural only (an output with no cotangent, an input
    column that is zero: any other zero entry raises). ``action``: the norm of the isolated update's output X ΔWᵀ
    (`StepMeasure.updates`, per unit lr); ``off``: its log over lr U's."""
    graph = r.traced.graph
    batch, seq = r.example(None)[0].shape
    model, _, _, rec, _ = backward_pass(graph, ADAM, r.traced.base_sizes, {"width": ratio}, batch=batch, seq=seq,
                                        seed=seed, base_depth=graph.base_depths, data=None, derivation=r.derivation,
                                        init_independent_of=("depth",), rules=r.rules)
    norms = {_key(k): float(p.grad.pow(2).sum()) for k, p in model.params.items() if p.grad is not None}
    assert norms == measured.grad_f2, f"the kernels' pass is not the measured step's at width ratio {ratio}, seed {seed}"
    groups = {g["name"]: g for g in param_groups(model, 1.0, DEFAULT_EPS, optimizer=ADAM, base_betas=DEFAULT_BETAS)}
    out = {}
    for name, op in uses.items():
        (key,) = [k for k in model.params if _key(k)[0] == name]
        (x,), (y,) = rec[op.inputs[0].name], rec[op.output.name]
        n, grad = x.shape[-1], model.params[key].grad
        assert grad.shape[-1] == n, f"{name}: stored {tuple(grad.shape)}, not (outputs..., fan-in {n})"
        G, X = grad.reshape(-1, n), x.detach().reshape(-1, n)
        trailing = [math.prod(y.shape[k:]) for k in range(y.dim())]
        assert len(G) in trailing, f"{name}: its output's trailing dims {tuple(y.shape)} are not its {len(G)} outputs"
        D = y.grad.detach().reshape(-1, len(G))
        rows, cols = (D != 0).any(0), (X != 0).any(0)
        assert bool(((G != 0) == (rows[:, None] & cols[None, :])).all()), f"{name}: a zero gradient entry no " \
            "structural zero explains"
        U, Xc = torch.sign(G[:, cols]), X[:, cols]
        action = float((X @ measured.updates[_key(key)].reshape(-1, n).T).norm())
        sign = groups[key]["lr"] * float((Xc @ U.T).norm())
        assert sign > 0 or action == 0, f"{name}: its update moves its output, U does not"
        if action == 0:     # no move: its measured change is zero, so the row is `_undefined`
            out[name] = 0.0, math.nan, action, (Xc.shape[1], int(rows.sum())), math.nan
            continue
        out[name] = (mean_square(Xc, D, rows), math.log(action / sign), action, (Xc.shape[1], int(rows.sum())),
                     fourth_moment(Xc, D, rows))
    return out


def _undefined(values) -> str | None:
    """Why a row's measurement is undefined (``values``: RMS changes, sizes x seeds): its per-width mean RMS and the
    widths where a seed's change is zero (the step leaves it unchanged) or not finite, which have no log; None if
    every value is positive and finite."""
    bad = [ratio for ratio, v in zip(WIDTH_RATIOS, values) if not all(math.isfinite(a) and a > 0 for a in v)]
    if not bad:
        return None
    means = ", ".join(f"{np.mean(v):.3g}" for v in values)
    return f"undefined: per-width mean RMS {means} at ratios {WIDTH_RATIOS}; a zero or non-finite change at {bad}"


@cached.cache
def _first_steps(model, first_seed=0, perturbed=(), seeds=STEP_SEEDS, level=None) -> dict:
    """{("width", kind, "group -> tensor"): Check}: each stepped group's first step alone, its layer outputs' change
    slope along width (``perturbed``: `_release`'s renderer fault). A `_law_uses` matrix's own output (kind LAW), over
    the executed update's departure from sign, against the finite law on that seed's init kernels times the
    derivation's step scale (`_step_scale`: the rendered rules are only executed; `sign_law.law_check`); every other
    output (kind "delta") against the derivation with that group alone stepped (selections re-drawn, as the measured
    step re-draws them), read as conformance reads a change row (`validate.compared`: undetermined across a crossover
    or on violated requirements, one-sided where bounded). A row with a zero or non-finite change is undefined
    (`_undefined`). Each LAW row carries its shape's null (`_null`) at ``level`` (default: `_level` of the checks)."""
    from tests.slope_null import alone, evaluated
    r = _release(model, perturbed)
    graph, d = r.traced.graph, r.derivation    # release_derivation: todo O20 (#418's declared P_eff at this shape)
    batch, seq = r.example(None)[0].shape
    assert batch * seq in NULL_TOKENS, "the law statistic's null is not calibrated at this batch"
    groups = _stepped(r)
    assert [g for g in groups if r.rules[g].lr is None] == [], "a group the derivation steps has no rendered lr"
    uses = {g: op for g, op in _law_uses(graph).items() if g in groups}
    drawn = range(first_seed, first_seed + seeds)
    runs, squares = {ratio: [] for ratio in WIDTH_RATIOS}, {ratio: [] for ratio in WIDTH_RATIOS}
    for ratio in WIDTH_RATIOS:
        for seed in drawn:
            m = measure_first_step(graph, ADAM, r.traced.base_sizes, {"width": ratio}, batch=batch, seq=seq, seed=seed,
                                   base_depth=graph.base_depths, derivation=d, rules=r.rules,
                                   groups={g: [g] for g in groups}, updates=uses)
            squares[ratio].append(_mean_squares(r, uses, ratio, seed, m))
            runs[ratio].append(replace(m, updates={}))
    x = np.log(np.array(WIDTH_RATIOS, dtype=float))
    checks = {}
    for g in groups:
        outputs = _layer_outputs(graph, g)
        assert outputs, f"{g} writes no tensor: its first step goes unchecked"
        measured = {t: [[m.changes[g][t] for m in runs[ratio]] for ratio in WIDTH_RATIOS] for t in outputs}
        for t, values in list(measured.items()):
            if (why := _undefined(values)) is not None:
                kind = LAW if g in uses and t == uses[g].output.name else "delta"
                checks["width", kind, f"{g} -> {t}"] = Check("delta", f"{g} -> {t}", math.nan, math.nan, math.nan,
                                                             seeds, undetermined=why)
                del measured[t]
        if g in uses and (t := uses[g].output.name) in measured:
            for ratio, values in zip(WIDTH_RATIOS, measured[t]):     # change / action: one constant across seeds
                tie = [v / a[g][2] for v, a in zip(values, squares[ratio])]
                assert max(tie) / min(tie) - 1 < ACTION_TIE, f"{g}: its measured change is not its update's action"
            scale = _step_scale(d, uses[g])
            law = [[a[g][0] * scale.value(AxisRatios(width=ratio)) ** 2 for a in squares[ratio]]
                   for ratio in WIDTH_RATIOS]
            off = [[a[g][1] for a in squares[ratio]] for ratio in WIDTH_RATIOS]
            shapes = tuple(squares[ratio][0][g][3] for ratio in WIDTH_RATIOS)
            assert all(a[g][3] == shape for shape, ratio in zip(shapes, WIDTH_RATIOS) for a in squares[ratio]), \
                f"{g}: its (fan-in, outputs) differ over seeds, so one null shape does not calibrate it"
            premise = [[a[g][4] for a in squares[ratio]] for ratio in WIDTH_RATIOS]
            checks["width", LAW, f"{g} -> {t}"] = law_check(f"{g} -> {t}", x, measured.pop(t), law, off, premise,
                                                            shapes)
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
                    "delta", f"{g} -> {t}", math.nan, f.slope, f.se, seeds,
                    undetermined=f"frozen zero: {param}, zero-init and frozen, has no grown scale, so the "
                                 "derivation cannot evaluate this step alone")
            continue
        unsound = e.unsound_along({"width": Fraction(1)})
        crossed = e.crossed_along("width", WIDTH_RATIOS, step=1, tolerance=SMALL_SIZES)
        one_sided = bounds(e, e, "width", ADAM)
        for t, f in slopes.items():
            check = compared(("delta", t), e.delta[t], f, seeds, "width", WIDTH_RATIOS, unsound=unsound,
                             crossed=crossed, one_sided=one_sided, stated=e.stated)
            checks["width", "delta", f"{g} -> {t}"] = replace(check, name=f"{g} -> {t}")
    level = _level(checks) if level is None else level
    return {key: replace(c, null=_null(batch * seq, c.shapes, seeds, level))
            if isinstance(c, LawCheck) and math.isfinite(c.engine) else c for key, c in checks.items()}


def _missed(checks: dict, underpowered: bool = True, level: float | None = None) -> dict:
    """{key: (category, why)} of the checks undetermined (with why), undefined (a measured slope that is not finite:
    undetermined), "invalid" (a finite measured slope against a prediction that is not: no comparison), failing
    their allowance plus their margin ("miss") or (``underpowered``) not resolving their power target, Bonferroni over
    all of them (`_level`) unless ``level`` is given. A LAW row's allowance is 0 (the law is exact under its premises),
    its margin and power its null's (`sign_law.LawCheck`: a shape the null does not power never passes) at target
    LAW_POWER; its input premise failing (`LawCheck.premise_failure`) or an executed step whose departure from sign
    adds OFF_SIGN_CAP or more leaves it undetermined. An exponent row's allowance and target are SMALL_SIZES."""
    level = _level(checks) if level is None else level
    out = {}
    for key, c in checks.items():
        law = isinstance(c, LawCheck)
        if c.undetermined is None and not math.isfinite(c.measured):
            c = replace(c, undetermined=f"undefined: measured slope {c.measured}")
        if c.undetermined is None and not (math.isfinite(c.engine) and math.isfinite(c.se)):
            out[key] = "invalid", f"{c}: a prediction that is not finite (se {c.se})"
            continue
        if law and c.undetermined is None and (why := c.premise_failure(level)) is not None:
            c = replace(c, undetermined=why)
        if law and c.undetermined is None and abs(c.correction) >= OFF_SIGN_CAP:
            c = replace(c, undetermined=f"off sign: the executed step's departure from sign adds {c.correction:+.4f} "
                                        "to its slope")
        if c.undetermined is not None:
            out[key] = f"undetermined ({c.undetermined.split(':')[0]})", str(c)
        elif (why := c.failure(0.0 if law else SMALL_SIZES, level)) is not None:
            out[key] = "miss", why
        elif underpowered and (n := c.seeds_needed(LAW_POWER if law else SMALL_SIZES, level)) is not None:
            out[key] = "underpowered", f"{c}: underpowered, needs ~{n} seeds"
    return out


def _level(checks: dict) -> float:
    """The gate's level: ERROR_RATE split over the checks (`n_tests`)."""
    return ERROR_RATE / n_tests(list(checks.values()))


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


def _inputs(tokens: int, n: int, gen) -> torch.Tensor:
    """A draw of the law's premise at the checks' data law: n Gaussian columns over ``tokens`` rows, their covariance
    the CPU vocab's token collisions."""
    ids = torch.randint(0, CPU["vocab"], (tokens,), generator=gen)
    return torch.randn(CPU["vocab"], n, generator=gen, dtype=torch.float64)[ids]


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


@cached.cache
def _pool(tokens: int, shapes: tuple, seed: int) -> list:
    """POOL draws per size of the law's own model at one row's shapes ((fan-in, outputs) per width ratio): `_inputs`,
    Gaussian cotangents independent of them, one sign step; (the step's output RMS, `mean_square`, `fourth_moment`).
    Each size draws on its own, as the release fit's seeds do (each width's batch is drawn after its init)."""
    gen = torch.Generator().manual_seed(seed)
    out = []
    for n, m in shapes:
        drawn = []
        for _ in range(POOL):
            inputs = _inputs(tokens, n, gen)
            cotangents = torch.randn(tokens, m, generator=gen, dtype=torch.float64)
            change = float((torch.sign(cotangents.T @ inputs) @ inputs.T).pow(2).mean().sqrt())
            moved = torch.ones(m, dtype=torch.bool)
            drawn.append((change, mean_square(inputs, cotangents, moved), fourth_moment(inputs, cotangents, moved)))
        out.append(np.array(drawn))
    return out


def _resamples(pool, seeds: int, count: int, seed: int):
    """``count`` resamples of ``seeds`` distinct draws per size from ``pool`` (without replacement, so each resample is
    marginally ``seeds`` fresh draws of the null), in blocks: (RMS, law, premise), each (block, sizes, seeds)."""
    rng = np.random.default_rng(seed)
    for start in range(0, count, RESAMPLE_BLOCK):
        size = min(RESAMPLE_BLOCK, count - start)
        drawn = np.stack([p[np.argpartition(rng.random((size, len(p))), seeds, axis=1)[:, :seeds]] for p in pool],
                         axis=1)
        yield drawn[..., 0], drawn[..., 1], drawn[..., 2]


@cached.cache
def _null(tokens: int, shapes: tuple, seeds: int, level: float) -> Null:
    """A LAW row's null at its shape, batch, seed count and gate level: EXPECTED_TAIL over the level resamples of the
    gate's own pools (NULL_SEEDS, pooled). The gate's quantile of |studentized error| and of the premise statistic; the
    shape powered where the margin (quantile times se; se does not move with a slope, a per-size scale) is within
    LAW_POWER in at least POWERED_SHARE of resamples, so a RESOLUTION gap fails beyond it (else the seeds its
    POWERED_SHARE margin needs, by 1/√seeds). Each resample is marginally exact (distinct draws); its tail is as good as
    the pooled draws: the calibration test checks it on independent pools, not on fresh draws."""
    pool = [np.concatenate(sizes) for sizes in zip(*(_pool(tokens, shapes, seed) for seed in NULL_SEEDS))]
    x = np.log(np.array(WIDTH_RATIOS, dtype=float))
    law, premise, ses = [], [], []
    for measured, predicted, read in _resamples(pool, seeds, math.ceil(EXPECTED_TAIL / level), NULL_SEEDS[0]):
        slope, engine, se = statistic(x, measured ** 2, predicted)
        law.append(np.abs(slope - engine) / se)
        premise.append(np.abs(studentized(read)))
        ses.append(se)
    law = np.sort(np.concatenate(law))
    margins = float(np.quantile(law, 1 - level)) * np.concatenate(ses)
    powered = float(np.mean(margins <= LAW_POWER)) >= POWERED_SHARE
    needs = None if powered else math.ceil(seeds * (float(np.quantile(margins, POWERED_SHARE)) / LAW_POWER) ** 2)
    return Null(law, np.sort(np.concatenate(premise)), powered, needs)


def _upper(rates) -> float:
    """The one-sided 95% upper bound of the mean of independent pools' rates (Student t over the pools)."""
    rates = np.asarray(rates, dtype=float)
    return float(rates.mean() + stats.t.ppf(0.95, len(rates) - 1) * rates.std(ddof=1) / math.sqrt(len(rates)))


@pytest.mark.slow       # an hour or more: POOLS + 4 pools of POOL sign steps per size at each LAW row shape
@pytest.mark.parametrize("model", RELEASE_MODELS)
def test_the_law_gate_is_calibrated_at_its_level_and_its_rows_shapes(model):
    """The LAW rows' gate at the model's own level (`_level` of its first steps), batch and every LAW row shape: each
    row's null (`_null`, its own pools) checked on POOLS independent pools of the law's own model at the checks' data
    law (token collisions), STEP_SEEDS draws per size, CHECK_TAIL over the level resamples each. Over the pools
    (`_upper`, the pool's own uncertainty): the law gate's and the premise gate's false-alarm rates are within
    CALIBRATION times the level. Where the null powers the shape, a RESOLUTION slope planted in the measured change
    is powered and missed jointly at most at that rate, and where the fan grows the engine's limit reading (each step
    coherent from the base: the mean square grows like the fan squared) fails in every resample; where it does not,
    every release row of that shape is read underpowered or worse, never passing. GATE_CHECKS resamples per block are
    read through the shipped gate too (`law_check`, `LawCheck.failure`, `premise_failure`): same error, margin,
    premise and verdicts. The pools are bootstraps too: the check is the null's size
    across pools of POOL draws, not against fresh draws."""
    checks = _first_steps(model)
    level, missed = _level(checks), _missed(checks)
    batch, seq = _release(model).example(None)[0].shape
    x = np.log(np.array(WIDTH_RATIOS, dtype=float))
    planted = np.exp(2 * RESOLUTION * x)[:, None]
    rows = [(key, c) for key, c in checks.items() if isinstance(c, LawCheck) and c.null is not None]
    found = {}
    for shapes in sorted({c.shapes for _, c in rows}):
        null = next(c.null for _, c in rows if c.shapes == shapes)
        q, q_premise = null.quantile("law", level), null.quantile("premise", level)
        limit = np.array([[float(n) ** 2] for n, _ in shapes])
        rates = {"alarms": [], "premise alarms": [], "missed": [], "limit passed": []}
        for seed in range(POOLS):
            counts = dict.fromkeys(rates, 0)
            total = 0
            for measured, predicted, read in _resamples(_pool(batch * seq, shapes, seed), STEP_SEEDS,
                                                        math.ceil(CHECK_TAIL / level), seed):
                slope, engine, se = statistic(x, measured ** 2, predicted)
                premise = studentized(read)
                assert np.isfinite(slope - engine).all() and np.isfinite(se).all() and np.isfinite(premise).all()
                alarms, premise_alarms = np.abs(slope - engine) > q * se, np.abs(premise) > q_premise
                for k in range(min(GATE_CHECKS, len(measured))):     # the vectorised gate is the shipped one
                    c = replace(law_check("null", x, measured[k], predicted[k], 0.0, read[k], shapes), null=null)
                    assert (c.error, c.margin(level), c.premise) == pytest.approx(
                        (slope[k] - engine[k], q * se[k], premise[k]), rel=1e-12, abs=1e-15)
                    assert (c.failure(0.0, level) is not None, c.premise_failure(level) is not None) == (
                        alarms[k], premise_alarms[k])
                counts["alarms"] += int(alarms.sum())
                counts["premise alarms"] += int(premise_alarms.sum())
                slope, engine, se = statistic(x, measured ** 2 * planted, predicted)
                counts["missed"] += int(((q * se <= LAW_POWER) & (np.abs(slope - engine) <= q * se)).sum())
                slope, engine, se = statistic(x, measured ** 2, np.broadcast_to(limit, measured.shape))
                counts["limit passed"] += int((np.abs(slope - engine) <= q * se).sum())
                total += len(measured)
            for name, count in counts.items():
                rates[name].append(count / total)
        found[shapes] = {name: _upper(r) for name, r in rates.items()} | {
            "limit passed": max(rates["limit passed"]), "powered": null.powered,
            "passing rows": [key for key, c in rows if c.shapes == shapes and key not in missed]}
    grows = lambda shapes: shapes[-1][0] > shapes[0][0]   # noqa: E731
    bad = {shapes: f for shapes, f in found.items()
           if f["alarms"] > CALIBRATION * level or f["premise alarms"] > CALIBRATION * level
           or (f["missed"] > CALIBRATION * level or grows(shapes) and f["limit passed"] > 0 if f["powered"]
               else f["passing rows"])}
    assert found and bad == {}, (level, bad)


def test_an_invalid_prediction_is_its_own_category_and_fails_a_listed_miss():
    """A prediction whose seeds' mean is not positive at a size (the leave-two-out estimate can be negative) reads
    "invalid", not "miss": a listed miss that turns invalid fails the ratchet."""
    x = np.log(np.array(WIDTH_RATIOS, dtype=float))
    law = np.ones((len(WIDTH_RATIOS), STEP_SEEDS))
    law[1] = -1.0
    key = ("width", LAW, "a")
    premise = np.random.default_rng(0).normal(0, 1, law.shape)
    checks = {key: law_check("a", x, np.ones_like(law), law, 0.0, premise)}
    assert _missed(checks)[key][0] == "invalid"
    with pytest.raises(AssertionError, match="another category"):
        _ratchet({key: "miss"}, checks)


def test_the_off_sign_correction_is_signed_and_capped():
    """`law_check`'s correction on hand-made draws: a uniform 3% damping of every executed step (off = log 0.97 at
    every width and seed) adds no correction and leaves the error as without it; a damping that grows with width beyond
    OFF_SIGN_CAP reads the row undetermined (`_missed`)."""
    rng = np.random.default_rng(0)
    x = np.log(np.array(WIDTH_RATIOS, dtype=float))
    law = rng.uniform(1, 2, (len(WIDTH_RATIOS), STEP_SEEDS))
    measured = np.sqrt(law) * rng.normal(1, 0.01, law.shape)
    premise = rng.normal(0, 1, law.shape)
    clean = law_check("a", x, measured, law, 0.0, premise)
    damped = law_check("a", x, measured * 0.97, law, math.log(0.97), premise)
    assert damped.correction == pytest.approx(0, abs=1e-12)
    assert damped.measured - damped.engine == pytest.approx(clean.measured - clean.engine, abs=1e-12)
    off = -1.5 * OFF_SIGN_CAP * x[:, None] * np.ones(STEP_SEEDS)
    growing = replace(law_check("a", x, measured * np.exp(off), law, off, premise),
                      null=_stub_null(True))
    assert growing.correction == pytest.approx(-1.5 * OFF_SIGN_CAP)
    assert _missed({("width", LAW, "a"): growing})[("width", LAW, "a")][0] == "undetermined (off sign)"


def _stub_null(powered: bool, quantile: float = 3.0, premise: float = 1e9) -> Null:
    """A null whose law and premise quantiles are ``quantile`` and ``premise`` at any level down to 1e-3."""
    return Null(np.full(EXPECTED_TAIL * 1000, quantile), np.full(EXPECTED_TAIL * 1000, premise), powered,
                None if powered else 64)


def test_a_law_row_gates_at_its_null_quantile_and_an_unpowered_shape_never_passes():
    """A LAW row's margin is its null's quantile times its se (an error just inside passes, just outside misses); a
    shape its null does not power reads underpowered however small the row's se, never passing; a premise beyond its
    null's quantile reads undetermined (premise); a null too small for the level raises."""
    x = np.log(np.array(WIDTH_RATIOS, dtype=float))
    rng = np.random.default_rng(0)
    law = rng.uniform(1, 2, (len(WIDTH_RATIOS), STEP_SEEDS))
    row = law_check("a", x, np.sqrt(law) * rng.normal(1, 0.01, law.shape), law, 0.0, rng.normal(0, 1, law.shape))
    key, level, ratio = ("width", LAW, "a"), 1e-3, abs(row.error) / row.se
    for factor, category in ((1.01, None), (0.99, "miss")):
        c = replace(row, null=_stub_null(True, factor * ratio))
        assert c.margin(level) == pytest.approx(factor * ratio * c.se)
        assert _missed({key: c}, underpowered=False, level=level).get(key, (None,))[0] == category
    assert _missed({key: replace(row, null=_stub_null(False, 1.01 * ratio))}, level=level)[key][0] == "underpowered"
    unequal = replace(row, premise=10.0, null=_stub_null(True, 1.01 * ratio, premise=9.9))
    assert _missed({key: unequal}, level=level)[key][0] == "undetermined (premise)"
    with pytest.raises(ValueError, match="do not reach"):
        _stub_null(True).quantile("law", level / 2)


@pytest.mark.parametrize("block", [sign_law.BLOCK, 2 ** 6])
def test_the_series_pair_sum_is_the_exact_one(block, monkeypatch):
    """`sign_law._pair_sums` (the geometric series where an output's largest pair share is below SERIES_SHARE, exact
    blocks elsewhere) equals the direct pair sum to roundoff on shapes that take both paths, small fans included, in
    one block and in many (``block``)."""
    monkeypatch.setattr(sign_law, "BLOCK", block)
    gen = torch.Generator().manual_seed(0)
    paths = set()
    for tokens, n, m in ((24, 9, 3), (64, 7, 4), (128, 32, 8), (16, 40, 5), (128, 128, 32), (128, 512, 64)):
        ids = torch.randint(0, 60, (tokens,), generator=gen)
        X = torch.randn(60, n, generator=gen, dtype=torch.float64)[ids]
        A = torch.randn(tokens, m, generator=gen, dtype=torch.float64).T @ X
        Q, a2 = (A ** 2).sum(1), A ** 2
        C = X.T @ X
        C.fill_diagonal_(0)
        exact = torch.stack([(a[:, None] * a[None, :] * C / (q - b[:, None] - b[None, :]).fill_diagonal_(1)).sum()
                             for a, q, b in zip(A, Q, a2)])
        paths |= set((a2.topk(2, dim=1).values.sum(1) / Q < SERIES_SHARE).tolist())
        assert float((_pair_sums(X, A, Q) - exact).abs().max()) <= 1e-14 * float((X ** 2).sum())
    assert paths == {True, False}


def test_the_premise_statistic_has_mean_zero_under_the_premise_and_fires_on_unequal_columns():
    """`fourth_moment` averaged over draws of the law's premise (collision covariance, iid columns, cotangents
    independent) is 0 within a z band at ERROR_RATE; columns of unequal scale (half of them 3 times the rest, a
    scale mixture as unequal per-head covariances give) put it beyond that band."""
    gen = torch.Generator().manual_seed(0)
    tokens, n, outputs, draws = 32, 16, 4, 4000
    scale = torch.ones(n, dtype=torch.float64)
    scale[n // 2:] = 3
    reads = {False: [], True: []}
    moved = torch.ones(outputs, dtype=torch.bool)
    for _ in range(draws):
        ids = torch.randint(0, 12, (tokens,), generator=gen)
        X = torch.randn(12, n, generator=gen, dtype=torch.float64)[ids]
        D = torch.randn(tokens, outputs, generator=gen, dtype=torch.float64)
        for unequal in reads:
            reads[unequal].append(fourth_moment(X * scale if unequal else X, D, moved))
    z = stats.norm.isf(ERROR_RATE / 2)
    band = {k: z * np.std(v, ddof=1) / math.sqrt(draws) for k, v in reads.items()}
    assert abs(np.mean(reads[False])) <= band[False]
    assert np.mean(reads[True]) > band[True]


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
    agrees with the gated one within the two-sample band (`_disagreements`). It checks the spread only (a bias both
    blocks share cancels): the LAW gate's level and resolution are `test_the_law_gate_is_calibrated_...`'s."""
    assert _disagreements(checks(model), checks(model, first_seed=seeds)) == []


@pytest.mark.slow
def test_a_planted_miss_fires_the_checks_and_the_release_gate(tmp_path, monkeypatch):
    """One model stands for the shared machinery: a renderer fault (`_release`: in the rules the renderer returns), two
    rendered rules whose own checks pass with their lr exponents raised by PERTURBATION. Every check's prediction is
    unchanged (the derivation and the kernels are; a LAW row's off sign cancels the lr in its correction, to roundoff);
    one row read against the derivation fails an own change row of each check upward (beyond the margin), one the finite
    law reads fails its first-step LAW row (its joint conformance row sits below its exponent at these widths, so the
    shift only reaches SMALL_SIZES there); unlisted for each ratchet, and listed they make the release tree refuse."""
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
    planted_release = _release(model, perturbed=targets)
    assert all(planted_release.rules[g].lr != _release(model).rules[g].lr for g in targets)
    for checks in groups.values():
        clean, faulty = checks(model), checks(model, perturbed=targets)
        assert clean.keys() == faulty.keys()
        moved = [k for k in clean if not (math.isclose(clean[k].engine, faulty[k].engine, abs_tol=1e-9)
                                          or math.isnan(clean[k].engine) and math.isnan(faulty[k].engine))]
        assert moved == [], f"the renderer fault moved these predictions: {moved}"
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
