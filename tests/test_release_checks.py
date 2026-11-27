"""Executed checks on every release model (`experiments.release_models`, at its CPU sizes, whose rules are its traced
release config's), so that a wrong init, multiplier or lr exponent is a failing test or a non-passing release row
(`tests/release_status.py`: each blocks its model's export and fails its coefficients; a "miss" is also a strict xfail
naming its owner). Shown caught: lr faults (the renderer-fault plant). Eps exponents are not shown caught: no eps fault
is planted, the runs are in the sign regime, and an eps fault reaches a LAW row only through the isolated update's
departure from sign, which the LAW row divides out up to OFF_SIGN_CAP. Weight decay is not exercised.

Conformance: `validate.module_conformance` on the traced module as released, width to 16 times its base, its gradient
and parameter rows (measured at init) read at the derivation's init gradients. Its change rows are every group's joint
step: the logits' row is not a check of the head's own rule. First step: each group the derivation steps, stepped alone
on the shipped executor (`validate.measure_first_step`, the released rules). A matrix's own output (`_law_uses`) is
compared, as U = sign(G)'s move, with the sign step's finite-width law on its init kernels times the derivation's step
scale (`tests/sign_law.py`), gated at the row's own null: rotations of its inputs at its own cotangents and Gram, exact
under the law's premise, which the row's own rotation test (`premise_p`) must not refute, else the row is unresolved.
Every other layer output is compared with the derivation with that group alone stepped (`slope_null.alone`,
allowance `validate.SMALL_SIZES`). A check misses where it fails its gate, Bonferroni over the model's checks; is
underpowered where that does not resolve its power target; is undefined where its measured slope is not finite and
invalid where its prediction is not; the release status must equal these readings. The LAW null is calibrated on fresh
draws of the premise and held out on each row's rotations, the margin's spread on a held-out seed block; a renderer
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
from experiments.release_models import CPU, CPU_ARCH, V41_TRACE_SEQ, config, names, release, trained
from tensor_engine import ADAM, Mono
from tensor_engine.assumptions import GradientScale
from tensor_engine.bounds import LOWER, bounds
from tensor_engine.errors import MissingScale
from tensor_engine.frontend import _load_check_buffers
from tensor_engine.parameterization import STEP_FIELDS
from tensor_engine.torch_model import AxisRatios, _measuring_param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS
from tensor_engine.validate import (ERROR_RATE, SMALL_SIZES, STACK_RATIOS, Check, Finding, _backward_pass,
                                    compared, fit, measure_first_step, module_conformance, n_tests)
from tests import cached, known_misses, release_status
from tests.known_misses import RELEASE_MODELS
from tests.sign_law import (LawCheck, _pair_sums, law_check, law_statistic, mean_square, move, moves, null_draws,
                            premise_p, rank, row_null)

WIDTH_RATIOS = (1, 4, 16)
OTHER_RATIOS = (1, 2, 4)        # an axis neither width nor a stack's (experts)
SEEDS = 48                      # the hybrids' conformance checks powered (the power rule at 16 seeds: <= 37)
CELL_DRAWS = 128                # a LAW row's rotations per size, design and held out each (`_cell_draws` per seed)
MIN_CELL_DRAWS = 4              # at least this many per cell, so a cell's conditional law has a spread to resample
EXPECTED_ALARMS = 20            # the fresh-draw test's null resamples: this many beyond its quantiles
CRITICAL_ALARMS = 100           # the null's resamples: this many beyond its quantiles
POWERED = 0.99                  # powered row: this share of its null's resamples resolves LAW_POWER
PREMISE_LEVEL = ERROR_RATE      # a LAW row whose premise reads p at most this over the model's LAW rows is unresolved
CALIBRATION = 2                 # the declared size tolerance: the gate's false-alarm rate within twice its level
RESOLUTION = 0.01               # the LAW rows' declared slope resolution: the scale of the observed law gaps
LAW_POWER = RESOLUTION / 2      # powered: margin within it, so a missed RESOLUTION gap is a null alarm
OFF_SIGN_CAP = RESOLUTION / 2   # the most the executed step's departure from sign may add (by design LAW_POWER)
ACTION_TIE = 1e-6               # change over action, equal across seeds within it (above a difference's roundoff)
STEP_SEEDS = 16                 # first-step checks: 8 under-read a few-output law row's spread (held-out calibration)
PERTURBATION = Mono.of(width=Fraction(1, 2))    # the negative control's shift of an lr exponent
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
def _conformance(model, first_seed=0, perturbed=(), seeds=SEEDS, axes=None) -> dict:
    """{(axis, quantity, name): Check} of `module_conformance` on the model as released (``perturbed``: `_release`'s
    renderer fault; ``axes``: those measured, default all), gradients read at init as measured. Each axis is measured
    on its own (its alignment verdicts at its own tests' share), so parts run apart read as a whole run does."""
    r = _release(model, perturbed)
    out = {}
    for axis in axes or tuple(_ratios(r.traced)):
        result = module_conformance(r.build, r.example, r.traced, r.derivation, r.rules, ADAM,
                                    ratios=_ratios(r.traced), seeds=seeds, first_seed=first_seed,
                                    gradient_scale=GradientScale.INIT, axes=(axis,))
        out.update({(a, c.quantity, c.name): c for a, checks in result.items() for c in checks})
    return out


def _buffers(r, ratio):
    """Loads a `GraphModel`'s fixed graph buffers from the module built at width ``ratio`` (the frontend's map, stacked
    buffers per layer); None where the graph holds none."""
    if not any("buffer" in op.attrs and "buffer_family" not in op.attrs for op in r.traced.graph.ops):
        return None
    sizes = {axis: base * (ratio if axis == "width" else 1) for axis, base in r.traced.bases.items()
             if axis in r.traced.build_axes}
    return lambda model: _load_check_buffers(r.traced, r.build(**sizes), model)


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


def _cell_draws(seeds: int) -> int:
    """A LAW row's rotations per cell, design and held out each: CELL_DRAWS per size over the seeds."""
    return max(MIN_CELL_DRAWS, -(-CELL_DRAWS // seeds))


def _mean_squares(r, uses: dict, ratio, seed, measured, draws: int) -> dict:
    """{parameter: (the law's mean square (`sign_law.mean_square`), off, action, (fan-in, outputs), `sign_law.moves`,
    the row's own (move, law), then 2 ``draws`` `sign_law.null_draws`: design, held out)} of the ``uses`` on the
    init kernels of the pass
    ``measured`` (`measure_first_step` at ``seed``) records, tied to it by bit-equal gradient norms (float64, one
    thread order). U = sign(G), independent of the rendered eps; its zeros are structural only (an output with no
    cotangent, an input column that is zero: any other zero entry raises).
    ``action``: the norm of the isolated update's output X ΔWᵀ (`StepMeasure.updates`, per unit lr); ``off``: its log
    over lr U's."""
    graph = r.traced.graph
    batch, seq = r.example(None)[0].shape
    model, _, _, rec, _ = _backward_pass(graph, ADAM, r.traced.base_sizes, {"width": ratio}, batch=batch, seq=seq,
                                         seed=seed, base_depth=graph.base_depths, data=None, derivation=r.derivation,
                                         init_independent_of=("depth",), rules=r.rules, buffers=_buffers(r, ratio))
    norms = {_key(k): float(p.grad.pow(2).sum()) for k, p in model.params.items() if p.grad is not None}
    assert norms == measured.grad_f2, f"the kernels' pass is not the measured step's at width ratio {ratio}, seed {seed}"
    groups = {g["name"]: g for g in _measuring_param_groups(model, 1.0, DEFAULT_EPS, optimizer=ADAM,    # as executed
                                                            base_betas=DEFAULT_BETAS)}
    gen = torch.Generator().manual_seed(seed * len(WIDTH_RATIOS) + WIDTH_RATIOS.index(ratio))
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
            out[name] = 0.0, math.nan, action, (Xc.shape[1], len(G)), (math.nan, math.nan), None
            continue
        law, pair = mean_square(Xc, D, rows), moves(Xc, D, gen)
        out[name] = (law, math.log(action / sign), action, (Xc.shape[1], len(G)), pair,
                     np.concatenate([[(pair[0], law)], null_draws(Xc, D, rows, gen, 2 * draws)]))
    return out


def _past_crossover(rule) -> list[str]:
    """The crossovers past which ``rule``'s step coefficients are undetermined at some of WIDTH_RATIOS
    (`Rule.past_crossover`; no build's evidence confirms a premised location here)."""
    return [str(p) for p in rule.past_crossover
            if set(p.fields) & set(STEP_FIELDS) and any(p.excludes({"width": ratio}) for ratio in WIDTH_RATIOS)]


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
def _first_steps(model, first_seed=0, perturbed=(), seeds=STEP_SEEDS, only=()) -> dict:
    """{("width", kind, "group -> tensor"): Check}: each stepped group's first step alone, its layer outputs' change
    slope along width (``perturbed``: `_release`'s renderer fault). A `_law_uses` matrix's own output (kind LAW), over
    the executed update's departure from sign, against the finite law on that seed's init kernels times the
    derivation's step scale (`_step_scale`: the rendered rules are only executed; `sign_law.law_check`); every other
    output (kind "delta") against the derivation with that group alone stepped (selections re-drawn, as the measured
    step re-draws them), read as conformance reads a change row (`validate.compared`: undetermined across a crossover
    or on violated requirements, one-sided where bounded). A row with a zero or non-finite change is undefined
    (`_undefined`); a group's rows are undetermined where its step's rule is past a crossover at these widths
    (`_past_crossover`: executed there, as the measuring executors run it, not derived). Each LAW row carries its null at the checks' level (`row_null` on its design rotations); ``only``:
    the groups stepped (default all)."""
    from tests.slope_null import alone, evaluated
    r = _release(model, perturbed)
    graph, d = r.traced.graph, r.derivation    # release_derivation: todo O28 (#418's declared P_eff at this shape)
    batch, seq = r.example(None)[0].shape
    groups = [g for g in _stepped(r) if not only or g in only]
    assert [g for g in groups if r.rules[g].lr is None] == [], "a group the derivation steps has no rendered lr"
    uses = {g: op for g, op in _law_uses(graph).items() if g in groups}
    drawn = range(first_seed, first_seed + seeds)
    runs, squares = {ratio: [] for ratio in WIDTH_RATIOS}, {ratio: [] for ratio in WIDTH_RATIOS}
    for ratio in WIDTH_RATIOS:
        for seed in drawn:
            m = measure_first_step(graph, ADAM, r.traced.base_sizes, {"width": ratio}, batch=batch, seq=seq, seed=seed,
                                   base_depth=graph.base_depths, derivation=d, rules=r.rules,
                                   groups={g: [g] for g in groups}, updates=uses, buffers=_buffers(r, ratio))
            squares[ratio].append(_mean_squares(r, uses, ratio, seed, m, _cell_draws(seeds)))
            runs[ratio].append(replace(m, updates={}))
    x = np.log(np.array(WIDTH_RATIOS, dtype=float))
    checks = {}
    for g in groups:
        outputs = _layer_outputs(graph, g)
        assert outputs, f"{g} writes no tensor: its first step goes unchecked"
        measured = {t: [[m.changes[g][t] for m in runs[ratio]] for ratio in WIDTH_RATIOS] for t in outputs}
        if past := _past_crossover(r.rules[g]):     # its step is executed there, not derived: every row undetermined
            for t, values in measured.items():
                kind = LAW if g in uses and t == uses[g].output.name else "delta"
                f = fit(x, values, 1, varying=False) if _undefined(values) is None else None
                checks["width", kind, f"{g} -> {t}"] = Check(
                    "delta", f"{g} -> {t}", math.nan, math.nan if f is None else f.slope,
                    math.nan if f is None else f.se, seeds, undetermined=f"past crossover: {'; '.join(past)}")
            continue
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
            actual, rotated = ([[a[g][4][k] for a in squares[ratio]] for ratio in WIDTH_RATIOS] for k in (0, 1))
            draws = np.array([[a[g][5] for a in squares[ratio]] for ratio in WIDTH_RATIOS])
            checks["width", LAW, f"{g} -> {t}"] = law_check(f"{g} -> {t}", x, measured.pop(t), law, off, shapes,
                                                            tokens=batch * seq, premise=premise_p(x, actual, rotated),
                                                            draws=draws)
        if not measured:
            continue
        slopes = {t: fit(x, values, 1, varying=False) for t, values in measured.items()}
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
            key = ("delta", t)
            check = compared(key, e.delta[t], f, seeds, "width", WIDTH_RATIOS,
                             violated=[v.issue for v in unsound.get(key, ())], crossings=crossed.get(key, []),
                             bound=one_sided.get(key), stated=e.stated)
            checks["width", "delta", f"{g} -> {t}"] = replace(check, name=f"{g} -> {t}")
    if only:        # a part's level is its caller's (`_missed`)
        return checks
    level = _level(checks)
    return {key: replace(c, null=_null(c, level)) if isinstance(c, LawCheck) and c.draws is not None else c
            for key, c in checks.items()}


def _design(c: LawCheck) -> np.ndarray:
    """``c``'s own cells and its design rotations (`_mean_squares`)."""
    return c.draws[:, :, :1 + (c.draws.shape[2] - 1) // 2]


def _held_out(c: LawCheck) -> np.ndarray:
    return c.draws[:, :, 1 + (c.draws.shape[2] - 1) // 2:]


def _null(c: LawCheck, level: float):
    """``c``'s null at ``level`` from its own cells and design rotations (`row_null`)."""
    return row_null(_x(), _design(c), level, LAW_POWER, CRITICAL_ALARMS)


def _x() -> np.ndarray:
    return np.log(np.array(WIDTH_RATIOS, dtype=float))


def _missed(checks: dict, level: float | None = None, premise: float | None = None) -> dict:
    """{key: (category, why)} of the checks undetermined (with why), undefined (a measured slope that is not finite:
    undetermined), "invalid" (a finite measured slope against a prediction that is not: no comparison), failing
    their allowance plus their margin ("miss") or not resolving their power target ("underpowered"), Bonferroni over
    all of them (`_level`) unless ``level`` is given. A LAW row is gated at its own null (`row_null`: the law is exact
    under its premise, so no allowance); it is underpowered where its null's resamples resolve LAW_POWER in less than
    POWERED of them or its own margin does not; unresolved where its premise reads p at most PREMISE_LEVEL over the
    model's LAW rows unless ``premise`` is given (`premise_p`: the null and the law rest on it, and no other gate covers
    the row); undetermined
    where the executed step's departure from sign adds OFF_SIGN_CAP or more. An exponent row's allowance and target
    are SMALL_SIZES; a deterministic `Finding` misses where it fails."""
    level = _level(checks) if level is None else level
    if premise is None:
        premise = PREMISE_LEVEL / max(1, sum(isinstance(c, LawCheck) and bool(c.premise) for c in checks.values()))
    out = {}
    for key, c in checks.items():
        if isinstance(c, Finding):
            if c.failed is not None:
                out[key] = "miss", str(c)
            continue
        law = isinstance(c, LawCheck)
        if c.undetermined is None and not math.isfinite(c.measured):
            c = replace(c, undetermined=f"undefined: measured slope {c.measured}")
        if c.undetermined is None and not (math.isfinite(c.engine) and math.isfinite(c.se)):
            out[key] = "invalid", f"{c}: a prediction that is not finite (se {c.se})"
            continue
        if law and c.undetermined is None and abs(c.correction) >= OFF_SIGN_CAP:
            c = replace(c, undetermined=f"off sign: the executed step's departure from sign adds {c.correction:+.4f} "
                                        "to its slope")
        if c.undetermined is not None:
            out[key] = f"undetermined ({c.undetermined.split(':')[0]})", str(c)
            continue
        if law and c.premise[1] <= premise:
            out[key] = "unresolved (premise refuted)", f"{c}: premise shift {c.premise[0]:+.4f}, p {c.premise[1]:.2g}"
            continue
        if law and (c.null is None or c.null.level != level):
            c = replace(c, null=_null(c, level))
        if (why := c.failure(0.0 if law else SMALL_SIZES, level)) is not None:
            out[key] = "miss", why
        elif law and c.null.power < POWERED:
            out[key] = "underpowered", f"{c}: its null resolves LAW_POWER in {c.null.power:.3f} of resamples"
        elif (n := c.seeds_needed(LAW_POWER if law else SMALL_SIZES, level)) is not None:
            out[key] = "underpowered", f"{c}: underpowered, needs ~{n} seeds"
    return out


def _level(checks: dict) -> float:
    """The gate's level: ERROR_RATE split over the checks (`n_tests`)."""
    return ERROR_RATE / n_tests(list(checks.values()))


def _ratchet(listed_misses, checks):
    """Every listed row is measured; every check passes, or misses and is listed (``listed_misses``: `listed`'s, key ->
    category) in its category; and no listed one passes. One failure names every stale row."""
    missed, known = _missed(checks), set(listed_misses)
    absent = sorted(known - set(checks))
    unlisted = {k: why for k, why in missed.items() if k not in known}
    moved = {k: why for k, why in missed.items() if k in known and why[0] != listed_misses[k]}
    closed = sorted(known - set(missed) - set(absent))
    found = [(absent, "listed rows not measured (a group or row vanished)"),
             (list(unlisted.items()), "unlisted: add them to tests/known_misses.py"),
             (list(moved.items()), "listed in another category: re-diagnose"),
             (closed, "closed: remove them from tests/known_misses.py")]
    stale = [line for rows, title in found if rows for line in (title, *map(repr, rows))]
    assert not stale, "\n".join(stale)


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
    with pytest.raises(AssertionError) as every:      # one failure names every stale row
        _ratchet({("width", "delta", "a"): "miss", ("width", "delta", "c"): "miss"}, checks)
    assert all(title in str(every.value) for title in ("unlisted", "closed", "not measured"))


def test_every_release_status_row_is_a_release_models_and_every_miss_has_an_owner():
    """The status rows (`release_status`) are the release models' checks' groups, and each "miss" names its owner."""
    assert names() == RELEASE_MODELS
    found = release_status.status()
    assert set(found) == {(m, g) for m in RELEASE_MODELS for g in release_status.GROUPS}
    misses = {(m, g, k) for (m, g), rows in found.items() for k, (state, _) in rows.items() if state == "miss"}
    assert misses == set(release_status.OWNERS)


def _miss_params() -> list:
    return [pytest.param(model, group, key, id=f"{model}-{group}-{key[-1]}", marks=pytest.mark.xfail(
                strict=True, reason=f"owner: {release_status.OWNERS.get((model, group, key))}"))
            for (model, group), rows in sorted(release_status.status(complete=False).items())
            for key, (state, _) in rows.items() if state == "miss"]


@pytest.mark.slow
@pytest.mark.parametrize("model, group, key", _miss_params())
def test_release_row_passes(model, group, key):
    """A release row the checks find missing: a strict xfail naming its owner, which fails once the row passes."""
    checks = (_conformance if group == "release conformance" else _first_steps)(model)
    assert key not in _missed(checks), _missed(checks)[key]


@pytest.mark.slow       # a release-size derivation: up to 2 minutes and 13 GiB (DeepSeek-V4.1)
@pytest.mark.parametrize("model", RELEASE_MODELS)
def test_the_checked_rules_are_the_traced_release_rules(model):
    """The CPU sizes' rules equal the release config's as traced here (`release_models`: V4.1 at V41_TRACE_SEQ, not its
    training sequence) but for their shape labels."""
    released = release(model).rules
    arms._cached_engine.cache_clear()        # a release-size trace holds gigabytes
    _same_rules(_release(model).rules, released)


def _same_rules(checked: dict, released: dict) -> None:
    assert checked.keys() == released.keys()
    assert {name: replace(rule, shape=released[name].shape) for name, rule in checked.items()} == released


V41_TRACE_BATCH = 4     # V4.1's traced sequences at V41_TRACE_SEQ the CPU sizes fit in 15 GB (8 peaks above 14 GB)


@pytest.mark.slow       # four CPU-size derivations of DeepSeek-V4.1, up to 12.4 GB (4 x 512 positions)
def test_the_v41_rules_do_not_depend_on_the_traced_batch_and_sequence():
    """At the CPU sizes, V4.1's rules traced at the checks' batch, at 1 x V41_TRACE_SEQ (the release-size trace's,
    `test_the_checked_rules_are_the_traced_release_rules`), at V41_TRACE_BATCH x V41_TRACE_SEQ and at 1 x the release
    arm's training sequence (`release_models.trained`) agree but for shape labels. Evidence for the release-size
    substitution, not a proof: the release width is traced at 1 x 512 only, and the arm's TRACE_BATCH x its training
    sequence exceeds the memory budget even at the CPU sizes, so batch (to V41_TRACE_BATCH of its TRACE_BATCH) and
    sequence move one at a time."""
    shipped, arm = trained(cpu=True), trained()
    rules = []
    for sequences, seq in ((None, CPU_ARCH["deepseek"]["seq"]), (1, V41_TRACE_SEQ),
                           (V41_TRACE_BATCH, V41_TRACE_SEQ), (1, arm.seq)):
        reference = {**shipped.reference, **({} if sequences is None else {"trace_seqs": sequences})}
        rules.append(arms.derived(replace(shipped, seq=seq, reference=reference))[2])
        arms._cached_engine.cache_clear()
    for other in rules[1:]:
        _same_rules(other, rules[0])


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
    _ratchet(release_status.rows(model, "release conformance"), _conformance(model))


@pytest.mark.slow
@pytest.mark.parametrize("model", RELEASE_MODELS)
def test_release_model_first_steps_move_their_layers_as_derived_or_are_listed(model):
    """Each head's own step is a LAW row (conformance's logits row is every group's joint step)."""
    checks = _first_steps(model)
    heads = [f"{t.producer.param.name} -> {t.name}" for t in _release(model).traced.graph.loss_inputs
             if t.producer is not None and t.producer.param is not None]
    assert heads and [h for h in heads if ("width", LAW, h) not in checks] == []
    _ratchet(release_status.rows(model, "release first step"), checks)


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


def test_the_pair_sums_series_is_the_direct_sum():
    """`sign_law._pair_sums`' series (wide fan: small s) equals the direct leave-two-out loop to roundoff."""
    gen = torch.Generator().manual_seed(0)
    X = torch.randn(64, 300, generator=gen, dtype=torch.float64)
    C = X.T @ X
    C.fill_diagonal_(0)
    A = torch.randn(5, 300, generator=gen, dtype=torch.float64)
    q, a2 = (A ** 2).sum(1), A ** 2
    rest = q[:, None, None] - a2[:, :, None] - a2[:, None, :]
    rest.diagonal(dim1=1, dim2=2).fill_(1)
    direct = (A[:, :, None] * A[:, None, :] * C / rest).sum((1, 2))
    assert torch.allclose(_pair_sums(A, C), direct, rtol=1e-11, atol=0)
    for top in (0.2, 0.3):      # rho 0.4 (some thirty terms) and 0.6, past SERIES_TERMS (the direct loop)
        a = torch.full((1, 300), 1.0, dtype=torch.float64)
        a[0, :2] = math.sqrt(top / (1 - 2 * top) * 298)
        q, a2 = (a ** 2).sum(1), a ** 2
        rest = q[:, None, None] - a2[:, :, None] - a2[:, None, :]
        rest.diagonal(dim1=1, dim2=2).fill_(1)
        direct = (a[:, :, None] * a[:, None, :] * C / rest).sum((1, 2))
        assert torch.allclose(_pair_sums(a, C), direct, rtol=1e-11, atol=0)


RANKS = 2000        # resamples a calibration rank is read among


@pytest.mark.slow       # about 6 minutes: 600 rows x 48 cells x 5 draws
def test_the_row_null_holds_its_level_on_fresh_draws_of_the_premise():
    """`row_null`'s randomization on rows drawn afresh from the law's premise (`_inputs`' Gaussian columns, independent
    Gaussian cotangents; fan 16, 32, 64 x 4 outputs over 32 rows, STEP_SEEDS seeds, MIN_CELL_DRAWS rotations per cell,
    the fewest the checks use): each row's statistic's rank among RANKS resamples of its pool (`sign_law.rank`) is
    uniform, every level at once (Kolmogorov-Smirnov at ERROR_RATE)."""
    gen, x, rows = torch.Generator().manual_seed(0), _x(), 600
    ones = torch.ones(4, dtype=torch.bool)
    ranks = []
    for row in range(rows):
        actual, draws = [], []
        for n in (16, 32, 64):
            cells = [(_inputs(32, n, gen), torch.randn(32, 4, generator=gen, dtype=torch.float64))
                     for _ in range(STEP_SEEDS)]
            actual.append([(move(X, D), mean_square(X, D, ones)) for X, D in cells])
            draws.append([null_draws(X, D, ones, gen, MIN_CELL_DRAWS) for X, D in cells])
        actual = np.array(actual)
        error, se = law_statistic(x, actual[..., 0], actual[..., 1])
        ranks.append(rank(x, np.concatenate([actual[:, :, None], np.array(draws)], 2), error / se, RANKS, row))
    assert stats.kstest(ranks, "uniform").pvalue > ERROR_RATE


@pytest.mark.slow
@pytest.mark.parametrize("model", RELEASE_MODELS)
def test_the_law_gate_is_calibrated_on_each_rows_held_out_rotations(model):
    """An implementation check of each gated LAW row's randomization on its real cells: each held-out rotation set
    (the j-th of every cell), its own values in the pool with the design rotations, is a pick per cell of that pool,
    so its rank among RANKS resamples (`sign_law.rank`) is uniform; Kolmogorov-Smirnov at ERROR_RATE over every row
    and set (a row's sets share its pool, so the band is approximate). Held-out and design rotations are Haar draws of
    the same inputs whatever the premise: the premise is `premise_p`'s, the level at the gate's own (about 1e-3)
    rests on the randomization's exactness. Rows read unresolved, undetermined or invalid are not gated."""
    checks = _first_steps(model)
    missed, x, ranks = _missed(checks), _x(), []
    for key, c in checks.items():
        if not isinstance(c, LawCheck) or missed.get(key, ("gated",))[0] not in ("gated", "miss", "underpowered"):
            continue
        rotations = _design(c)[:, :, 1:]
        for j in range(_held_out(c).shape[2]):
            own = _held_out(c)[:, :, j:j + 1]
            error, se = law_statistic(x, own[..., 0, 0], own[..., 0, 1])
            ranks.append(rank(x, np.concatenate([own, rotations], 2), error / se, RANKS, len(ranks)))
    print(f"{len(ranks)} pseudo-runs; KS p {stats.kstest(ranks, 'uniform').pvalue:.3g}")
    assert ranks and stats.kstest(ranks, "uniform").pvalue > ERROR_RATE


def _premise_rate(columns, trials: int, level: float, gen) -> float:
    """`premise_p`'s rejection rate at ``level`` over ``trials`` runs of STEP_SEEDS seeds x WIDTH_RATIOS sizes, inputs
    ``columns(n, gen)`` at fan-in 16 x ratio over 128 rows, Gaussian cotangents (8 outputs) independent of them."""
    x = np.log(np.array(WIDTH_RATIOS, dtype=float))
    rejected = 0
    for _ in range(trials):
        drawn = [[moves(columns(16 * r, gen), torch.randn(128, 8, generator=gen, dtype=torch.float64), gen)
                  for _ in range(STEP_SEEDS)] for r in WIDTH_RATIOS]
        actual, rotated = (np.array([[d[k] for d in row] for row in drawn]) for k in (0, 1))
        rejected += premise_p(x, actual, rotated)[1] <= level
    return rejected / trials


def test_the_premise_check_is_exact_under_the_premise_and_fires_on_copied_columns():
    """`premise_p` under the law's premise (Gaussian columns, the CPU vocab's collision covariance) rejects at most at
    its level (binomial upper bound at ERROR_RATE); on columns in blocks of 4 copies (mHC's streams at init) it rejects
    in nearly every run."""
    gen = torch.Generator().manual_seed(0)
    premise = lambda n, gen: _inputs(128, n, gen)     # noqa: E731
    copies = lambda n, gen: _inputs(128, n // 4, gen).repeat_interleave(4, 1)   # noqa: E731
    trials, level = 200, 0.05
    assert stats.binomtest(round(_premise_rate(premise, trials, level, gen) * trials), trials, level,
                           alternative="greater").pvalue > ERROR_RATE
    assert _premise_rate(copies, 20, level, gen) >= 0.9


def test_an_invalid_prediction_is_its_own_category_and_fails_a_listed_miss():
    """A prediction whose seeds' mean is not positive at a size (the leave-two-out estimate can be negative) reads
    "invalid", not "miss": a listed miss that turns invalid fails the ratchet."""
    x = np.log(np.array(WIDTH_RATIOS, dtype=float))
    law = np.ones((len(WIDTH_RATIOS), STEP_SEEDS))
    law[1] = -1.0
    key = ("width", LAW, "a")
    checks = {key: law_check("a", x, np.ones_like(law), law, 0.0)}
    assert _missed(checks)[key][0] == "invalid"
    with pytest.raises(AssertionError, match="another category"):
        _ratchet({key: "miss"}, checks)


def test_a_step_past_its_crossover_at_the_checked_widths_is_read_undetermined():
    """`_past_crossover` names a step coefficient's crossover inside WIDTH_RATIOS, not one beyond them or on init."""
    from types import SimpleNamespace
    from tensor_engine.parameterization import PastCrossover
    past = lambda fields, at: PastCrossover(fields, "norm", "width", "past", at, "eps-free",  # noqa: E731
                                            Fraction(-1, 2), (("width", Fraction(1)),))
    inside, beyond, init = past(("lr",), 2.0), past(("lr",), 32.0), past(("init_std",), 2.0)
    assert _past_crossover(SimpleNamespace(past_crossover=(inside, beyond, init))) == [str(inside)]
    assert _past_crossover(SimpleNamespace(past_crossover=(beyond, init))) == []


def test_the_off_sign_correction_is_signed_and_capped():
    """`law_check`'s correction on hand-made draws: a uniform 3% damping of every executed step (off = log 0.97 at
    every width and seed) adds no correction and leaves the error as without it; a damping that grows with width beyond
    OFF_SIGN_CAP reads the row undetermined (`_missed`)."""
    rng = np.random.default_rng(0)
    x = np.log(np.array(WIDTH_RATIOS, dtype=float))
    law = rng.uniform(1, 2, (len(WIDTH_RATIOS), STEP_SEEDS))
    measured = np.sqrt(law) * rng.normal(1, 0.01, law.shape)
    clean = law_check("a", x, measured, law, 0.0)
    damped = law_check("a", x, measured * 0.97, law, math.log(0.97))
    assert damped.correction == pytest.approx(0, abs=1e-12)
    assert damped.measured - damped.engine == pytest.approx(clean.measured - clean.engine, abs=1e-12)
    off = -1.5 * OFF_SIGN_CAP * x[:, None] * np.ones(STEP_SEEDS)
    growing = law_check("a", x, measured * np.exp(off), law, off)
    assert growing.correction == pytest.approx(-1.5 * OFF_SIGN_CAP)
    assert _missed({("width", LAW, "a"): growing})[("width", LAW, "a")][0] == "undetermined (off sign)"


def _disagreements(a: dict, b: dict) -> list[str]:
    """The checks whose two independent seed blocks' gated errors (slope less prediction: a LAW row's prediction is
    per seed, its se the paired one) differ beyond their two-sample t band (Welch), Bonferroni at ERROR_RATE over the
    checks: under the null (one process) the family rejects none at rate 1 - ERROR_RATE."""
    out = []
    for key, x in a.items():
        y = b[key]
        if isinstance(x, Finding):      # deterministic: the blocks agree on whether it fails
            out += [] if (x.failed is None) == (y.failed is None) else [f"{key}: {x} and {y}"]
            continue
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
    law reads fails its first-step LAW row at its own null (its joint conformance row sits below its exponent at these
    widths, so the shift only reaches SMALL_SIZES there); unlisted for each ratchet, and as release status rows they
    make the release tree refuse."""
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
        moved = [k for k in clean if not isinstance(clean[k], Finding)     # a finding predicts nothing
                 and not (math.isclose(clean[k].engine, faulty[k].engine, abs_tol=1e-9)
                          or math.isnan(clean[k].engine) and math.isnan(faulty[k].engine))]
        assert moved == [], f"the renderer fault moved these predictions: {moved}"
    fired = {group: _missed(checks(model, perturbed=targets)) for group, checks in groups.items()}
    for group, checks in groups.items():
        planted_keys = set()
        for target in {"release conformance": (exponent,), "release first step": (exponent, law)}[group]:
            mine = {k for k in own(fired[group], target)
                    if k[1] in ("delta", LAW) and fired[group][k][0] == "miss" and raised(checks, k)}
            assert mine, (target, fired[group])
            planted_keys |= mine
        with pytest.raises(AssertionError, match="unlisted") as rejected:
            _ratchet(release_status.rows(model, group), checks(model, perturbed=targets))
        assert all(repr(k) in str(rejected.value) for k in planted_keys)
    planted = {(model, group): rows for group, rows in fired.items()}
    others = tuple(m for m in known_misses.MISSES if not m.model)    # the gate is silent without release blockers
    monkeypatch.setattr(release_tree, "private", lambda: Rules)
    monkeypatch.setattr(release_tree, "head_files", lambda: {"README.md": (0o644, b"readme\n"),
                                                             ".gitignore": (0o644, b"build/")})
    monkeypatch.setattr(known_misses, "MISSES", others)
    monkeypatch.setattr(release_status, "status", dict)
    assert release_tree.main(tmp_path / "clean") == 0
    monkeypatch.setattr(release_status, "status", lambda: planted)
    assert release_tree.main(tmp_path / "planted") == 1 and not (tmp_path / "planted").exists()
