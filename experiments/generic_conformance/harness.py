"""One conformance run of a `ConformanceCase` at a stated design (ratios, seeds), through the shipped path
(`validate.measure`, `_checks`, `aligned_rows`, `expect`), timed by phase, with what a design chooser reads: each row's
verdict, its per-seed slope variance and its per-ratio log-variance."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from functools import cache

import numpy as np

from tensor_engine import validate
from tensor_engine.calculus import ADAM, MUON
from tensor_engine.primitives import conformance_cases
from tensor_engine.solve import derive_for
from tensor_engine.validate import DEFAULT_RATIOS, ERROR_RATE, SHIFT, Check, n_tests

OPTIMIZERS = {"adam": ADAM, "muon": MUON}


@dataclass(frozen=True)
class Design:
    ratios: tuple
    seeds: int
    counts: tuple = ()      # (("batch", B), ("seq", T)) in place of the case's


@dataclass(frozen=True)
class Row:
    quantity: str
    name: str
    status: str         # pass / fail / underpowered / undetermined / unmeasured
    engine: float
    measured: float
    se: float
    needed: int | None  # the power rule's seeds where underpowered
    plant: tuple        # per closed side (-SHIFT, +SHIFT): whether the gate fails the row tilted by it


@dataclass(frozen=True)
class Run:
    design: Design
    rows: tuple
    seconds: dict       # derive / measure / checks
    slope_var: dict     # (quantity, name) -> the per-seed slope variance
    log_var: dict       # (quantity, name) -> per ratio, the seeds' variance of log mean square
    level: float

    @property
    def total(self) -> float:
        return sum(self.seconds.values())


def case_design(case) -> Design:
    kwargs = dict(case.kwargs)
    return Design(tuple(kwargs.get("ratios", DEFAULT_RATIOS)), kwargs.get("seeds", 3))


def derive(kind: str, opt: str, counts: tuple = ()):
    """`derive_for` of ``kind``'s case graph at its measurement's counts (``counts``: batch and seq in place of the
    case's), as `validate.measure` derives it."""
    case = conformance_cases()[kind]
    kwargs = {**dict(case.kwargs), **dict(counts)}
    graph = validate.at_measurement(case.graph(), kwargs["base"], kwargs.get("base_depth") or {},
                                    batch=kwargs.get("batch", validate.BATCH), seq=kwargs.get("seq", validate.SEQ))
    return derive_for(graph, OPTIMIZERS[opt], init_independent_of=kwargs.get("init_independent_of", ("depth",)))


derivation = cache(derive)


def status(check, allowance: float, level: float) -> tuple[str, int | None]:
    failing, unresolved = validate.gate([check], allowance, level)
    if failing:
        return "fail", None
    if not unresolved:
        return "pass", None
    if getattr(check, "undetermined", None) is not None:
        return "undetermined", None
    if getattr(check, "unmeasured", None) is not None:
        return "unmeasured", None
    return "underpowered", check.seeds_needed(allowance, level)


def planted(check, allowance: float, level: float) -> tuple:
    """Whether the gate fails ``check`` with its slope tilted by -/+ SHIFT (a wrong executor, or a rule off by the
    smallest alternative): the tilt is one constant per seed, so the standard error is the measured one."""
    if not isinstance(check, Check) or check.undetermined is not None or check.uncalibrated is not None:
        return ()
    low, high = check.band(allowance)
    return tuple(replace(check, measured=check.measured + shift).failure(allowance, level) is not None
                 for shift, closed in ((-SHIFT, math.isfinite(low)), (SHIFT, math.isfinite(high))) if closed)


def spreads(data: dict, x, varying) -> tuple[dict, dict]:
    """Per scalar row: its per-seed slope variance (`validate.seed_slopes`) and, per ratio, its seeds' variance of the
    log mean square."""
    slope_var, log_var = {}, {}
    ratios = tuple(data)
    for key in data[ratios[0]]:
        seeds = [data[r][key] for r in ratios]
        if any(isinstance(v, tuple) for row in seeds for v in row) or len(seeds[0]) < 2:
            continue
        values = np.asarray(seeds, dtype=float)
        if not (values > 0).all():
            continue
        power = validate._POWER.get(key[0], 1)
        slope_var[key] = float(validate.seed_slopes(np.asarray(x), values, power, varying=key in varying).var(ddof=1))
        log_var[key] = tuple(np.log(validate._squares(values, power)).var(axis=1, ddof=1))
    return slope_var, log_var


def run(kind: str, axis: str, opt: str, design: Design, *, derive=derivation) -> Run:
    """``derive``: the uncached `derive` for a run under a mutated rule."""
    case = conformance_cases()[kind]
    kwargs = {**dict(case.kwargs), "ratios": design.ratios, "seeds": design.seeds, **dict(design.counts)}
    ratios, base, base_depth = kwargs.pop("ratios"), kwargs.pop("base"), kwargs.pop("base_depth", {})
    gradient_scale = kwargs.pop("gradient_scale", validate.GradientScale.TRAINING)
    optimizer = OPTIMIZERS[opt]
    start = time.perf_counter()
    d = derive(kind, opt, design.counts)
    derived = time.perf_counter()
    d, rules, data, executed = validate.measure(case.graph(), optimizer, axis, ratios, base, base_depth, derivation=d,
                                                gradient_scale=gradient_scale, **kwargs)
    measured = time.perf_counter()
    checks = validate._checks(d.graph, d, rules, axis, ratios, data, gradient_scale, executed, step=1)
    level = ERROR_RATE / max(n_tests(checks), 1)
    checks = validate.expect(validate.aligned_rows(checks, executed, level, case.allowance)[0], case.deviations(), axis)
    rows = []
    for c in checks:
        verdict, needed = status(c, case.allowance, level)
        rows.append(Row(c.quantity, c.name, verdict, getattr(c, "engine", math.nan), getattr(c, "measured", math.nan),
                        getattr(c, "se", math.nan), needed, planted(c, case.allowance, level)))
    done = time.perf_counter()
    slope_var, log_var = spreads(data, executed.x, executed.varying)
    return Run(design, tuple(rows), {"derive": derived - start, "measure": measured - derived,
                                     "checks": done - measured}, slope_var, log_var, level)
