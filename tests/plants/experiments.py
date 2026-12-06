"""Plants of the experiments' gates and verdicts: the fuzzer's gate, under-statement judge, mutants and controls, the
clocks' calibration gates and verdicts, the paired and drift verdicts, the power rules, release gate 1a.1 and the
collected gates."""
from __future__ import annotations

import atexit
import dataclasses
import hashlib
import json
import math
import random
import shutil
import tempfile
from fractions import Fraction
from functools import cache
from itertools import product
from pathlib import Path
from unittest import mock

import numpy as np
from scipy import stats

from experiments import lr_power, verdicts
from experiments.fuzz import clocks, controls, gate, mutants, run, understate
from experiments.fuzz.graphs import OPTIMIZERS, build, random_recipe
from experiments.fuzz.optimum import Slope
from experiments.fuzz.run import op_kinds
from experiments.release import analyze, collect, coord, gates, preprocess, sweep
from experiments.release.train import NO_EDITS, next_logged
from tensor_engine import primitives
from tensor_engine.bounds import LOWER, UPPER
from tensor_engine.coverage import Cell
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.validate import ERROR_RATE, Check, _decides
from tensor_engine.verification import Outcome
from tests.plants import Plant
from tests.release_coord import MIXES, NOISE, _coord_args, _fit_on, _gram_mix, _mix_reaches, _ratios
from tests.test_fuzz_clocks import _rate
from tests.test_fuzz_gate import slope, synthetic
from tests.test_fuzz_understate import entry_of, reproducer_of, verdict
from tests.release_fixtures import CURVATURE, planted_optimum
from tests.test_release_paired import (AXIS, ENDS, GRID, TAU, WIDTHS, X, drifting_seeds, landscape, read,
                                       regret_targets)
from tests.test_release_tools import _data_records, _environment_payload, _passing_parity, _synthetic_small_run

NOT_CHECKS = {
    "experiments.fuzz.mutants:_recover": "a pool worker's wrapper of `recover` (planted) on a task tuple",
    "experiments.fuzz.controls:grows": "whether a dim grows along some axis: a structural predicate of the patterns",
    "experiments.fuzz.controls:copies_read_alike.<locals>.alike":
        "a structural pattern predicate: where a control's bug can fire on a built graph",
    "experiments.fuzz.controls:repeated_dim_summed.<locals>.hit":
        "a structural pattern predicate: where a control's bug can fire on a built graph",
}

ADAM = OPTIMIZERS["adam"]
CONTROL = next(c for c in controls.CONTROLS if c.name == "first_matching_axis")   # a fast witness silent on master
OTHER = next(c for c in controls.CONTROLS if c.name == "copy_axis_clt")            # a recipe its plant leaves alone
LEVEL = gate._level(gate.ALPHA, 1, gate.LOOKS)     # one quantity's per-look level


# ----- the fuzzer's gate -----------------------------------------------------------------------------------------

def _stat(offset: float, sd: float, seed: int = 2, seeds: int = gate.LOOKS[-1]) -> gate.SlopeStat:
    """A width quantity whose engine exponent is 0 and whose executed slope is ``offset``."""
    return synthetic(np.random.default_rng(seed), slope(offset), sd, seeds)


def quantities(offset: float) -> list[gate.SlopeStat]:
    """An agreeing quantity and one whose executed slope is ``offset`` (sd 0.1)."""
    return [_stat(0.0, 0.1, 3), _stat(offset, 0.1)]


def _failed(failed: str | None) -> gate.SlopeStat:
    """A quantity without a slope: its measurement failed as ``failed`` (None: unobservable)."""
    return dataclasses.replace(_stat(0.0, 0.1), values=(), engine=None, reason="no slope", failed=failed)


def fires(found: list) -> bool:
    return any(v.verdict in gate.FIRES for v in found)


def _verdict_is(name: str):
    return lambda found: found.verdict == name


def _exact(value: float, quantity: str = "forward") -> dict:
    """A float64 re-measurement of `_stat(0.0, 0.1)` (values near 1) at ``value`` everywhere."""
    return {ratio: {(quantity, "x"): [value] * gate.ROUNDOFF_SEEDS} for ratio in _stat(0.0, 0.1).ratios}


def _floored(value: float, quantity: str = "forward") -> str | None:
    return gate.floored(dataclasses.replace(_stat(0.0, 0.1), quantity=quantity), _exact(value, quantity))


# ----- mutants and the under-statement judge -----------------------------------------------------------------------

def _recover(offset: Fraction) -> mutants.Recovery:
    return mutants.recover(mutants.Mutant("act", "forward", offset), mutants.config("mlp", "adam"), gate.CALIBRATED,
                           frozenset())


def _measurement_fails(*args, **kwargs):
    raise RuntimeError("CUDA out of memory")     # a measurement error, not the engine refusing a rule


def _recover_unmeasured() -> mutants.Recovery:
    """`recover` of an observable mutant whose measurement fails without the engine refusing anything."""
    with mock.patch.object(gate, "slopes", _measurement_fails):
        return _recover(mutants.HALF)


def _raised(raise_it) -> Exception:
    """The exception ``raise_it`` raises, with its traceback."""
    try:
        raise_it()
    except Exception as error:      # returned to the plant
        return error
    raise AssertionError("nothing raised")


def _stream_check(inputs, terms) -> None:
    """`primitives.check_forward_homogeneity` on a certified forward rule (a stream op's)."""
    op = next(op for op in deep_transformer().ops if op.kind == "stream")
    primitives.check_forward_homogeneity(op, inputs, terms)


def _refusal(raise_it) -> bool:
    return mutants._refusal(_raised(raise_it))


def _derivation_error():
    raise DerivationError("refused")


def _plain_error():
    raise RuntimeError("not the engine's")


def _flags(findings: list) -> bool:
    return any(f.verdict in understate.FLAGS for f in findings)


def _screened(plant: str | None) -> list:
    with understate.planted(plant):
        return understate.screen(CONTROL.witness, ADAM, CONTROL.axis)


@cache
def _shown() -> tuple:
    """(quantity, op kind, step) of the planted control's first candidate on its witness."""
    kinds = op_kinds(build(CONTROL.witness))
    found = next(f for f in _screened(CONTROL.name) if f.candidate)
    return found.quantity, kinds.get(found.name), found.step


def _still_under(plant: str | None, axis: str = "width") -> bool:
    with understate.planted(plant):
        return understate.still_under(*_shown(), "adam", axis)(CONTROL.witness)


def _entry(offset: float) -> dict:
    """A stored confirmation of a candidate screened ``under`` whose fresh seeds show ``offset``."""
    return entry_of(_stat(offset, 0.02), "under")


_UNDER, _AGREE, _DIVERGED = verdict(_stat(0.5, 0.02)), verdict(_stat(0.0, 0.02)), verdict(_failed("diverged"))


TOLERANCE = understate.CONFIRMATION.tolerance


def _finding(name: str = "agree", up: bool | None = None, deviation: float | None = None,
             half: float | None = None) -> understate.Finding:
    """A finding at the confirmation band whose under side is ``up`` at ``deviation`` +- ``half``."""
    return understate.Finding("forward", "x", 1, name, 0.0, 0.0, 0.0, 0.1, TOLERANCE, up=up,
                              up_deviation=deviation, up_half_width=half)


def _one_sided(stat: gate.SlopeStat) -> understate.Finding:
    return understate.CONFIRMATION._one(stat, LEVEL)


def _bounded(offset: float, side: str) -> gate.SlopeStat:
    return dataclasses.replace(_stat(offset, 0.1), side=side)


RECIPE = random_recipe(random.Random(13))
GROWN = next(d for d in RECIPE.dims if dict(d.axes).get("width"))
FIXED = next(d for d in RECIPE.dims if d.base is not None and not d.axes)


def _held(changed=None, fails: bool = True) -> bool:
    """`above_floor`'s restriction of a ``fails`` constant on `RECIPE`, at a candidate with ``changed`` dim's base 1."""
    dims = tuple(dataclasses.replace(d, base=1) if d is changed else d for d in RECIPE.dims)
    return understate.above_floor(lambda recipe: fails, RECIPE, "width")(dataclasses.replace(RECIPE, dims=dims))


def _detected(confirmed_unplanted: bool, screened_seed: int = 1) -> set:
    """`controls.detected` of a planted hunt confirming an under-statement on seed 1, against an unplanted hunt that
    screened ``screened_seed`` and confirmed it too or not."""
    records = [{"seed": 1, "runs": [{"findings": [dataclasses.asdict(_UNDER)]}]}]
    confirmations = [{"seed": 1, "optimizer": "adam", "axis": "width", "confirmations": [_entry(0.5)]}]
    unplanted = [{**records[0], "seed": screened_seed}]
    return controls.detected((records, confirmations), (unplanted, confirmations if confirmed_unplanted else []))


# ----- the clocks ------------------------------------------------------------------------------------------------

def _calibration(lion_ratio: float, gated: str | None = None, null_cases=("force/fixed_batch",)) -> dict:
    """A base whose null passed (else ``gated``) on ``null_cases``, Lion's spread ratio given."""
    spread = {f"{f}/{k}": {"ratio": lion_ratio} for f, k in clocks.distinct_cases()}
    entry = {"gate": gated, "null_cases": list(null_cases), "lion_spread": spread}
    return {"inflation": 1.55, "bases": {"B=1,K=1024": entry}}


def _row_gate(calibration: dict, lion: dict | None = None, kind: str = "fixed_batch") -> str | None:
    return clocks.row_gate(calibration, lion, "force", kind, "B=1,K=1024")


def _power(weak: bool) -> dict:
    """A base's power at every planted offset: 20 of 20 runs fired, the first offset's 10 of 20 if ``weak``."""
    return {"power": [{"offset": o, **_rate(10 if weak and i == 0 else 20, 20)} for i, o in enumerate(clocks.OFFSETS)]}


UNRUN = {"k": 0, "n": 0, "cp": None}    # `clocks._rate` of no runs


def _slope(residual: float, boundary: str | None = None, degenerate: float = 0.0) -> Slope:
    """A measured 1 - beta exponent ``residual`` off an engine exponent 0, its bootstrap sd 0.01."""
    return Slope(clocks.QUANTITY, "fixed_batch", 1024, Fraction(0), None, boundary, residual, 0.01, degenerate, ())


GATED = "not calibrated: null false positives"


def _clock(residual: float, exponent=Fraction(0), gated: str | None = None, weak: str | None = None,
           **found) -> dict:
    return clocks._verdict(_slope(residual, **found), exponent, "no rule", 0.05, gated, weak)


def _forms(exponents: dict, gated: str | None = None) -> dict:
    return clocks._forms_verdict(_slope(0.0), exponents, "constant-sensitive", 0.05, gated, None)


def _says(prefix: str):
    return lambda found: found["verdict"].startswith(prefix)


# ----- the paired and drift verdicts -------------------------------------------------------------------------------

def _paired(gaps: list[float]) -> tuple[dict, dict]:
    reference = {seed: 1.0 + 0.01 * seed for seed in range(len(gaps))}
    return {seed: loss + gap for (seed, loss), gap in zip(reference.items(), gaps)}, reference


ONE_PAIR = ({0: 1.0, 1: 1.0, 2: 1.0}, {0: 1.0, 1: float("inf"), 2: float("inf")})   # one pair where both ran


def _drift(rate: float) -> dict:
    """`verdicts.drift_tost` on 5 seeds of vertices drifting ``rate`` octaves per doubling (noise 0.01)."""
    rng = np.random.default_rng(4)
    vertices = rate * (np.asarray(AXIS) - 9.5) + 0.01 * rng.standard_normal((5, len(AXIS)))
    return verdicts.drift_tost(AXIS, vertices, ENDS, TAU)


def _optimum_drift(rate: float, **options) -> dict:
    """`verdicts.optimum_drift` on 6 seeds of curves whose optima drift ``rate`` per doubling (noise 0.01)."""
    return verdicts.optimum_drift(drifting_seeds(np.random.default_rng(5), rate, 6, 0.01), AXIS, TAU, **options)


def _drift_look(rate: float, seeds: int = verdicts.DRIFT_LOOKS[0]) -> dict:
    return verdicts.drift_look(drifting_seeds(np.random.default_rng(3), rate, seeds, 0.01), AXIS, TAU, 0)


def _unfixed(found: dict) -> bool:
    return not found["fixed"]


def _falls(found: dict) -> bool:
    return bool(found["falls"])


# ----- gate 1a.1 -------------------------------------------------------------------------------------------------

LLAMA = _ratios("llama")


def _power_law(shift: float, seed: int = 9) -> np.ndarray:
    """10 seeds of RMS ~ n^shift at Llama's widths (`NOISE`)."""
    return np.asarray(LLAMA) ** shift * (1 + NOISE * np.random.default_rng(seed).standard_normal((10, len(LLAMA))))


def _law_rms(holds: bool, a: float = 0.1) -> np.ndarray:
    """RMS² = a + 0.1/n (`tests/test_release_stage1_hotelling.py`), or RMS ~ n^-0.3."""
    noise = _power_law(0.0)
    return np.sqrt(a + 0.1 / np.asarray(LLAMA)) * noise if holds else np.asarray(LLAMA) ** -0.3 * noise


def _law_fit(holds: bool, lead=0.0, a: float = 0.1) -> dict:
    """The low-side fit of RMS² = a + b/n, its leading exponent ``lead``, on `_law_rms`."""
    return coord.low_side(lead, 2, [0.5], LLAMA, _law_rms(holds, a))


def _decaying(holds: bool, excluded: bool = True) -> dict:
    """`_law_fit` with its H_dec fit (`coord.law_fit`'s ``decayed``): the law shifted by -DECAY, or (``excluded``
    False) the unshifted law, which the data follow."""
    return {**_law_fit(holds), "decayed": _law_fit(holds, -coord.DECAY if excluded else 0.0)}


def _tie_fit(decay: float) -> dict:
    """A tie's mixed low-side fit (`tests/test_release_stage1_support.py`) on 10 seeds of its law times n^-decay."""
    ratios = np.asarray(LLAMA)
    law = np.array([_gram_mix(*MIXES["tie"])(r) ** 2 for r in ratios])
    noise = 1 + NOISE * np.random.default_rng(23).standard_normal((10, len(ratios)))
    return _fit_on("llama", np.sqrt(law * ratios ** (-2 * decay) * noise), _mix_reaches(2))


def _starved(fit: dict) -> dict:
    """`coord.lack_of_fit` with no support splits, the screen's outer wedge kept at the shipped budget: a certificate
    from the numerical direction runs out undecided (`tests/test_release_stage1_calibration.py`)."""
    shipped = coord.outer_section(fit)
    with mock.patch.object(coord, "outer_section", lambda found: shipped), \
            mock.patch.object(coord, "SUPPORT_SPLITS", 0):
        return coord.lack_of_fit(fit, 0.05)


SINGULAR = {"df": 4, "p": 1, "samples": [[1.0, 2.0, 4.0]] * 5, "exponents": ["1"], "ratios": [1, 2, 4]}


def _lack(found: dict) -> bool:
    return coord.lack_of_fit_fails(found)


def _decay_bound(shift: float, noise: bool = True) -> bool:
    """The open-side decay bound of a row no crossover reaches (e = 1/2) at the first look's pass level, its RMS moved
    by n^shift (``noise`` False: every seed alike); the registered decay is n^-DECAY."""
    rms = _power_law(0.5 + shift, seed=5)[:8] if noise else np.tile(np.asarray(LLAMA) ** (0.5 + shift), (8, 1))
    bound = coord.decay_contrast(None, None, Fraction(1, 2), LLAMA, rms, "open", None)
    return coord.decay_bound_rejects(bound, coord.pass_level(0))


def _opens_lowering(direction, power) -> bool:
    """Whether the open side's deviation lowers y = RMS^q's end ratio, by `decay_shift`'s definition: RMS times n^-DECAY
    where the crossovers lower the row, n^+DECAY where they raise it."""
    rms = 4.0 ** (-float(coord.DECAY) if direction == coord.crossover.LOWERS else float(coord.DECAY))
    return rms ** float(power) < 1


# (direction, power) rows whose closed decay bound must start from K's least end ratio, and from its greatest
STARTS = tuple(product((coord.crossover.LOWERS, coord.crossover.RAISES),
                       (Fraction(1, 2), Fraction(-1, 2), Fraction(2))))
LEAST = tuple(row for row in STARTS if _opens_lowering(*row))
GREATEST = tuple(row for row in STARTS if not _opens_lowering(*row))


def _row(measured: float = 0.5, se: float | None = 0.001, bounds: bool = True, shift: float = 0.0,
         fits=()) -> dict:
    """A gated row of derived exponent 1/2 no crossover reaches: its slope ``measured`` (``se`` None: none), its decay
    bounds on RMS ~ n^(1/2 + shift) (or none), its low-side ``fits``."""
    rms = _power_law(0.5 + shift, seed=5)[:8]
    return {"quantity": "forward", "tensor": "t", "predicted": 0.5, "measured": measured, "direction": None,
            "slope": None if se is None else {"se": se, "seeds": 8},
            "decay_bounds": {side: coord.decay_contrast(None, None, Fraction(1, 2), LLAMA, rms, side, None)
                             for side in coord.SIDES} if bounds else None,
            "low_side": list(fits)}


def _judged(**row) -> list[dict]:
    return coord.judge_at([_row(**row)], coord.test_level(1, 0), coord.pass_level(0))


def _unpassed(rows: list[dict]) -> bool:
    return not rows[0]["passed"]


def _decided(**row) -> dict:
    """A judged row of `coord.decide`, passing unless ``row`` says otherwise."""
    return {"arm": "engine", "design": coord.REGISTERED, "quantity": "forward", "tensor": "t", "reported": False,
            "undetermined": None, "seed_limited": False, "slope_failure": None, "low_side": [], "passed": True, **row}


def _decide(*rows: dict, gated=None, missing=(), conformance=([], []), last: bool = False) -> tuple:
    gated = gated or {"engine": [(coord.REGISTERED, "forward", "t")]}
    return coord.decide(list(rows) or [_decided()], gated, list(missing), conformance, last)


def _verdict_of(name: str):
    return lambda decision: decision[0] == name


def _slope_check(measured: float, direction=None):
    """The slope check of a row of derived exponent 0, its se 0.01 over 8 seeds."""
    return coord.slope_check({"quantity": "forward", "tensor": "t", "predicted": 0.0, "measured": measured,
                              "direction": direction, "slope": {"se": 0.01, "seeds": 8}})


def _check_fails(check) -> bool:
    return check.failure(coord.SLOPE_TOLERANCE, 0.01) is not None


def _coord_result(drop: bool = False, row: dict | None = None, **changes) -> dict:
    """A passing coord JSON (a model without probe designs): a passing row per arm and gated (design, quantity, tensor);
    ``drop``: its last row missing; ``row``: changes to its first (an `UNSOUND_REPORTED` arm's) row."""
    keys = [(coord.REGISTERED, q, "t") for q in coord.QUANTITIES]
    rows = [{"arm": arm, "design": d, "quantity": q, "tensor": t, "passed": True} for arm in coord.ARMS
            for d, q, t in keys]
    rows[0].update(row or {})
    return {"arch": "deepseek", "passed": True, "conformance_failures": [], "conformance_underpowered": [],
            "gated": {arm: keys for arm in coord.ARMS}, "criteria": rows[:-1] if drop else rows, **changes}


COORD_PASS_FAULTS = ({"drop": True}, {"passed": False}, {"conformance_failures": ["a check off"]},
                     {"conformance_underpowered": ["a check underpowered"]},
                     {"arch": "llama"},
                     {"gated": {arm: [] if arm == "engine" else [(coord.REGISTERED, q, "t") for q in coord.QUANTITIES]
                                for arm in coord.ARMS}},
                     {"row": {"passed": False}},
                     {"row": {"passed": False, "reported": True, "arm": "engine"}})


# ----- the collected gates ---------------------------------------------------------------------------------------

@cache
def _scratch_root() -> Path:
    root = Path(tempfile.mkdtemp(prefix="plants-"))
    atexit.register(shutil.rmtree, root, True)
    return root


def _scratch() -> Path:
    """A fresh empty directory, removed at exit."""
    return Path(tempfile.mkdtemp(dir=_scratch_root()))


@cache
def _release() -> Path:
    """A release root (no data): its registered diagnostic runs' content names are what `collect` reads."""
    return _scratch()


def _diagnostic(phase: str) -> list[dict]:
    return sweep.diagnostic_phase(_release(), phase)


def _run(name: str, events=(), **row) -> dict:
    """A run row named ``name`` whose log holds ``events``."""
    path = _scratch()
    (path / "log.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    return {"name": name, "path": path, **row}


def _status(found) -> str:
    """A gate's status: a status itself or the first of (status, ...)."""
    return found if isinstance(found, str) else found[0]


def _gate_is(status: str):
    return lambda found: _status(found) == status


def _passes(found) -> bool:
    return _status(found) == "PASS"


def _environment(**changes) -> str:
    payload = _environment_payload()
    for key, value in changes.items():
        if value is None:
            del payload[key]
        else:
            payload[key] = value
    path = _scratch() / "check_env.json"
    path.write_text(json.dumps(payload))
    return collect._environment(path)


ENVIRONMENT_FAULTS = {
    "not passed": {"passed": False}, "world below 8": {"world": 4}, "one node": {"nodes": 1},
    "no per-node count": {"gpus_per_node": 8}, "a node uncounted": {"gpus_per_node": [4]},
    "a node short": {"gpus_per_node": [4, 3]}, "no NCCL probe": {"nccl": None},
    "deepseek not compiled": {"compile": {"llama": True}},
    "a trace issue": {"trace": {"llama": {"issues": []}, "deepseek": {"issues": ["unsupported op"]}}},
}


def _resume_pairs(change: str | None = None) -> list[dict]:
    """The gpuresume pairs, each stopped run's records equal to its full run's, but for ``change``."""
    def records(mode: str, stopped: bool) -> list[dict]:
        found = [{"kind": "train", "step": 1, "loss": 2.0, "seconds": 3.0 if stopped else 2.0},
                 {"kind": "eval", "step": 10, "split": "val", "loss": 1.5}]
        if stopped and mode == "bf16" and change in ("bf16 near", "bf16 off"):
            found[0]["loss"] *= 1 + (0.9e-3 if change == "bf16 near" else 1.1e-3)
        if stopped and mode == "det" and change == "det off":
            found[0]["loss"] *= 1 + 1e-12
        if stopped and mode == "det" and change == "a record more":
            found.append({"kind": "train", "step": 11, "loss": 1.0})
        return found
    rows = []
    for config in _diagnostic("gpuresume"):
        mode, stopped = "det" if config["deterministic"] else "bf16", bool(config["stop_at_step"])
        if not (change == "missing" and (config["arch"], mode, stopped) == ("deepseek", "bf16", True)):
            rows.append(_run(config["name"], records(mode, stopped)))
    return rows


def _resume(change: str | None = None) -> str:
    return collect._resume_status(_resume_pairs(change), _release())


REQUEUE = {"finished": True, "batch_seqs": 8, "seq": 128, "steps": 40}
JOB = {"slurm_job_id": "77", "slurm_array_job_id": "70", "slurm_array_task_id": "2"}


def _requeue_events(stop: int = 15) -> list[dict]:
    """The trainer's requeue log: stopped at ``stop`` (restart 0), resumed by the same job (restart 1)."""
    def train(step: int) -> dict:
        return {"kind": "train", "step": step, "tokens": step * REQUEUE["batch_seqs"] * REQUEUE["seq"]}
    resumed = next_logged(stop, REQUEUE["steps"])
    return [{"kind": "start", **JOB, "slurm_restart_count": 0}, train(1), train(11),
            {"kind": "ckpt", "step": stop, "reason": "stop"},
            {"kind": "start", **JOB, "slurm_restart_count": 1, "resumed_from": stop},
            *(train(step) for step in range(resumed, REQUEUE["steps"] + 1, 10)), train(REQUEUE["steps"])]


def _last(events: list[dict], kind: str, **fields) -> list[dict]:
    """``events`` with ``fields`` set on its last ``kind`` event."""
    index = max(i for i, event in enumerate(events) if event["kind"] == kind)
    return [{**event, **fields} if i == index else event for i, event in enumerate(events)]


REQUEUE_FAULTS = {
    "another job": lambda events: _last(events, "start", slurm_job_id="78"),
    "restart not counted": lambda events: _last(events, "start", slurm_restart_count=0),
    "resumed elsewhere": lambda events: _last(events, "start", resumed_from=14),
    "first step after the resume skipped": lambda events: [e for e in events if e.get("step") != 21],
    "no restart": lambda events: events[:4],
}


def _resumed(edit=lambda events: events) -> bool:
    events = edit(_requeue_events())
    stop = next(i for i, event in enumerate(events) if event.get("reason") == "stop")
    return collect._resumed_exactly(events, stop, REQUEUE["steps"])


def _requeue(edit=lambda events: events, rows: int = 1, **row) -> str:
    (config,) = _diagnostic("requeue")
    return collect._requeue([_run(config["name"], edit(_requeue_events()), **{**REQUEUE, **row})
                             for _ in range(rows)], _release())


def _data_order(edit=lambda events: events, probes: int = 1) -> str:
    start = {"kind": "start", "world": 8, "hosts": ["node-a", "node-b"], "order_windows": 500}
    events = edit([start, *_data_records(5, 500, 16)])
    (config,) = _diagnostic("requeue")
    return collect._data_order([_run(config["name"], events, seed=5, batch_seqs=16) for _ in range(probes)],
                               _release())


DATA_FAULTS = {
    "no start": lambda events: events[1:],
    "a step unrecorded": lambda events: events[:-1],
    "world below 8": lambda events: [{**events[0], "world": 4}, *events[1:]],
    "one host": lambda events: [{**events[0], "hosts": ["node-a"]}, *events[1:]],
    "another batch": lambda events: [*events[:2], {**events[2], "indices": events[2]["indices"][::-1]}, *events[3:]],
    "ranks swapped": lambda events: [*events[:2], {**events[2], "ranks": events[2]["ranks"][::-1]}, *events[3:]],
}

@cache
def _bench_rows(small_only: bool = False) -> tuple[dict, ...]:
    """Every registered bench run (``small_only``: the pilot's shapes alone), finished at 60 steps with throughput,
    within memory."""
    small = {sweep.stamped(c, _release())["name"] for c in sweep.phase_configs("small", "1b", "bench", [])}
    return tuple({**config, "finished": True, "steps": 60, "tokens_per_s": 10.0, "mfu": 0.2, "max_mem_gb": 80.0}
                 for config in sweep.bench_configs(_release()) if not small_only or config["name"] in small)


def _bench(select=lambda row: False, drop: bool = False, **fields) -> tuple:
    """`collect._bench_calibration` with the rows ``select`` picks dropped or changed by ``fields``."""
    rows = [dict(row) for row in _bench_rows() if not (drop and select(row))]
    return collect._bench_calibration([{**row, **fields} if select(row) else row for row in rows], _release())


def _shape_of(arch: str):
    shape = sweep.shape_key(next(row for row in _bench_rows() if row["arch"] == arch))
    return lambda row: sweep.shape_key(row) == shape


def _largest_micro(row: dict) -> bool:
    return _shape_of("llama")(row) and row["micro_seqs"] == max(r["micro_seqs"] for r in _bench_rows()
                                                                 if _shape_of("llama")(r))


def _coord_json(arch: str, **changes) -> dict:
    """A coord JSON of ``arch``'s registered gate on a GPU from a committed checkout, passing."""
    return {**_coord_result(drop=False), "commit": "abc", "edits": NO_EDITS, "kind": "gate", "device": "cuda",
            "schedule": coord.look_schedule(*coord.LOOKS[arch]), "widths": list(coord.WIDTHS[arch]), **changes}


def _coord_dir(missing: bool = False, **changes) -> Path:
    """A results root whose coord directory holds both models' `_coord_json` (deepseek's changed, or ``missing``)."""
    root = _scratch()
    (root / "coord").mkdir()
    (root / "coord" / "llama.json").write_text(json.dumps(_coord_json("llama")))
    if not missing:
        (root / "coord" / "deepseek.json").write_text(json.dumps(_coord_json("deepseek", **changes)))
    return root


def _coord_read(missing: bool = False, **changes):
    return collect._coord_result(_coord_dir(missing, **changes) / "coord", "deepseek")


def _refused(found) -> bool:
    return found is not None and found["passed"] is False


COORD_FAULTS = {"uncommitted": {"commit": None}, "edited": {"edits": "a diff"}, "another schedule": {"schedule": [8]},
                "other widths": {"widths": [128, 256]}, "a check": {"kind": "check"}, "no device": {"device": None},
                "a CPU": {"device": "cpu"}}


def _tiny(drop: bool = False, duplicate: bool = False) -> tuple[list[dict], list[dict]]:
    """The planned tiny-landscape runs, finished (one dropped, or one twice)."""
    planned = [{**row, "finished": True, "val_loss": 1.0}
               for row in sweep.generate("small", "smoke", "tiny", Path("/nonexistent"))]
    return planned[1:] if drop else planned + planned[:1] if duplicate else planned


def _stage1a(plots: bool = True, coords: Path | None = None, **tiny) -> tuple:
    """`collect.gate_rows` of stage 1a: both coord results passing (else ``coords``), the tiny landscape run."""
    root, output = coords or _coord_dir(), _scratch()
    for arch in ("llama", "deepseek") if plots else ():
        (output / f"landscape-smoke-{arch}-lr.png").write_bytes(b"png")
    return collect.gate_rows("1a", root, _tiny(**tiny), output)


def _gate_row(name: str, status: str):
    """Reads a gate table's (or `collect.gate_rows`' (table, failed)) row ``name`` as ``status``."""
    def reads(found) -> bool:
        table = found[0] if isinstance(found, tuple) else found
        return next(row[2] for row in table if row[0].startswith(name)) == status
    return reads


@cache
def _ladder() -> tuple[Path, tuple[dict, ...]]:
    """A synthetic small release run through every stage-2 phase, passing every gate (`tests/test_release_tools.py`)."""
    root = _scratch()
    _synthetic_small_run(root)
    _passing_parity(root)
    return root, tuple(analyze.load_runs(root))


def _runs(select=lambda row: False, change=None, extra=()) -> list[dict]:
    """The ladder's runs, those ``select`` picks dropped (``change`` None) or changed by ``change(row)``."""
    rows = [dict(row) for row in _ladder()[1]]
    return [{**row, **change(row)} if change and select(row) else row for row in rows
            if change or not select(row)] + list(extra)


def _picks(**fields):
    return lambda row: all(row.get(key) == value for key, value in fields.items())


def _target(label: str, arch: str = "llama"):
    return lambda row: row["stage"] == "T" and row["arch"] == arch and analyze.target_arm(row) == label


def _last_engine_seed(row: dict) -> bool:
    """The Engine's T run at its last compared seed (Llama)."""
    return _target("engine")(row) and row["seed"] == max(r["seed"] for r in _ladder()[1] if _target("engine")(r))


DIVERGED = {"test_loss": None, "val_loss": None, "diverged": 40, "finished": False}


def _seed_drift(drift: float):
    """The Engine's W seeds 2.. on exact parabolas whose optimum drifts ``drift`` per doubling from -8."""
    def loss(row: dict) -> dict:
        return {"val_loss": 1 + CURVATURE / 2 * (row["log2_lr"] + 8 - drift * math.log2(row["width"] / 256)) ** 2}
    return loss


def _engine_w(row: dict) -> bool:
    return row["stage"] == "W" and row["arch"] == "llama" and row["arm"] == "engine"


def _drifting(row: dict) -> bool:
    return row["stage"] == "W" and row["arm"] == "engine" and row["seed"] > 1


def _flat_512(row: dict) -> bool:
    return _engine_w(row) and row["width"] == 512 and row["seed"] > 1


MISSING_W = _picks(stage="W", arch="llama", arm="engine", width=256, seed=3, log2_lr=-8.0)


def _regret_look(late: float = 0.0, look: int = 0) -> dict:
    """`verdicts.regret_look` on look 0's seeds (κ 1, Δ its tolerance), the widest optimum ``late`` from carried 0."""
    seeds = verdicts.drift_seeds(0)
    losses = landscape(np.random.default_rng(0), (0.0, 0.0, 0.0, late), seeds)
    return verdicts.regret_look(regret_targets(losses, 0.0), verdicts.tolerance(1.0), look)


def _difference(slope: float, look: int = 0) -> dict:
    """`verdicts.drift_difference` of an arm whose optima move ``slope`` per doubling against an Engine's −0.3."""
    rng, seeds = np.random.default_rng(5), verdicts.drift_seeds(0)

    def curves(rate: float) -> list:
        losses = landscape(rng, [rate * (x - np.mean(AXIS)) for x in AXIS], seeds, noise=1e-3)
        return [(X, [[losses[width][x][seed] for x in X] for seed in seeds]) for width in WIDTHS]
    return verdicts.drift_difference(curves(slope), curves(-0.3), AXIS, look)


def _authorized(**edit) -> str | None:
    """`gates.authorizer`'s check of a registered tiny-landscape config, edited in place by ``edit``."""
    config = _diagnostic("tiny")[0]
    return gates.authorizer(_release())({**config, **edit})


def _stage2(**edit) -> list:
    return collect._stage2(_runs(**edit), _ladder()[0], "small")


def _scan(row: dict) -> bool:
    return row["stage"] == "X" and row["arch"] == "llama" and row.get("scan_role") == "hidden"


def _edge_average(row: dict) -> dict:
    """Seed 1 best at -8 (interior), a near-best edge at -9.5; seeds 2 and 3 good only at that edge."""
    if row["seed"] > 1:
        return {"val_loss": 1.0 if row["log2_lr"] == -9.5 else 10.0}
    return {"val_loss": {-8.0: 1.0, -9.5: 1.1}.get(row["log2_lr"], 5.0)}


def _own(row: dict) -> bool:
    return row["stage"] == "X" and row.get("transfer_source") in ("own", "llama-zero") and row["seed"] == 2


def _w_256(row: dict) -> bool:
    return _engine_w(row) and row["width"] == 256


def _beside_best(row: dict) -> bool:
    """W d256 Engine's seed 2 at seed 1's best's neighbour -7.5: diverged, no later seed averages it back."""
    return _w_256(row) and row["seed"] == 2 and row["log2_lr"] == -7.5


def _x_waiting(**edit) -> list:
    """`_stage2` with the exploratory arm's seed 2 missing (gate 2.5's input incomplete)."""
    return collect._stage2([r for r in _runs(**edit) if not _own(r)], _ladder()[0], "small")


def _gates(status: str, *numbers: str):
    return lambda found: all(_gate_row(number, status)(found) for number in numbers)


def _parity_log(**event) -> dict:
    """A parity run's log: its test eval as `_passing_parity` writes it, changed by ``event``."""
    path = _scratch()
    record = {"kind": "eval", "step": 100, "split": "test", "loss": 1.5, "tokens": 4096, "data": "test split", **event}
    (path / "log.jsonl").write_text(json.dumps(record) + "\n")
    return {"path": path}


def _p_spread(row: dict) -> bool:
    return row["stage"] == "P" and row["arch"] == "llama"


def _p_seed_3(row: dict) -> bool:
    anchor = analyze.best_lr([r for r in _ladder()[1] if _picks(stage="P", arch="llama", arm="sp")(r)])
    return _picks(stage="P", arch="llama", arm="sp", seed=3)(row) and row["log2_lr"] == anchor + 0.5


def _carried(seed: int):
    """Llama's Engine W run at the carried lr, its widest target width, ``seed``."""
    rows = _ladder()[1]
    return _picks(stage="W", arch="llama", arm="engine", width=analyze.target_widths("llama")[-1], seed=seed,
                  log2_lr=analyze.carried_lr(rows, "llama"))


def _reads(status: str):
    """Reads a `RegretWalk`'s or `gates.Verdict`'s status as ``status``."""
    return lambda found: found.status == status


def _settled(*statuses: str, waiting: tuple = ()) -> gates.Verdict:
    return gates._settle("2.5", [gates.Component(status, status, "") for status in statuses], waiting)


STABILITY = "2.5"


def _key(stage: str = "W", arch: str = "llama", arm: str | None = "sp", width: int = 256, depth: int = 8,
         role: str = "", source: str = "", duration: float = 1.0) -> tuple:
    """A stage-2 curve key (`collect._stage2`'s)."""
    return stage, arch, arm, width, depth, 1000, 8, role, (), source, duration


PRESENT = (    # (required item, its curve's key, a key it is not)
    (("W", "llama", "sp", 256), _key(), _key(width=512)),
    (("L", "llama", "sp", 4), _key("L", depth=4), _key("L", width=4, depth=8)),
    (("P", "llama", "sp", None), _key("P"), _key("P", arm="mup")),
    (("D", "llama", "sp", 0.25), _key("D", duration=0.25), _key("D")),
    (("X-role", "llama", None, "hidden"), _key("X", role="hidden"), _key("X", role="embed")),
    (("X-retuned", "deepseek", None, None), _key("X", "deepseek", source="llama-retuned"),
     _key("X", "deepseek", source="own")),
)


# ----- the power rules: how many seeds are powered evidence --------------------------------------------------------

def _power_bounds(delta: float, spread: float, seeds: int) -> tuple[float, float]:
    """Bounds on TOST's power at a true difference 0 from the sample sd's χ² law, apart from `equivalence_power`'s
    integral: the pass chance g(S) falls in S, so F(s) + (1 − F(s)) g(s) ≥ power ≥ F(s) g(s) at every quantile s."""
    df = seeds - 1
    u = np.linspace(1e-6, 1 - 1e-6, 2001)
    sd = spread * np.sqrt(stats.chi2.ppf(u, df) / df)
    passing = np.clip(2 * stats.norm.cdf(math.sqrt(seeds) * delta / spread
                                         - stats.t.isf(verdicts.LEVEL, df) * sd / spread) - 1, 0, None)
    return float(np.min(u + (1 - u) * passing)), float(np.max(u * passing))


@cache
def _bracket() -> tuple[int, int]:
    """At Δ = spread: the most seeds `_power_bounds` puts below POWER, and the fewest it puts at or above it."""
    bounds = {seeds: _power_bounds(1.0, 1.0, seeds) for seeds in range(2, 40)}
    return (max(n for n, (high, _) in bounds.items() if high < verdicts.POWER),
            min(n for n, (_, low) in bounds.items() if low >= verdicts.POWER))


def _fewest_deciding(required: int, missing: int, rate: float) -> int:
    """The fewest seeds at which as many as ``missing`` of ``required`` coordinates zero at every seed by chance at
    ``rate`` is below ERROR_RATE: the binomial tail in closed form."""
    def tail(seeds):
        p = rate ** seeds
        return 1 - sum(math.comb(required, k) * p ** k * (1 - p) ** (required - k) for k in range(missing))
    return next(seeds for seeds in range(1, 100) if tail(seeds) < ERROR_RATE)


def _conformance(measure) -> tuple[list, str | None]:
    """`coord.conformance_checks` of llama's engine arm, measured by ``measure``."""
    with mock.patch.object(coord, "engine_conformance", measure):
        return coord.conformance_checks(_coord_args(), [128, 256, 512], range(5, 8))


def _measured(cfg, **options) -> dict:
    return {"width": [Check("forward", "ok", 0.0, 0.1, 0.05, 2)]}


def _verified(change: str | None = None):
    """`preprocess.verify` of one 4-token shard its manifest entry matches, or (``change``) whose file is missing,
    whose entry lists a token more, or whose last byte is flipped."""
    data, content = _scratch(), bytes(range(8))
    entry = {"file": "train_0.bin", "tokens": 4 + (change == "size"), "sha256": hashlib.sha256(content).hexdigest()}
    if change != "missing":
        (data / entry["file"]).write_bytes(content[:-1] + bytes([content[-1] ^ 0x80]) if change == "flip" else content)
    (data / "manifest.json").write_text(json.dumps({"splits": {"train": [entry]}}))
    return preprocess.verify(data)



def _paired_within():
    """Paired losses within ±0.01 of the reference at every seed: non-inferior and equivalent at Δ = 0.01."""
    return verdicts.paired(*_paired([0.001, -0.001, 0.0005, -0.0005]), 0.01)


def _both_passed(record) -> bool:
    return record["non_inferior"] is True and record["equivalent"] is True

def _probe_model(tied: bool = False, varying: bool = False):
    """A module with two matrices (one parameter under two names where ``tied``) and a gain vector (not constant
    where ``varying``): `coord.probe_refusal`'s premises."""
    import torch
    model = torch.nn.Module()
    model.a = torch.nn.Linear(2, 2, bias=False)
    model.b = model.a if tied else torch.nn.Linear(2, 2, bias=False)
    model.gain = torch.nn.Parameter(torch.tensor([1.0, 2.0]) if varying else torch.ones(2))
    return model


def _probe_rules(differ: str | None = None) -> str | None:
    """`coord.probe_rules_refusal` with the engine's rules faked: at a probe's layout, its lr differs (``differ``
    "lr") or it derives one more parameter ("param"); at a probe's steps, its lr differs ("steps")."""
    from types import SimpleNamespace
    registered = coord.design.DESIGN["llama"].positions

    def rules(cfg):
        probe = cfg.seq != registered
        other_steps = cfg.tokens != cfg.seq * cfg.batch_seqs * coord.STEPS
        lr = Mono.of(width=-2 if differ == "lr" and probe or differ == "steps" and other_steps else -1)
        rule = SimpleNamespace(**{**dict.fromkeys(coord.EXECUTED_COEFFICIENTS), "lr": lr})
        return None, None, {"w": rule, **({"extra": rule} if differ == "param" and probe else {})}
    args = SimpleNamespace(arch="llama", log2_lr=-8, steps=coord.STEPS)
    with mock.patch.object(coord, "engine", rules):
        return coord.probe_rules_refusal(args, list(coord.WIDTHS["llama"]))


PLANTS = {
    "experiments.fuzz.gate:Gate.judge": Plant(lambda: gate.CALIBRATED.judge(quantities(0.5)),
                                              lambda: gate.CALIBRATED.judge(quantities(0.0)), fired=fires),
    "experiments.fuzz.gate:Gate._one": (
        Plant(lambda: gate.CALIBRATED._one(_stat(0.5, 0.1), LEVEL),
              lambda: gate.CALIBRATED._one(_stat(0.0, 0.1), LEVEL),
              fired=_verdict_is("mismatch"), silent=_verdict_is("agree")),
        Plant(lambda: gate.CALIBRATED._one(_failed("diverged"), LEVEL),
              lambda: gate.CALIBRATED._one(_failed(None), LEVEL), fired=_verdict_is("diverged"),
              silent=_verdict_is("unobservable"))),
    "experiments.fuzz.gate:Gate.calibrated": (
        Plant(lambda: gate.CALIBRATED.calibrated(dataclasses.replace(_stat(0.0, 0.1), axis="batch")),
              lambda: gate.CALIBRATED.calibrated(_stat(0.0, 0.1))),
        Plant(lambda: gate.CALIBRATED.calibrated(dataclasses.replace(_stat(0.0, 0.1), optimizer="sgd")),
              lambda: gate.CALIBRATED.calibrated(_stat(0.0, 0.1)))),
    "experiments.fuzz.gate:Gate.pending": (
        Plant(lambda: gate.CALIBRATED.pending([_stat(0.16, 0.3, seeds=gate.LOOKS[0])]),
              lambda: gate.CALIBRATED.pending([_stat(0.0, 0.01, seeds=gate.LOOKS[0])])),
        Plant(lambda: gate.CALIBRATED.pending([_stat(0.16, 0.3, seeds=gate.LOOKS[0])]),
              lambda: gate.CALIBRATED.pending([_stat(0.16, 1.0)]))),
    "experiments.fuzz.gate:floored": (
        Plant(lambda: _floored(1e-9), lambda: _floored(1.0)),
        Plant(lambda: _floored(1e-6), lambda: _floored(1e-6, "param"))),
    "experiments.fuzz.gate:fires": Plant(lambda: gate.fires(gate.CALIBRATED, quantities(0.5)),
                                         lambda: gate.fires(gate.CALIBRATED, quantities(0.0))),
    "experiments.lr_power:excluded_reason": Plant(
        lambda: lr_power.excluded_reason(Cell(Outcome.UNDERPOWERED, "W: too noisy"), "W"),
        lambda: lr_power.excluded_reason(Cell(Outcome.FAILED, "W: off by width^1/2"), "W")),
    "experiments.fuzz.mutants:recover": (
        Plant(lambda: _recover(mutants.HALF), lambda: _recover(Fraction(0)), slow=True),
        Plant(_recover_unmeasured, lambda: _recover(Fraction(0)), raises=RuntimeError)),
    "experiments.fuzz.mutants:_refusal": (
        Plant(lambda: _refusal(_derivation_error), lambda: _refusal(_plain_error)),
        Plant(lambda: _refusal(lambda: _stream_check([Mono.of()], [Mono.of(width=1)])),
              lambda: _refusal(lambda: _stream_check(1, []))),
    ),
    "experiments.fuzz.controls:changed": Plant(
        lambda: controls.changed(CONTROL.name, CONTROL.witness, ADAM),
        lambda: controls.changed(CONTROL.name, OTHER.witness, ADAM)),
    "experiments.fuzz.controls:detected": (
        Plant(lambda: _detected(False), lambda: _detected(True), fired=bool),
        Plant(lambda: _detected(False), lambda: _detected(False, screened_seed=2), fired=bool)),
    "experiments.fuzz.understate:screen": Plant(lambda: _screened(CONTROL.name), lambda: _screened(None),
                                                fired=_flags, slow=True),
    "experiments.fuzz.understate:still_under.<locals>.fails": (
        Plant(lambda: _still_under(CONTROL.name), lambda: _still_under(None), slow=True),
        Plant(lambda: _still_under(CONTROL.name), lambda: _still_under(CONTROL.name, "depth"), slow=True)),
    "experiments.fuzz.understate:above_floor.<locals>.held": (
        Plant(lambda: _held(), lambda: _held(GROWN)),
        Plant(lambda: _held(FIXED), lambda: _held(fails=False))),
    "experiments.fuzz.understate:Finding.candidate": (
        Plant(lambda: _finding("diverged").candidate, lambda: _finding("unobservable").candidate),
        Plant(lambda: _finding("under", True, 0.5, 0.1).candidate,
              lambda: _finding("agree", False, 0.5, 0.1).candidate),
        Plant(lambda: _finding("unresolved", None, TOLERANCE, 0.1).candidate,    # growth + h above / below tolerance
              lambda: _finding("unresolved", None, TOLERANCE - 2 * 0.1, 0.1).candidate)),
    "experiments.fuzz.understate:OneSided._one": (
        Plant(lambda: _one_sided(_stat(0.5, 0.1)), lambda: _one_sided(_stat(0.0, 0.1)), fired=_verdict_is("under"),
              silent=_verdict_is("agree")),
        Plant(lambda: _one_sided(_failed("diverged")), lambda: _one_sided(_failed("mismatch")),
              fired=_verdict_is("diverged"), silent=_verdict_is("over")),
        Plant(lambda: _one_sided(_stat(-0.5, 0.1)), lambda: _one_sided(_stat(0.0, 0.1)), fired=_verdict_is("over"),
              silent=_verdict_is("agree")),
        Plant(lambda: _one_sided(_bounded(-0.5, UPPER)), lambda: _one_sided(_bounded(0.0, UPPER)),
              fired=lambda found: found.slack, silent=lambda found: not found.slack),
        Plant(lambda: _one_sided(_bounded(0.5, LOWER)), lambda: _one_sided(_bounded(0.0, LOWER)),
              fired=lambda found: found.slack, silent=lambda found: not found.slack)),
    "experiments.fuzz.understate:judge_entry": (
        Plant(lambda: understate.judge_entry(_entry(0.5), 1), lambda: understate.judge_entry(_entry(0.0), 1),
              fired=lambda found: found is not None and found.verdict in understate.FLAGS),
        Plant(lambda: understate.judge_entry(_entry(0.5), 1), lambda: understate.judge_entry({"stat": None}, 1),
              fired=lambda found: found is not None and found.verdict in understate.FLAGS)),
    "experiments.fuzz.understate:confirmation_kind": (
        Plant(lambda: understate.confirmation_kind(_UNDER, _UNDER),
              lambda: understate.confirmation_kind(_UNDER, _AGREE)),
        Plant(lambda: understate.confirmation_kind(_DIVERGED, _DIVERGED),
              lambda: understate.confirmation_kind(_UNDER, _DIVERGED)),
        Plant(lambda: understate.confirmation_kind(_UNDER, _UNDER),
              lambda: understate.confirmation_kind(_UNDER, None))),
    "experiments.fuzz.understate:confirms": Plant(lambda: understate.confirms(_UNDER, _UNDER),
                                                  lambda: understate.confirms(_UNDER, _AGREE)),
    "experiments.fuzz.understate:candidates": Plant(
        lambda: understate.candidates({"findings": [dataclasses.asdict(_UNDER)]}),
        lambda: understate.candidates({"findings": [dataclasses.asdict(_AGREE)]}), fired=bool),
    "experiments.fuzz.understate:reproduced": Plant(
        lambda: understate.reproduced(reproducer_of(_entry(0.5)), 1),
        lambda: understate.reproduced(reproducer_of(_entry(0.0)), 1), fired=bool),
    "experiments.fuzz.understate:check_budget": Plant(
        lambda: understate.check_budget(random_recipe(random.Random(13)), "width", 1024),
        lambda: understate.check_budget(random_recipe(random.Random(13)), "width", run.RATIOS[-1]),
        raises=understate.BudgetError),
    "experiments.fuzz.clocks:gate": (
        Plant(lambda: clocks.gate(_rate(30, 40), _rate(30, 40)), lambda: clocks.gate(_rate(0, 60), _rate(60, 60))),
        Plant(lambda: clocks.gate(UNRUN, UNRUN), lambda: clocks.gate(_rate(0, 60), _rate(60, 60))),
        Plant(lambda: clocks.gate(_rate(0, 60), _rate(10, 40)), lambda: clocks.gate(_rate(0, 60), _rate(60, 60))),
        Plant(lambda: clocks.gate(_rate(0, 60), _rate(1000, 1000)), lambda: clocks.gate(_rate(0, 60), _rate(60, 60)))),
    "experiments.fuzz.clocks:power_gate": (
        Plant(lambda: clocks.power_gate(_power(weak=True)), lambda: clocks.power_gate(_power(weak=False))),
        Plant(lambda: clocks.power_gate({"power": []}), lambda: clocks.power_gate(_power(weak=False))),
        Plant(lambda: clocks.power_gate({"power": [{"offset": "1/3", **UNRUN}]}),
              lambda: clocks.power_gate(_power(weak=False)))),
    "experiments.fuzz.clocks:row_gate": (
        Plant(lambda: _row_gate(_calibration(2.0)), lambda: _row_gate(_calibration(1.0))),
        Plant(lambda: _row_gate(_calibration(1.0, GATED)), lambda: _row_gate(_calibration(1.0))),
        Plant(lambda: _row_gate(_calibration(1.0), kind="fixed_steps"),
              lambda: _row_gate(_calibration(1.0), {"ratio": 1.0}, "fixed_steps")),
        Plant(lambda: _row_gate(_calibration(1.0), {"ratio": 2.0}), lambda: _row_gate(_calibration(1.0)))),
    "experiments.fuzz.clocks:_verdict": (
        Plant(lambda: _clock(0.5), lambda: _clock(0.0), fired=_says("mismatch"), silent=_says("consistent")),
        Plant(lambda: _clock(0.5, gated=GATED), lambda: _clock(0.5), fired=_says(GATED),
              silent=lambda found: found["verdict"] != GATED),
        Plant(lambda: _clock(0.0, exponent=None), lambda: _clock(0.0), fired=_says("undetermined"),
              silent=_says("consistent")),
        Plant(lambda: _clock(0.5, boundary="an edge optimum"), lambda: _clock(0.5), fired=_says("unresolved"),
              silent=_says("mismatch")),
        Plant(lambda: _clock(0.5, degenerate=1.0), lambda: _clock(0.5), fired=_says("unresolved"),
              silent=_says("mismatch")),
        Plant(lambda: _clock(0.0, weak="power below 0.5"), lambda: _clock(0.0), fired=_says("not rejected"),
              silent=_says("consistent"))),
    "experiments.fuzz.clocks:_forms_verdict": (
        Plant(lambda: _forms({"O": Fraction(1), "full": Fraction(2)}),
              lambda: _forms({"O": Fraction(0), "full": Fraction(1)}),
              fired=_says("mismatch"), silent=_says("undetermined")),
        Plant(lambda: _forms({"O": Fraction(1), "full": Fraction(2)}, GATED),
              lambda: _forms({"O": Fraction(1), "full": Fraction(2)}), fired=_says(GATED), silent=_says("mismatch"))),
    "experiments.fuzz.clocks:_differs": (
        Plant(lambda: clocks._differs("fixed", "fixed_batch", clocks.BASES[0]),
              lambda: clocks._differs("force", "fixed_steps", clocks.BASES[0])),
        Plant(lambda: clocks._differs("fixed", "fixed_batch", clocks.BASES[0]),
              lambda: clocks._differs("force", "fixed_batch", clocks.BASES[0]))),
    "experiments.verdicts:non_inferior": (
        Plant(lambda: verdicts.non_inferior(*_paired([float("nan"), -0.002, -0.001, -0.0015]), 0.01),
              lambda: verdicts.non_inferior(*_paired([-0.002, -0.001, 0.0, -0.0015]), 0.01)),
        Plant(lambda: verdicts.non_inferior(*_paired([0.012, 0.0125, 0.0115, 0.012]), 0.01),
              lambda: verdicts.non_inferior(*_paired([0.002, 0.0025, 0.0015, 0.002]), 0.01)),
        Plant(lambda: verdicts.non_inferior(*ONE_PAIR, 0.01),
              lambda: verdicts.non_inferior(*_paired([-0.002, -0.001, 0.0, -0.0015]), 0.01))),
    "experiments.verdicts:equivalent": (
        Plant(lambda: verdicts.equivalent(*_paired([0.012, 0.0125, 0.0115, 0.012]), 0.01),
              lambda: verdicts.equivalent(*_paired([-0.002, 0.001, 0.0, -0.0015]), 0.01)),
        Plant(lambda: verdicts.equivalent(*_paired([-0.012, -0.0125, -0.0115, -0.012]), 0.01),
              lambda: verdicts.equivalent(*_paired([-0.002, 0.001, 0.0, -0.0015]), 0.01)),
        Plant(lambda: verdicts.equivalent(*_paired([float("inf"), 0.001, 0.0, -0.0015]), 0.01),
              lambda: verdicts.equivalent(*_paired([-0.002, 0.001, 0.0, -0.0015]), 0.01))),
    "experiments.verdicts:paired": (
        Plant(lambda: verdicts.paired(*_paired([float("inf"), 0.001, 0.0, -0.0015])),
              lambda: verdicts.paired(*_paired([-0.002, 0.001, 0.0, -0.0015])),
              fired=lambda record: record["gap"] is None, silent=lambda record: record["gap"] is not None),
        Plant(lambda: verdicts.paired(*ONE_PAIR), lambda: verdicts.paired(*_paired([-0.002, 0.001, 0.0, -0.0015])),
              fired=lambda record: record["gap"] is None, silent=lambda record: record["gap"] is not None),
        Plant(lambda: verdicts.paired(*_paired([0.05, 0.06, 0.055, 0.052]), 0.01), _paired_within,
              fired=lambda record: record["non_inferior"] is False and record["equivalent"] is False,
              silent=_both_passed),
        Plant(lambda: verdicts.paired(*_paired([-0.05, -0.06, -0.055, -0.052]), 0.01), _paired_within,
              fired=lambda record: record["non_inferior"] is True and record["equivalent"] is False,
              silent=_both_passed)),
    "experiments.verdicts:within": (
        Plant(lambda: _drift(4 * TAU)["fixed"], lambda: _drift(0.0)["fixed"]),
        Plant(lambda: _drift(-4 * TAU)["fixed"], lambda: _drift(0.0)["fixed"])),
    "experiments.verdicts:drift_tost": (
        Plant(lambda: _drift(4 * TAU), lambda: _drift(0.0), fired=_unfixed),
        Plant(lambda: _drift(-4 * TAU), lambda: _drift(0.0), fired=_unfixed)),
    "experiments.verdicts:drift_verdicts": (
        Plant(lambda: verdicts.drift_verdicts([0.05, 0.3], 0.1), lambda: verdicts.drift_verdicts([-0.05, 0.05], 0.1),
              fired=_unfixed),
        Plant(lambda: verdicts.drift_verdicts([-0.3, -0.2], 0.1), lambda: verdicts.drift_verdicts([-0.05, 0.05], 0.1),
              fired=_falls, silent=lambda found: not found["falls"]),
        Plant(lambda: verdicts.drift_verdicts(None, 0.1), lambda: verdicts.drift_verdicts([-0.05, 0.05], 0.1),
              fired=lambda found: not found["fixed"] and not found["falls"])),
    "experiments.verdicts:optimum_drift": (
        Plant(lambda: _optimum_drift(2 * TAU), lambda: _optimum_drift(0.0), fired=_unfixed),
        Plant(lambda: _optimum_drift(-0.5), lambda: _optimum_drift(0.0), fired=_falls,
              silent=lambda found: not found["falls"]),
        Plant(lambda: verdicts.optimum_drift([(GRID[:2], np.ones((2, 2)))] * 4, AXIS, TAU), lambda: _optimum_drift(0.0),
              raises=verdicts.NoOptimum),
        Plant(lambda: _optimum_drift(0.0, optima=[None]), lambda: _optimum_drift(0.0), raises=ValueError)),
    "experiments.verdicts:drift_look": (
        Plant(lambda: _drift_look(2 * TAU), lambda: _drift_look(0.0), fired=_unfixed),
        Plant(lambda: _drift_look(0.0, verdicts.DRIFT_LOOKS[0] - 1), lambda: _drift_look(0.0), raises=ValueError)),
    "experiments.release.coord:probe_refusal": (
        Plant(lambda: coord.probe_refusal(_probe_model(tied=True)), lambda: coord.probe_refusal(_probe_model())),
        Plant(lambda: coord.probe_refusal(_probe_model(varying=True)), lambda: coord.probe_refusal(_probe_model()))),
    "experiments.release.coord:probe_rules_refusal": (
        Plant(lambda: _probe_rules("lr"), _probe_rules), Plant(lambda: _probe_rules("param"), _probe_rules),
        Plant(lambda: _probe_rules("steps"), _probe_rules)),
    "experiments.release.coord:check_family": Plant(
        lambda: coord.check_family({"ratios": LLAMA, "mix": {"atoms": [[("1", 2.0)] * 12] * 400}}),
        lambda: coord.check_family({"ratios": LLAMA, "mix": coord.mix_atoms(_mix_reaches(2))}), raises=ValueError),
    "experiments.release.coord:family_refusal": Plant(lambda: coord.family_refusal({6: 10 ** 4}, 6),
                                                      lambda: coord.family_refusal({1: 2}, 6)),
    "experiments.release.coord:closed_starts_least": tuple(
        Plant(lambda least=least: coord.closed_starts_least(*least),
              lambda greatest=greatest: coord.closed_starts_least(*greatest))
        for least, greatest in zip(LEAST, GREATEST, strict=True)),
    "experiments.release.coord:decay_bound_rejects": (
        Plant(lambda: _decay_bound(-2 * float(coord.DECAY)), lambda: _decay_bound(0.0)),
        Plant(lambda: _decay_bound(-2 * float(coord.DECAY), noise=False), lambda: _decay_bound(0.0, noise=False)),
        Plant(lambda: coord.decay_bound_rejects(None, coord.pass_level(0)), lambda: _decay_bound(0.0))),
    "experiments.release.coord:lack_of_fit": (
        Plant(lambda: coord.lack_of_fit(_law_fit(False), 0.05), lambda: coord.lack_of_fit(_law_fit(True), 0.05),
              fired=_lack),
        Plant(lambda: coord.lack_of_fit(_tie_fit(0.3), 0.05), lambda: coord.lack_of_fit(_tie_fit(0.0), 0.05),
              fired=_lack),
        Plant(lambda: _starved(_tie_fit(0.3)), lambda: _starved(_tie_fit(0.0)),
              fired=lambda found: found["D2_undetermined"]),
        Plant(lambda: coord.lack_of_fit(SINGULAR, 0.05), lambda: coord.lack_of_fit(_law_fit(True), 0.05),
              raises=ValueError)),
    "experiments.release.coord:decay_exclusion": Plant(
        lambda: coord.decay_exclusion(_decaying(True, excluded=False), 0.05),
        lambda: coord.decay_exclusion(_decaying(True), 0.05), fired=lambda found: not found["D2_rejects"]),
    "experiments.release.coord:lack_of_fit_fails": (
        Plant(lambda: coord.lack_of_fit_fails(coord.lack_of_fit(_law_fit(False), 0.05)),
              lambda: coord.lack_of_fit_fails(coord.lack_of_fit(_law_fit(True), 0.05))),
        Plant(lambda: coord.lack_of_fit_fails(_starved(_tie_fit(0.3))),
              lambda: coord.lack_of_fit_fails(_starved(_tie_fit(0.0))))),
    "experiments.release.coord:fit_passes": (
        Plant(lambda: coord.fit_passes(_law_fit(False), 0.05, 0.05),
              lambda: coord.fit_passes(_law_fit(True), 0.05, 0.05)),
        Plant(lambda: coord.fit_passes(_law_fit(True, a=0.0), 0.05, 0.05),
              lambda: coord.fit_passes(_law_fit(True), 0.05, 0.05))),
    "experiments.release.coord:slope_check": (
        Plant(lambda: _slope_check(-1.0), lambda: _slope_check(-1.0, coord.crossover.LOWERS), fired=_check_fails,
              silent=lambda check: not _check_fails(check)),
        Plant(lambda: _slope_check(1.0), lambda: _slope_check(1.0, coord.crossover.RAISES), fired=_check_fails,
              silent=lambda check: not _check_fails(check)),
        Plant(lambda: _slope_check(1.0, coord.crossover.LOWERS), lambda: _slope_check(0.0), fired=_check_fails,
              silent=lambda check: not _check_fails(check))),
    "experiments.release.coord:judge_at": (
        Plant(lambda: _judged(measured=1.5), lambda: _judged(), fired=_unpassed),
        Plant(lambda: _judged(se=0.5), lambda: _judged(), fired=_unpassed),
        Plant(lambda: _judged(se=None), lambda: _judged(), fired=_unpassed),
        Plant(lambda: _judged(bounds=False), lambda: _judged(), fired=_unpassed),
        Plant(lambda: _judged(shift=-2 * float(coord.DECAY)), lambda: _judged(), fired=_unpassed),
        Plant(lambda: _judged(fits=[_decaying(False)]), lambda: _judged(fits=[_decaying(True)]), fired=_unpassed),
        Plant(lambda: _judged(fits=[_decaying(True, excluded=False)]), lambda: _judged(fits=[_decaying(True)]),
              fired=_unpassed)),
    "experiments.release.coord:decide": (
        Plant(lambda: _decide(gated={"engine": []}), lambda: _decide(), fired=_verdict_of("FAIL"),
              silent=_verdict_of("PASS")),
        Plant(lambda: _decide(missing=[("engine", coord.REGISTERED, "delta", "t")]), lambda: _decide(),
              fired=_verdict_of("FAIL"),
              silent=_verdict_of("PASS")),
        Plant(lambda: _decide(_decided(undetermined="structural", passed=False)),
              lambda: _decide(_decided(undetermined="structural", passed=False, reported=True)),
              fired=_verdict_of("FAIL"), silent=_verdict_of("PASS")),
        Plant(lambda: _decide(_decided(undetermined="structural", passed=False)),
              lambda: _decide(_decided(undetermined="one seed", seed_limited=True, passed=False)),
              fired=_verdict_of("FAIL"), silent=_verdict_of("continue")),
        Plant(lambda: _decide(_decided(slope_failure="above", passed=False)), lambda: _decide(),
              fired=_verdict_of("FAIL"), silent=_verdict_of("PASS")),
        Plant(lambda: _decide(_decided(low_side=[{"law": "a", "D2_rejects": True}], passed=False)),
              lambda: _decide(_decided(low_side=[{"law": "a", "D2_rejects": False}])),
              fired=_verdict_of("FAIL"), silent=_verdict_of("PASS")),
        Plant(lambda: _decide(_decided(passed=False)), lambda: _decide(), fired=_verdict_of("continue"),
              silent=_verdict_of("PASS")),
        Plant(lambda: _decide(_decided(passed=False), last=True), lambda: _decide(_decided(passed=False)),
              fired=_verdict_of("FAIL"), silent=_verdict_of("continue")),
        Plant(lambda: _decide(conformance=(["a check off"], [])), lambda: _decide(), fired=_verdict_of("FAIL"),
              silent=_verdict_of("PASS")),
        Plant(lambda: _decide(conformance=([], ["a check underpowered"])), lambda: _decide(conformance=None),
              fired=_verdict_of("continue"), silent=_verdict_of("PASS"))),
    "experiments.release.coord:on_gpu": Plant(lambda: coord.on_gpu("cpu"), lambda: coord.on_gpu("cuda:0")),
    "experiments.release.collect:coord_passed": tuple(
        Plant(lambda fault=fault: collect.coord_passed(_coord_result(**fault)),
              lambda: collect.coord_passed(_coord_result(row={"passed": False, "reported": True})))
        for fault in COORD_PASS_FAULTS),
    "experiments.release.collect:_present": tuple(
        Plant(lambda item=item, other=other: collect._present(item, {other}),
              lambda item=item, key=key: collect._present(item, {key})) for item, key, other in PRESENT),
    "experiments.release.collect:_environment": (
        *(Plant(lambda fault=fault: _environment(**fault), _environment, fired=_gate_is("FAIL"), silent=_passes)
          for fault in ENVIRONMENT_FAULTS.values()),
        Plant(lambda: collect._environment(_scratch() / "check_env.json"), _environment, fired=_gate_is("MISSING"),
              silent=_passes)),
    "experiments.release.collect:_resume_status": (
        *(Plant(lambda change=change: _resume(change), _resume, fired=_gate_is("FAIL"), silent=_passes)
          for change in ("bf16 off", "det off", "a record more")),
        Plant(lambda: _resume("missing"), _resume, fired=_gate_is("MISSING"), silent=_passes),
        Plant(lambda: _resume("bf16 off"), lambda: _resume("bf16 near"), fired=_gate_is("FAIL"), silent=_passes)),
    "experiments.release.collect:_resumed_exactly": tuple(
        Plant(lambda edit=edit: _resumed(edit), _resumed) for edit in REQUEUE_FAULTS.values()),
    "experiments.release.collect:_requeue": (
        *(Plant(lambda edit=edit: _requeue(edit), _requeue, fired=_gate_is("FAIL"), silent=_passes)
          for edit in (*REQUEUE_FAULTS.values(), lambda events: _last(events, "train", step=11),
                       lambda events: _last(events, "train", tokens=1),
                       lambda events: [e for e in events if e.get("reason") != "stop"])),
        Plant(lambda: _requeue(finished=False), _requeue, fired=_gate_is("FAIL"), silent=_passes),
        Plant(lambda: _requeue(rows=2), _requeue, fired=_gate_is("FAIL"), silent=_passes),
        Plant(lambda: _requeue(rows=0), _requeue, fired=_gate_is("MISSING"), silent=_passes)),
    "experiments.release.collect:_data_order": (
        *(Plant(lambda edit=edit: _data_order(edit), _data_order, fired=_gate_is("FAIL"), silent=_passes)
          for edit in DATA_FAULTS.values()),
        Plant(lambda: _data_order(probes=2), _data_order, fired=_gate_is("MISSING"), silent=_passes)),
    "experiments.release.collect:_bench_calibration": (
        Plant(lambda: _bench(lambda row: True, drop=True), _bench, fired=_gate_is("MISSING"), silent=_passes),
        Plant(lambda: collect._bench_calibration([dict(row) for row in _bench_rows(True)], _release()), _bench,
              fired=_gate_is("FAIL"), silent=_passes),
        Plant(lambda: _bench(_largest_micro, tokens_per_s=None), _bench, fired=_gate_is("FAIL"), silent=_passes),
        Plant(lambda: _bench(_shape_of("llama"), max_mem_gb=89.0), lambda: _bench(_largest_micro, max_mem_gb=89.0),
              fired=_gate_is("FAIL"), silent=_passes),
        Plant(lambda: _bench(_shape_of("llama"), steps=30), _bench, fired=_gate_is("FAIL"), silent=_passes),
        Plant(lambda: _bench(lambda row: _shape_of("deepseek")(row) and row.get("dense_moe_benchmark"), drop=True),
              _bench, fired=_gate_is("FAIL"), silent=_passes)),
    "experiments.release.collect:_coord_result": (
        *(Plant(lambda fault=fault: _coord_read(**fault), _coord_read, fired=_refused,
                silent=lambda found: found["passed"] is True) for fault in COORD_FAULTS.values()),
        Plant(lambda: _coord_read(missing=True), _coord_read, fired=lambda found: found is None,
              silent=lambda found: found is not None)),
    "experiments.release.collect:gate_rows": (
        Plant(lambda: _stage1a(coords=_coord_dir(criteria=[])), _stage1a, fired=_gate_row("1a.1", "FAIL"),
              silent=_gate_row("1a.1", "PASS")),
        Plant(lambda: _stage1a(coords=_coord_dir(missing=True)), _stage1a, fired=_gate_row("1a.1", "MISSING"),
              silent=_gate_row("1a.1", "PASS")),
        Plant(lambda: _stage1a(duplicate=True), _stage1a, fired=_gate_row("1a.2", "FAIL"),
              silent=_gate_row("1a.2", "PASS")),
        Plant(lambda: _stage1a(drop=True), _stage1a, fired=_gate_row("1a.2", "MISSING"),
              silent=_gate_row("1a.2", "PASS")),
        Plant(lambda: _stage1a(plots=False), _stage1a, fired=_gate_row("1a.2", "MISSING"),
              silent=_gate_row("1a.2", "PASS")),
        Plant(lambda: collect.gate_rows("4", _scratch(), [], _scratch()), _stage1a, raises=ValueError)),
    "experiments.release.collect:_arm21": (
        Plant(lambda: collect._arm21(_runs(_drifting, _seed_drift(4 * TAU)), "llama", "engine"),
              lambda: collect._arm21(_runs(), "llama", "engine"), fired=_gate_is("FAIL"), silent=_passes, slow=True),
        Plant(lambda: collect._arm21(_runs(_flat_512, lambda row: {"val_loss": 1 - row["log2_lr"] / 100}), "llama",
                                     "engine"),
              lambda: collect._arm21(_runs(), "llama", "engine"), fired=_gate_is("FAIL"), silent=_passes, slow=True),
        Plant(lambda: collect._arm21(_runs(MISSING_W), "llama", "engine"),
              lambda: collect._arm21(_runs(), "llama", "engine"), fired=_gate_is("MISSING"), silent=_passes,
              slow=True)),
    "experiments.release.collect:_stage2": (
        Plant(lambda: _stage2(select=_picks(stage="parity"), change=lambda row: {"test_loss": 99.0}), _stage2,
              fired=_gate_row("2.2", "FAIL"), silent=_gate_row("2.2", "PASS"), slow=True),
        Plant(lambda: _stage2(extra=[{**next(r for r in _ladder()[1] if r["stage"] == "parity"), "name": "again"}]),
              _stage2, fired=_gate_row("2.2", "FAIL"), silent=_gate_row("2.2", "PASS"), slow=True),
        Plant(lambda: _stage2(select=_target("engine"), change=lambda row: {"test_loss": row["test_loss"] + 1}),
              _stage2, fired=_gate_row("2.3", "FAIL"), silent=_gate_row("2.3", "PASS"), slow=True),
        Plant(lambda: _stage2(select=_last_engine_seed), _stage2, fired=_gate_row("2.3", "MISSING"),
              silent=_gate_row("2.3", "PASS"), slow=True),
        Plant(lambda: _stage2(select=lambda row: _target("tuned sp")(row) and row["seed"] == 1,
                              change=lambda row: DIVERGED),
              _stage2, fired=_gate_row("2.3", "FAIL"), silent=_gate_row("2.3", "PASS"), slow=True),
        Plant(lambda: _stage2(extra=[{**next(r for r in _ladder()[1] if _last_engine_seed(r)), "name": "again"}]),
              _stage2, fired=_gate_row("2.3", "FAIL"), silent=_gate_row("2.3", "PASS"), slow=True),
        Plant(lambda: _stage2(select=_target("beta control"), change=lambda row: {"test_loss": row["test_loss"] - 1}),
              _stage2, fired=_gate_row("2.4", "FLAG"), silent=_gate_row("2.4", "PASS"), slow=True),
        Plant(lambda: _stage2(select=_picks(stage="parity"), change=lambda row: _parity_log(tokens=2048)), _stage2,
              fired=_gate_row("2.2", "FAIL"), silent=_gate_row("2.2", "PASS"), slow=True),
        Plant(lambda: _stage2(select=_picks(stage="parity"), change=lambda row: _parity_log(split="val")), _stage2,
              fired=_gate_row("2.2", "FAIL"), silent=_gate_row("2.2", "PASS"), slow=True),
        Plant(lambda: _stage2(select=_picks(stage="parity"), change=lambda row: _parity_log(data=None)), _stage2,
              fired=_gate_row("2.2", "FAIL"), silent=_gate_row("2.2", "PASS"), slow=True),
        Plant(lambda: _stage2(select=_p_seed_3), _stage2, fired=_gates("MISSING", "2.3", "2.4"),
              silent=_gates("PASS", "2.3", "2.4"), slow=True),
        Plant(lambda: _stage2(select=_p_spread,
                              change=lambda row: {"val_loss": 1 + 0.2 * (row["log2_lr"] - planted_optimum(row)) ** 2}),
              _stage2, fired=_gates("FAIL", "2.3", "2.4"), silent=_gates("PASS", "2.3", "2.4"), slow=True),
        Plant(lambda: _x_waiting(select=_beside_best, change=lambda row: DIVERGED), _x_waiting,
              fired=_gate_row(STABILITY, "FAIL"), silent=_gate_row(STABILITY, "MISSING"), slow=True),
        Plant(lambda: _x_waiting(select=_w_256, change=_edge_average),
              lambda: _stage2(select=_w_256, change=_edge_average),
              fired=_gate_row(STABILITY, "MISSING"), silent=_gate_row(STABILITY, "FAIL"), slow=True),
        Plant(lambda: _stage2(extra=[{**next(r for r in _ladder()[1] if _w_256(r)), "name": "duplicate"}]), _stage2,
              fired=_gate_row(STABILITY, "FAIL"), silent=_gate_row(STABILITY, "PASS"), slow=True),
        Plant(lambda: _stage2(select=_scan), _stage2, fired=_gate_row(STABILITY, "MISSING"),
              silent=_gate_row(STABILITY, "PASS"), slow=True),
        Plant(lambda: _stage2(select=MISSING_W), _stage2, fired=_gate_row(STABILITY, "MISSING"),
              silent=_gate_row(STABILITY, "PASS"), slow=True),
        Plant(lambda: _stage2(select=_own), _stage2, fired=_gate_row(STABILITY, "MISSING"),
              silent=_gate_row(STABILITY, "PASS"), slow=True),
        Plant(lambda: _stage2(select=_scan,
                              change=lambda row: {"val_loss": 1 + math.log2(row["role_lr"]["hidden"]) / 100}),
              _stage2, fired=_gate_row(STABILITY, "FAIL"), silent=_gate_row(STABILITY, "PASS"), slow=True),
        Plant(lambda: _stage2(select=_w_256, change=_edge_average), _stage2, fired=_gate_row(STABILITY, "FAIL"),
              silent=_gate_row(STABILITY, "PASS"), slow=True),
        Plant(lambda: _stage2(select=lambda row: _w_256(row) and row["seed"] == 1, change=lambda row: DIVERGED),
              _stage2, fired=_gate_row(STABILITY, "FAIL"), silent=_gate_row(STABILITY, "PASS"), slow=True),
        Plant(lambda: _stage2(select=_beside_best, change=lambda row: DIVERGED),
              _stage2, fired=_gate_row(STABILITY, "FAIL"), silent=_gate_row(STABILITY, "PASS"), slow=True)),
    "experiments.release.analyze:regret_walk": (
        Plant(lambda: analyze.regret_walk(_runs(_carried(1)), "llama"), lambda: analyze.regret_walk(_runs(), "llama"),
              fired=_reads("MISSING"), silent=_reads("PASS"), slow=True),
        Plant(lambda: analyze.regret_walk(_runs(extra=[{**next(r for r in _ladder()[1] if _carried(1)(r)),
                                                        "name": "again"}]), "llama"),
              lambda: analyze.regret_walk(_runs(), "llama"), fired=_reads("FAIL"), silent=_reads("PASS"), slow=True),
        Plant(lambda: analyze.regret_walk(_runs(_carried(2), lambda row: DIVERGED), "llama"),
              lambda: analyze.regret_walk(_runs(), "llama"), fired=_reads("FAIL"), silent=_reads("PASS"), slow=True)),
    "experiments.release.gates:_settle": (
        Plant(lambda: _settled("FAIL", waiting=("an input",)), lambda: _settled("PASS"), fired=_reads("MISSING"),
              silent=_reads("PASS")),
        Plant(lambda: _settled("FAIL", "MISSING"), lambda: _settled("PASS"), fired=_reads("MISSING"),
              silent=_reads("PASS")),
        Plant(lambda: _settled("FLAG", "FAIL"), lambda: _settled("PASS"), fired=_reads("FAIL"), silent=_reads("PASS")),
        Plant(lambda: _settled("PASS", "FLAG"), lambda: _settled("PASS"), fired=_reads("FLAG"), silent=_reads("PASS"))),
    "experiments.verdicts:regret_look": (
        Plant(lambda: _regret_look(0.375), _regret_look, fired=lambda found: not found["shown"],
              silent=lambda found: found["shown"]),
        Plant(lambda: _regret_look(look=1), _regret_look, raises=ValueError)),
    "experiments.verdicts:drift_difference": (
        Plant(lambda: _difference(-0.55), lambda: _difference(-0.3), fired=lambda found: found["falls"],
              silent=lambda found: not found["falls"]),
        Plant(lambda: _difference(-0.55, look=1), lambda: _difference(-0.3), raises=ValueError)),
    "experiments.verdicts:step_conformance": Plant(
        lambda: verdicts.step_conformance([read(0.0), read(0.11)]),
        lambda: verdicts.step_conformance([read(0.0), read(0.1)]),
        fired=lambda found: not found["shown"], silent=lambda found: found["shown"]),
    "experiments.verdicts:step_control": tuple(
        Plant(lambda side=side: verdicts.step_control(read(0.25 * side), 0.25 * side),
              lambda side=side: verdicts.step_control(read(0.12 * side), 0.25 * side)) for side in (1, -1)),
    "experiments.verdicts:tost": Plant(lambda: verdicts.tost(0.11, 0.01, 32, 0.125, verdicts.LEVEL),
                                       lambda: verdicts.tost(0.1, 0.01, 32, 0.125, verdicts.LEVEL)),
    "experiments.release.gates:authorizer.<locals>.check": Plant(lambda: _authorized(seed=99), _authorized),
    "experiments.verdicts:powered": (
        Plant(lambda: verdicts.powered(1.0, 1.0, _bracket()[0]), lambda: verdicts.powered(1.0, 1.0, _bracket()[1])),
        Plant(lambda: verdicts.powered(0.0, 1.0, 20), lambda: verdicts.powered(1.0, 1.0, 20), raises=ValueError),
        Plant(lambda: verdicts.powered(1.0, 0.0, 20), lambda: verdicts.powered(1.0, 1.0, 20), raises=ValueError),
        Plant(lambda: verdicts.powered(1.0, math.inf, 20), lambda: verdicts.powered(1.0, 1.0, 20), raises=ValueError)),
    "tensor_engine.validate:_decides": tuple(
        Plant(lambda m=missing: _decides(500, m, 0.5, ERROR_RATE, _fewest_deciding(500, m, 0.5) - 1),
              lambda m=missing: _decides(500, m, 0.5, ERROR_RATE, _fewest_deciding(500, m, 0.5)))
        for missing in (1, 2)),
    "experiments.release.coord:conformance_checks": Plant(
        lambda: _conformance(_measurement_fails), lambda: _conformance(_measured),
        fired=lambda found: found == ([], "RuntimeError: CUDA out of memory"),
        silent=lambda found: found[1] is None and len(found[0]) == 1),
    "experiments.release.preprocess:verify": (
        Plant(lambda: _verified("missing"), _verified),
        Plant(lambda: _verified("size"), _verified),
        Plant(lambda: _verified("flip"), _verified)),
}
