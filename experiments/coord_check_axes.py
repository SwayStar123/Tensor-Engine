"""Coordinate check for HDiT along four independent axes (CPU), through the public API only.

    python -m experiments.coord_check_axes run --data <cifar-10-batches-py> --out results/coord_check_axes
    python -m experiments.coord_check_axes analyze --out results/coord_check_axes
    python -m experiments.coord_check_axes conformance --out results/coord_check_axes
    python -m experiments.coord_check_axes run --conditions width_outer+width_mid --ratios 1,2,4,8,16,32 \\
        --out results/coord_check_wide

Each of width_outer, width_mid, depth_outer, depth_mid is grown alone and each pair together (``--conditions``,
``--ratios``; default ratios 1, 2, 4, 8). Two arms train a few Adam steps on CIFAR-10 diffusion: ``engine`` (the traced
rules) and ``standard`` (the model's own init, one lr). Every module's RMS output change on a fixed probe batch and its
RMS output at init are recorded; ``analyze`` fits their exponents over the ratios. The trace is built with
``check=False`` (``hdit_diffusion.TRACE_CHECK``), so a mistrace is not excluded. The engine arm is not run at a
condition whose setup the engine refuses (`refusals`: e.g. ``OpenBranchConstants`` where an envelope's branches move
apart, which HDiT's merge.proj init does under every condition growing one width axis without the other); ``analyze``
reports it refused.

Criterion (engine arm, per module): |slope - predicted slope| <= ``FINITE_SIZE`` plus the slope's margin
(`validate.Check`: the Student-t quantile times the standard error of the seeds' slopes, `validate.fit`'s reading, at
`validate.ERROR_RATE` split over the quantity's checks), the slope being the exponent p of change ~ ratio^p. The
prediction is the order onset's recurrence gives the module's output change through the steps run
(`onset.change_through`) on the condition's joint ray (every grown axis at rate 1). ``FINITE_SIZE`` is a stated,
hand-set, uncalibrated allowance (nothing derives it). A module whose margin exceeds ``FINITE_SIZE`` is underpowered
(reported noise-limited with the seeds it needs, not passed: `validate.gate`), so ``run`` needs ``--seeds``: take it
from the seeds `analyze` reports a pilot needs. Modules that are exactly zero get a zero check; the standard arm gets
no verdict.
It replaced the pre-baseline criterion (|slope| <= 0.2 for every module) after the baseline run; that verdict is
reproducible from commit e1ccd29e7. `conformance` checks the engine's per-quantity predictions along each single axis.

Records carry their settings and code version (commit, dirty flag, ``hf_transfer.tree_hash``); a sweep refuses an
existing record of other settings or another tree and ``analyze`` refuses mixed or non-current ones.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.nn.utils import parametrize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, DerivationError, Undetermined, factor_branches, validate
from tensor_engine.onset import change_through
from experiments.hdit_diffusion import (BASES, TRACE_CHECK, build_hdit, eval_batch, example, hdit_engine,
                                        load_cifar, loss_fn, train_batch)
from experiments.hf_transfer import code_version, tree_hash, write_atomic

# Finite-size allowance of a slope (`validate.gate`'s ``allowance``) over RATIOS: subleading terms bend the fits. Hand
# set, uncalibrated.
FINITE_SIZE = 0.2
# Finite-size allowance (`validate.off`) at the conformance ratios: subleading 1/sqrt(n) terms bend the fits.
CONFORMANCE_SIZES = 0.4
AXES = tuple(BASES)
CONDITIONS = [(a,) for a in AXES] + list(itertools.combinations(AXES, 2))
RATIOS = (1, 2, 4, 8)
ARMS = ("engine", "standard")
STEPS, LR, BATCH = 10, 2 ** -8, 32
PROBE_BATCH, PROBE_SEED = 8, 7
BETAS, EPS = (0.9, 0.99), 1e-12
FOCUS = ("merge.proj", "split.proj", "split")
DOUBLING_FOCUS = ("merge.proj", "split.proj", "mid.*.attn.out_proj", "mid.*.ff.down_proj")
LONG_AXIS = 4                                   # more ratios than this: report the slope of each doubling
QUANTITIES = (("delta", "change"), ("init_rms", "init rms"))
SCHEMA = 3
FIELDS = {"schema", "arm", "condition", "ratio", "seed", "axes", "seconds", "losses", "stacks", "groups", "multipliers",
          "param_rms", "init_rms", "delta", "settings", "code"}


def name_of(condition):
    return "+".join(condition)


def axes_at(condition, ratio):
    """The four axis values when the condition's axes are scaled by ``ratio``."""
    return {axis: base * ratio if axis in condition else base for axis, base in BASES.items()}


# ------------------------------------------------------------------------------------------------ provenance

def settings_of(steps=STEPS, lr=LR, batch=BATCH, probe_batch=PROBE_BATCH, ratios=RATIOS) -> dict:
    """The constants a run depends on, with the sweep's ratio set (JSON-normalised, so a loaded record compares
    equal)."""
    return json.loads(json.dumps({"steps": steps, "lr": lr, "batch": batch, "betas": BETAS, "eps": EPS,
                                  "probe_batch": probe_batch, "probe_seed": PROBE_SEED, "bases": BASES,
                                  "ratios": ratios}))


def code_state() -> dict:
    """HEAD commit, whether tracked files differ from it, and the ``tensor_engine/`` tree hash."""
    return {**code_version(), "tree": tree_hash()}


def check_same(record, settings, where):
    """Refuse a record of other settings or another engine tree than ``settings`` / the current tree."""
    if record["settings"] != settings:
        raise ValueError(f"{where}: settings {record['settings']} differ from {settings}")
    if record["code"]["tree"] != tree_hash():
        raise ValueError(f"{where}: tensor_engine tree {record['code']['tree'][:12]} differs from the current "
                         f"{tree_hash()[:12]}")


def check_uniform(records):
    """Refuse records of mixed settings or trees, or of a tree other than the current one."""
    if not records:
        raise ValueError("no records")
    settings = {json.dumps(r["settings"], sort_keys=True) for r in records}
    trees = {r["code"]["tree"] for r in records}
    if len(settings) > 1 or len(trees) > 1:
        raise ValueError(f"records of mixed provenance: {len(settings)} settings, {len(trees)} engine trees")
    check_same(records[0], records[0]["settings"], "records")


# ------------------------------------------------------------------------------------------------ running

def probe(model, batch, reference=None):
    """Outputs of every called module on ``batch``; with ``reference`` (an earlier call's outputs), their change."""
    outputs = {}

    def record(name):
        def hook(module, args, output):
            if name in outputs:
                raise RuntimeError(f"module {name!r} was called twice in one forward pass")
            outputs[name] = output.detach() if reference is None else (output.detach() - reference[name])
        return hook

    handles = [m.register_forward_hook(record(name)) for name, m in model.named_modules()
               if name and "parametrizations" not in name.split(".")]
    try:
        with torch.no_grad():
            model(*batch)
    finally:
        for handle in handles:
            handle.remove()
    return outputs


def rms(tensors):
    return {name: t.double().pow(2).mean().sqrt().item() for name, t in tensors.items()}


def optimizer_settings(model, optimizer):
    """{parameter name: lr, eps, betas} as the optimizer holds them."""
    names = {id(p): name for name, p in model.named_parameters()}
    # eps is None for an undamped or tangent group (EngineOptimizer checks damped ones carry it)
    return {names[id(p)]: {"lr": g["lr"], "eps": g.get("eps"), "betas": list(g["betas"])}
            for g in optimizer.param_groups for p in g["params"]}


def build_arm(engine, arm, scale, seed, lr=LR):
    """``(model, optimizer, free multiplier factors)`` of one arm at ``scale``, initialised under ``seed``."""
    traced, derivation, rules = engine
    torch.manual_seed(seed)
    model = build_hdit(**scale)
    free_factors = 0
    if arm == "engine":
        free_factors = len(traced.apply_multipliers(model, rules, scale, factors=derivation.factors,
                                                     branches=factor_branches(derivation), derivation=derivation))
        traced.init_(model, rules, scale)
        groups = traced.param_groups(model, rules, scale, lr, base_eps=EPS, base_betas=BETAS,
                                     reference=traced.bases, stock=True)
        optimizer = torch.optim.Adam(groups, betas=BETAS)
    elif arm == "standard":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=BETAS, eps=EPS)
    else:
        raise ValueError(f"unknown arm {arm!r}")
    return model, optimizer, free_factors


def refusals(engine, conditions, ratios):
    """{condition: the engine's refusal of its arm's setup (a `DerivationError` from `build_arm`) at the first of
    ``ratios`` it refuses}."""
    refused = {}
    for condition in conditions:
        for ratio in ratios:
            try:
                build_arm(engine, "engine", axes_at(condition, ratio), seed=0)
            except DerivationError as error:
                refused[condition] = f"{type(error).__name__} at ratio {ratio}: {error}"
                break
    return refused


def train(images, model, optimizer, seed, steps=STEPS, batch=BATCH):
    """``steps`` Adam steps on draws seeded by ``seed``; the losses."""
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(steps):
        inputs, target = train_batch(images, rng, batch)
        loss = loss_fn(model(*inputs), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def run_one(images, engine, arm, condition, ratio, seed, steps=STEPS, lr=LR, batch=BATCH, probe_batch=PROBE_BATCH,
            ratios=RATIOS):
    """Train one model for ``steps`` Adam steps; the record of every module's init RMS and RMS output change.
    ``ratios`` is the sweep's ratio set, which the record's settings carry."""
    started = time.time()
    traced = engine[0]
    scale = axes_at(condition, ratio)
    model, optimizer, free_factors = build_arm(engine, arm, scale, seed, lr)
    param_rms = rms({name: p.detach() for name, p in model.named_parameters()})
    multipliers = {"parametrized": sorted(name for name, m in model.named_modules() if parametrize.is_parametrized(m)),
                   "free_factors": free_factors}
    probe_inputs, _ = eval_batch(images, "val", probe_batch, PROBE_SEED)
    before = probe(model, probe_inputs)
    losses = train(images, model, optimizer, seed, steps, batch)
    delta = rms(probe(model, probe_inputs, reference=before))
    return {"schema": SCHEMA, "arm": arm, "condition": list(condition), "ratio": ratio, "seed": seed, "axes": scale,
            "seconds": time.time() - started, "losses": losses, "stacks": sorted(traced.stacks),
            "groups": optimizer_settings(model, optimizer), "multipliers": multipliers, "param_rms": param_rms,
            "init_rms": rms(before), "delta": delta,
            "settings": settings_of(steps, lr, batch, probe_batch, ratios),
            "code": code_state()}


def record_path(out, arm, condition, ratio, seed):
    return Path(out) / f"{arm}__{name_of(condition)}__r{ratio}__s{seed}.json"


def read_record(path):
    record = json.loads(Path(path).read_text())
    if record.get("schema") != SCHEMA or set(record) != FIELDS:
        raise ValueError(f"{path}: not a schema-{SCHEMA} record")
    return record


def load_records(out):
    return [read_record(path) for path in sorted(Path(out).glob("*.json"))]


def run_sweep(images, out, engine, conditions=CONDITIONS, ratios=RATIOS, *, seeds, arms=ARMS, log=print, **options):
    """Run every missing (arm, condition, ratio, seed) but the engine arm's where the engine refuses its setup
    (`refusals`); returns how many runs were executed. An existing record of other settings or another engine tree is
    refused, not skipped."""
    settings, done = settings_of(ratios=ratios, **options), 0
    refused = refusals(engine, conditions, ratios) if "engine" in arms else {}
    for condition, why in refused.items():
        log(f"engine   {name_of(condition)}: refused, not run ({why})")
    for condition, ratio, seed, arm in itertools.product(conditions, ratios, range(seeds), arms):
        if arm == "engine" and condition in refused:
            continue
        path = record_path(out, arm, condition, ratio, seed)
        if path.exists():
            check_same(read_record(path), settings, path)
            continue
        record = run_one(images, engine, arm, condition, ratio, seed, ratios=ratios, **options)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, json.dumps(record))
        done += 1
        log(f"{arm:8s} {name_of(condition):26s} r{ratio} s{seed}: {record['seconds']:6.1f}s "
            f"loss {record['losses'][-1]:.4f}")
    return done


# ------------------------------------------------------------------------------------------------ predictions

class _OutputNodes(torch.fx.Tracer):
    """Records, per module, the FX node its call returned."""

    def __init__(self):
        super().__init__()
        self.nodes = {}

    def call_module(self, m, forward, args, kwargs):
        out = super().call_module(m, forward, args, kwargs)
        if isinstance(out, torch.fx.Proxy):
            self.nodes[self.path_of_module(m)] = out.node.name
        return out


def canonical(name, stacks):
    """Pool the blocks of a depth stack: ``down.3.attn.out_proj`` -> ``down.*.attn.out_proj``."""
    for prefix in stacks:
        name = re.sub(rf"^{re.escape(prefix)}\.\d+(?=\.|$)", f"{prefix}.*", name)
    return name


def module_tensors(traced, model):
    """{canonical module: the engine tensor it outputs}, through the FX node each module returns in the base build."""
    tracer = _OutputNodes()
    tracer.trace(model)
    owners = {}
    for tensor, node in traced.tensor_nodes.items():
        owners.setdefault(node, []).append(tensor)
    unmapped = {m: node for m, node in tracer.nodes.items() if len(owners.get(node, ())) != 1}
    if unmapped:
        raise ValueError(f"modules whose output node is not exactly one engine tensor: {unmapped}")
    return {canonical(module, traced.stacks): owners[node][0] for module, node in tracer.nodes.items()}


@dataclass(frozen=True)
class Prediction:
    """What the engine predicts per canonical module: {quantity: {module: exponent along the ray, or None where no
    parameter reaches it}} and {quantity: modules whose output the engine predicts exactly zero}."""
    exponent: dict
    zero: dict
    undetermined: dict = field(default_factory=dict)


def predict(derivation, tensors, expected, condition, steps):
    """Read each row on the condition's joint ray, keeping domain refusals separate from absent signals: a change at
    the order onset reaches through ``steps`` Adam steps (`onset.change_through`)."""
    ray = {axis: Fraction(1) for axis in condition}
    exponents, zeros, refusals = {}, {}, {}
    for quantity, row in (("delta", "delta"), ("init_rms", "forward")):
        exponents[quantity], zeros[quantity], refusals[quantity] = {}, set(), {}
        for module, tensor in tensors.items():
            value = derivation.exponent_at(row, tensor, ray)
            if row == "delta" and value is not None and not isinstance(value, Undetermined):
                order = change_through(derivation, ADAM, tensor, steps)
                value = (Undetermined(order) if isinstance(order, str) else order.at(ray) if order is not None
                         else Undetermined("onset's recurrence reads it exactly zero through the steps run"))
            if isinstance(value, Undetermined):
                refusals[quantity][module] = value.reason
            elif (row, tensor) not in expected:
                zeros[quantity].add(module)
            exponents[quantity][module] = None if value is None or isinstance(value, Undetermined) else float(value)
    return Prediction(exponents, zeros, refusals)


# ------------------------------------------------------------------------------------------------ analysis

def slope(ratios, values):
    """The exponent p of values ~ ratios^p (least squares in log2-log2)."""
    return float(np.polyfit(np.log2(ratios), np.log2(values), 1)[0])


@dataclass
class Fit:
    status: str                       # fit | structural_zero | zero_in_some_runs | non_finite
    slope: float | None = None        # the mean of the seeds' slopes (`validate.seed_slopes`)
    seed_slopes: tuple = ()
    steps: tuple = ()                 # slope over each consecutive pair of ratios, on the seed-mean
    share: float = 1.0                # the seeds' effective share (`validate.effective_share`)
    varying: bool = False             # read pooled (`validate.Check.pooled`)

    @property
    def last(self):
        return self.steps[-1]

    def check(self, name, predicted):
        """The slope against ``predicted`` as a `validate.Check`, its standard error that of the seeds' slopes."""
        n = len(self.seed_slopes)
        se = float(np.std(self.seed_slopes, ddof=1) / math.sqrt(n))
        return validate.Check("delta", name, predicted, self.slope, se, n, share=self.share, pooled=self.varying)


PASS, FAIL, UNDERPOWERED = "pass", "fail", "underpowered"


class Verdict(NamedTuple):
    kind: str                   # PASS, FAIL or UNDERPOWERED
    seeds_needed: int | None    # an underpowered module's seeds (`Check.seeds_needed`)


def verdicts(fits, exponents):
    """{module: `Verdict`} of the modules (`validate.gate` per check, at ERROR_RATE split over the modules the engine
    predicts a change for). A module not fitted, or without a prediction (None: the engine predicts none), fails."""
    checks = {n: f.check(n, exponents[n]) for n, f in fits.items() if f.status == "fit" and exponents[n] is not None}
    level = validate.ERROR_RATE / max(len(checks), 1)
    result = {n: Verdict(FAIL, None) for n in fits}
    for n, check in checks.items():
        needed = check.seeds_needed(FINITE_SIZE, level)
        if check.failure(FINITE_SIZE, level) is not None:
            result[n] = Verdict(FAIL, None)
        elif needed is not None:
            result[n] = Verdict(UNDERPOWERED, needed)
        else:
            result[n] = Verdict(PASS, None)
    return result


def fit_module(by_ratio, *, varying: bool):
    """``by_ratio``: {ratio: [per-seed value]} of one module; ``varying``: its pooled block count changes across the
    ratios (`varying_copies`)."""
    ratios = sorted(by_ratio)
    values = np.array([by_ratio[r] for r in ratios], float)            # (ratio, seed)
    if not np.isfinite(values).all():
        return Fit("non_finite")
    if (values == 0).all():
        return Fit("structural_zero")
    if (values == 0).any():
        return Fit("zero_in_some_runs")
    mean = values.mean(axis=1)
    seed_slopes = tuple(validate.seed_slopes(np.log(np.array(ratios, dtype=float)), values, 1, varying=varying))
    return Fit("fit", float(np.mean(seed_slopes)), seed_slopes,
               tuple(slope(ratios[i:i + 2], mean[i:i + 2]) for i in range(len(ratios) - 1)),
               validate.effective_share(values, 1, varying=varying), varying)


def pooled(records, quantity):
    """{module: {ratio: [per-seed value]}} of one (arm, condition): blocks pooled by RMS, seeds in ascending order.
    Every module must be in every run."""
    stacks = records[0]["stacks"]
    table = {}
    for record in sorted(records, key=lambda r: r["seed"]):
        blocks = {}
        for name, value in record[quantity].items():
            blocks.setdefault(canonical(name, stacks), []).append(value)
        for name, values in blocks.items():
            table.setdefault(name, {}).setdefault(record["ratio"], []).append(math.sqrt(np.mean(np.square(values))))
    expected = {(r["ratio"], r["seed"]) for r in records}
    for name, by_ratio in table.items():
        if sum(len(values) for values in by_ratio.values()) != len(expected):
            raise ValueError(f"module {name!r} is missing from some of the {len(expected)} runs of {quantity}")
    return table


def varying_copies(records, quantity) -> frozenset:
    """The modules whose count of pooled blocks (`pooled`) changes across the runs' ratios."""
    stacks, counts = records[0]["stacks"], {}
    for record in records:
        for name, count in Counter(canonical(name, stacks) for name in record[quantity]).items():
            counts.setdefault(name, set()).add(count)
    return frozenset(name for name, found in counts.items() if len(found) > 1)


def group(records, ratios):
    """{(arm, condition): records}, each complete: every ratio of ``ratios`` with the same seeds."""
    groups = {}
    for record in records:
        groups.setdefault((record["arm"], tuple(record["condition"])), []).append(record)
    for key, rs in groups.items():
        seeds = {r["seed"] for r in rs}
        missing = [(ratio, seed) for ratio in ratios for seed in sorted(seeds)
                   if not any(r["ratio"] == ratio and r["seed"] == seed for r in rs)]
        if missing or len(rs) != len(ratios) * len(seeds):
            raise ValueError(f"{key}: incomplete or duplicated runs (ratio, seed) {missing}")
    return groups


def zero_failures(fits, predicted_zero, standard_zero):
    """{module: reason} of the zero modules whose zero the engine does not predict or the standard arm does not have."""
    failures = {}
    for name, fit in fits.items():
        if fit.status != "structural_zero":
            continue
        if name not in predicted_zero:
            failures[name] = "zero, not predicted by the engine"
        elif name not in standard_zero:
            failures[name] = "zero, not zero in the standard arm"
    return failures


def slope_failures(fits, exponents, judged):
    """{module: reason} of the modules that are not zero in every run and are off the engine's prediction (or too
    noisy to say: ``judged``, their `verdicts`)."""
    failures = {}
    for name, fit in fits.items():
        verdict, needed = judged[name]
        if fit.status == "structural_zero" or verdict == PASS:
            continue
        if fit.status != "fit":
            failures[name] = fit.status.replace("_", " ")
        elif exponents[name] is None:
            failures[name] = f"slope {fit.slope:+.2f} where the engine predicts no change"
        elif verdict == UNDERPOWERED:
            failures[name] = (f"slope {fit.slope:+.2f} vs predicted {exponents[name]:+.2f}, underpowered: needs "
                              f"~{needed} seeds, has {len(fit.seed_slopes)}")
        else:
            failures[name] = f"slope {fit.slope:+.2f} vs predicted {exponents[name]:+.2f}"
    return failures


def predicted_text(predicted):
    return "none" if predicted is None else f"{predicted:+.2f}"


def describe(name, fit, predicted, verdict=None):
    pred = predicted_text(predicted)
    if fit.status != "fit":
        return f"{name} {fit.status} (predicted {pred})"
    seeds = f"[{min(fit.seed_slopes):+.2f},{max(fit.seed_slopes):+.2f}]"
    tag = " noise-limited" if verdict == UNDERPOWERED else ""
    return f"{name} {fit.slope:+.2f} (predicted {pred}) seeds {seeds} last {fit.last:+.2f}{tag}"


def distance(fit, predicted):
    """|slope - predicted| for ranking; modules without a prediction rank first."""
    return abs(fit.slope - predicted) if fit.status == "fit" and predicted is not None else math.inf


def doubling_line(ratios, fits, exponents):
    """The slope of each consecutive doubling of the seed-mean change, per module of ``DOUBLING_FOCUS``."""
    parts = []
    for name in DOUBLING_FOCUS:
        if name not in fits:
            parts.append(f"{name} absent")
        elif fits[name].status != "fit":
            parts.append(f"{name} {fits[name].status}")
        else:
            parts.append(f"{name} {' '.join(f'{s:+.2f}' for s in fits[name].steps)} "
                         f"(predicted {predicted_text(exponents[name])})")
    pairs = " ".join(f"{a}>{b}" for a, b in zip(ratios, ratios[1:]))
    return f"    slope per doubling ({pairs}): " + "; ".join(parts)


def quantity_lines(arm, label, fits, exponents, zeros, standard_zero):
    """The report lines of one quantity of one (arm, condition) and the failures that count toward its verdict."""
    fitted = {n: f for n, f in fits.items() if f.status == "fit"}
    judged = verdicts(fits, exponents)
    off = [n for n, f in fits.items() if f.status != "structural_zero" and judged[n].kind != PASS]
    zero = sorted(n for n, f in fits.items() if f.status == "structural_zero")
    errors = [fitted[n].slope - exponents[n] for n in fitted if exponents[n] is not None]
    line = (f"  {label}: {len(fits)} modules, {len(zero)} structurally zero, {len(fitted)} fitted, "
            f"{len(off)} not passing (off the prediction by > {FINITE_SIZE} plus their margin, "
            f"or underpowered)")
    if errors:
        line += f", median |slope - predicted| {np.median(np.abs(errors)):.2f}"
    lines = [line, "    zero: " + ("; ".join(zero) or "none")]
    worst = sorted(fitted, key=lambda n: -distance(fitted[n], exponents[n]))[:4]
    lines.append("    worst: " + "; ".join(describe(n, fitted[n], exponents[n], judged[n].kind) for n in worst))
    failures = zero_failures(fits, zeros, standard_zero) if arm == "engine" else {}
    return lines, failures


def condition_lines(arm, condition, records, prediction, standard=None):
    """The report block of one (arm, condition); ``standard``: the standard arm's records of the same condition."""
    seconds = sum(r["seconds"] for r in records)
    ratios = sorted({r["ratio"] for r in records})
    lines = [f"{arm:8s} {name_of(condition)}  ({len(records)} runs, {seconds:.0f}s)"]
    diverged = [f"r{r['ratio']} s{r['seed']}" for r in sorted(records, key=lambda r: (r["ratio"], r["seed"]))
                if not all(math.isfinite(x) for x in r["losses"])]
    lines.append("  diverged runs (non-finite loss): " + (", ".join(diverged) or "none"))
    standard_zero = {}
    for quantity, _ in QUANTITIES:
        fits = {}
        if standard:
            vary = varying_copies(standard, quantity)
            fits = {n: fit_module(by, varying=n in vary) for n, by in pooled(standard, quantity).items()}
        standard_zero[quantity] = {n for n, f in fits.items() if f.status == "structural_zero"}
    judged, failing = 0, {}
    for quantity, label in QUANTITIES:
        vary = varying_copies(records, quantity)
        fits = {n: fit_module(by, varying=n in vary) for n, by in pooled(records, quantity).items()}
        exponents = prediction.exponent[quantity]
        unknown = sorted(set(fits) - set(exponents))
        if unknown:
            raise ValueError(f"no engine prediction for modules {unknown}")
        for name, why in prediction.undetermined.get(quantity, {}).items():
            if name in fits:
                lines.append(f"    {label} {name}: undetermined ({why})")
                del fits[name]
        block, zero_fail = quantity_lines(arm, label, fits, exponents, prediction.zero[quantity],
                                          standard_zero[quantity])
        lines += block
        failing.update({f"{label}: {n}": why for n, why in zero_fail.items()})
        if quantity == "delta":
            judged = len(fits)
            judged_slopes = verdicts(fits, exponents)
            slope_fail = slope_failures(fits, exponents, judged_slopes)
            if arm == "engine":
                failing.update({f"{label}: {n}": why for n, why in slope_fail.items()})
                lines.append(f"    failing: {len(slope_fail)} "
                             f"({sum(judged_slopes[n].kind == UNDERPOWERED for n in slope_fail)} noise-limited): "
                             + ("; ".join(describe(n, fits[n], exponents[n], judged_slopes[n].kind) for n in slope_fail)
                                or "none"))
            lines.append("    focus: " + "; ".join(
                describe(n, fits[n], exponents[n], judged_slopes[n].kind) if n in fits else f"{n} absent"
                for n in FOCUS))
            needed = [seeds for _, seeds in judged_slopes.values() if seeds is not None]
            lines.append(f"    seeds needed to power every module: {max(needed, default=0) or 'none more'}")
            if len(ratios) > LONG_AXIS:
                lines.append(doubling_line(ratios, fits, exponents))
    if arm == "engine":
        reasons = "; ".join(f"{n} ({why})" for n, why in failing.items())
        lines.append(f"  criterion: {'FAIL' if failing or not judged else 'PASS'}, {judged} modules judged"
                     + (f"; failing {reasons}" if failing else "") + ("; no module judged" if not judged else ""))
    return lines


def analysis_text(records, engine):
    check_uniform(records)
    ratios = tuple(records[0]["settings"]["ratios"])
    traced, derivation, _ = engine
    tensors = module_tensors(traced, build_hdit(**BASES))
    expected = validate.expected_quantities(derivation.graph)
    commits = sorted({(r["code"]["commit"][:9], r["code"]["dirty"]) for r in records})
    lines = [f"finite-size allowance {FINITE_SIZE} plus the slope's margin; slopes are exponents of change ~ ratio^p "
             f"over ratios {ratios}, judged against the engine's exponent along each condition's joint ray",
             f"settings {json.dumps(records[0]['settings'])}",
             f"code: commits {', '.join(c + (' (dirty)' if dirty else '') for c, dirty in commits)}; "
             f"tensor_engine tree {records[0]['code']['tree'][:12]}",
             f"trace check={TRACE_CHECK}" + ("" if TRACE_CHECK else ": the graph-equals-model check did not run, "
                                              "a mistrace is not excluded")]
    groups = group(records, ratios)
    conditions = sorted({condition for _, condition in groups}, key=CONDITIONS.index)
    refused = refusals(engine, conditions, ratios)
    for condition in conditions:
        ran = ("engine", condition) in groups
        if ran and condition in refused:
            raise ValueError(f"{name_of(condition)}: engine runs where the engine refuses ({refused[condition]})")
        if not ran and condition not in refused:
            raise ValueError(f"{name_of(condition)}: no engine runs, and the engine does not refuse it")
    order = sorted([*groups, *(("engine", c) for c in refused)],
                   key=lambda key: (ARMS.index(key[0]), CONDITIONS.index(key[1])))
    for arm, condition in order:
        if (arm, condition) not in groups:
            lines.append(f"engine   {name_of(condition)}  refused, not run: {refused[condition]}")
            continue
        prediction = predict(derivation, tensors, expected, condition, records[0]["settings"]["steps"])
        lines += condition_lines(arm, condition, groups[arm, condition], prediction,
                                 groups.get(("standard", condition)))
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ conformance

def conformance_text():
    traced, derivation, rules = hdit_engine()
    ratios = {axis: validate.STACK_RATIOS if axis in traced.stacks.values() else validate.DEFAULT_RATIOS
              for axis in traced.build_axes}
    result = validate.module_conformance(build_hdit, example, traced, derivation, rules, ADAM,
                                         ratios=ratios, seeds=3, allow_unobservable=True, device="cpu")
    tensors = module_tensors(traced, build_hdit(**BASES))
    focus = {tensors[name] for name in FOCUS}
    lines, exceed = [], 0
    for axis, checks in result.items():
        failures = validate.off(checks, CONFORMANCE_SIZES)
        exceed += len(failures)
        lines.append(f"{axis}: {len(checks)} checks, {len(failures)} off by more than {CONFORMANCE_SIZES} + k se")
        lines += [f"  {f}" for f in failures]
        lines += [f"  focus {c} error {c.error:+.2f}" for c in checks if c.name in focus]
    unobservable = sorted({f"{u.quantity} {u.name}" for u in result.unobservable})
    lines.append(f"unobservable, not checked ({len(unobservable)}): " + "; ".join(unobservable))
    lines.append(f"conformance at ratios {ratios}: {'PASS' if not exceed else 'FAIL'}, "
                 f"{exceed} checks off by more than {CONFORMANCE_SIZES} + k se")
    return "\n".join(lines)


def parse_conditions(text):
    """``width_outer,width_outer+width_mid`` -> [("width_outer",), ("width_outer", "width_mid")]; each a member of
    ``CONDITIONS``, none repeated."""
    named = {name_of(condition): condition for condition in CONDITIONS}
    names = text.split(",")
    if not set(names) <= named.keys() or len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(f"{text!r}: expected distinct names from {sorted(named)}")
    return [named[name] for name in names]


def parse_ratios(text):
    """``1,2,4,8,16`` -> (1, 2, 4, 8, 16): at least two positive integers, strictly increasing."""
    try:
        ratios = tuple(int(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: expected comma-separated integers") from None
    if len(ratios) < 2 or ratios[0] < 1 or any(a >= b for a, b in zip(ratios, ratios[1:])):
        raise argparse.ArgumentTypeError(f"{text!r}: expected at least two positive, strictly increasing ratios")
    return ratios


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("run", "analyze", "conformance"))
    parser.add_argument("--data", help="run: the CIFAR-10 python batches folder")
    parser.add_argument("--out", default="results/coord_check_axes")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--lr", type=float, default=LR, help="run: the base lr")
    parser.add_argument("--seeds", type=int, help="run: seeds per cell")
    parser.add_argument("--conditions", type=parse_conditions, default=CONDITIONS,
                        help="run: comma-separated conditions, axes joined by + (default all)")
    parser.add_argument("--ratios", type=parse_ratios, default=RATIOS, help="run: comma-separated ratios")
    return parser


def main():
    torch.set_num_threads(2)
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "run":
        if args.data is None:
            parser.error("run needs --data (the CIFAR-10 python batches folder)")
        if args.seeds is None:
            parser.error("run needs --seeds (the count a pilot's `analyze` reports as powering every module)")
        run_sweep(load_cifar(args.data), args.out, hdit_engine(), conditions=args.conditions, ratios=args.ratios,
                  seeds=args.seeds, steps=args.steps, lr=args.lr)
        return
    text = analysis_text(load_records(args.out), hdit_engine()) if args.command == "analyze" else conformance_text()
    print(text)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"{args.command}.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
