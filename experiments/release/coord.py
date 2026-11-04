"""Gate 1a.1: measured width slopes of every arm against the exponents derived for that arm, on random token batches."""

import argparse
from contextlib import contextmanager
from fractions import Fraction
import json
import math
from pathlib import Path
import numpy as np
from scipy import stats
import torch

from tensor_engine import Mono
from tensor_engine.frontend import _symbolic_trace
from tensor_engine.validate import (HeldSelection, UnsupportedMeasurementError, _change, _ModuleRecorder,
                                    _node_positions, _ratios, _recorded_values, _rms, _structural_position,
                                    compare)

from .arms import TRACE_BATCH, _builders, _engine_key, build, engine_conformance, predicted
from .config import RunConfig
from .train import training_loss


TOLERANCE = 0.4    # PROTOCOL 1a.1: the engine arm's module_conformance slopes
CONFORMANCE_SEEDS = 3    # PROTOCOL 1a.1: module_conformance's seeds (the power rule sets the low side's only)
SLOPE_TOLERANCE = 0.15    # PROTOCOL 1a.1: |measured - derived| width slope of every gated quantity
# PROTOCOL 1a.1: the rate at which the gate's low-side checks, all together over both models, pass an arm whose
# crossover law has no leading term, and the rate at which they fail one whose law holds (each split equally between
# the models' runs, then over a run's fits: `judge`)
ERROR_RATE = 0.05
WIDTHS = (128, 256, 512, 1024)    # PROTOCOL 1a.1, both models; any other widths is a CPU check, not the gate
STEPS = 10    # PROTOCOL 1a.1
PILOT_SEEDS = range(101, 104)    # PROTOCOL 1a.1: the pilot's seeds, disjoint from the gate's 1..count
POWER = 0.95    # PROTOCOL 1a.1: the power each low-side t-test must reach at the seed count its pilot derives
ARMS = ("sp", "mup", "engine")
ARCHS = ("llama", "deepseek")
# PROTOCOL 1a.1: arms outside the theory's domain, whose rows resting on violated requirements are reported, not gated
UNSOUND_REPORTED = ("sp",)
QUANTITIES = ("forward", "delta")


def _config(args, arch, arm, width, seed, widths):
    dims = (
        {
            "head_dim": 32,
            "rotary_dim": 8,
            "index_dim": 16,
            "index_heads": 2,
            "window": 16,
            "groups": 2,
            "topk_encoder": 8,
            "topk_decoder": 8,
        }
        if arch == "deepseek"
        else {}
    )
    return RunConfig(
        "coord",
        "smoke",
        arch,
        arm,
        width,
        1,
        4 if arch == "deepseek" else 0,
        dims,
        320,
        128,
        32,
        True,
        args.log2_lr,
        seed,
        TRACE_BATCH,        # one step's sequences: the engine traces them (`Graph.base_uses`, the crossovers' counts)
        TRACE_BATCH * 128 * args.steps,
        TRACE_BATCH,
        0.02,
        0.1,
        [0.9, 0.95],
        1e-8,
        0.1,
        None if arm == "engine" else 1.0,
        0.006 if arch == "deepseek" else 0.02,
        widths[0],
        {
            "width": widths[:2],
            "depth": [1, 2],
            **({"experts": [4, 8]} if arch == "deepseek" else {}),
        },
        {"batch_seqs": TRACE_BATCH, "tokens": TRACE_BATCH * 128 * args.steps},
        0,
        128,
        128,
        "",
        False,
        False,
        "ddp",
        30,
        True,
        False,
        1,
    )


def conformance_failures(args, widths):
    """(engine-arm checks missing the measured slope by more than TOLERANCE, the reason the engine could not measure
    the model or None); PROTOCOL 1a.1 gates the former and reports the latter."""
    cfg = _config(args, args.arch, "engine", widths[0], 1, widths)
    try:
        checks = engine_conformance(
            cfg, ratios=(1, 2, 4), seeds=CONFORMANCE_SEEDS, steps=1, device=args.device
        )
    except (UnsupportedMeasurementError, ValueError) as error:
        return [], f"{type(error).__name__}: {error}"
    failures = [
        f"{axis}: {check}"
        for axis, axis_checks in checks.items()
        for check in axis_checks
        if check.exceeds(TOLERANCE)
    ]
    return failures, None


def gated_positions(cfg, traced):
    """{engine tensor: structural position} of every stack's stream and every loss input, mapped from the trace's base
    build as `validate._module_measure` maps them."""
    builder, _ = _builders(_engine_key(cfg))
    base = {axis: traced.bases[axis] for axis in traced.build_axes}
    with torch.random.fork_rng():
        model = builder(**base) if traced.build_with_keywords else builder(base["width"])
    at = _node_positions(_symbolic_trace(model), traced.stacks)
    for prefix in traced.stacks:
        if f"{prefix}.stream" not in traced.graph.tensors:
            raise UnsupportedMeasurementError(f"stack {prefix!r} has no stream tensor in the graph")
    names = [*(f"{prefix}.stream" for prefix in traced.stacks), *(tensor.name for tensor in traced.graph.loss_inputs)]
    return {name: _structural_position(traced, at, name) for name in names}


@contextmanager
def _without_indexer_kl(model):
    """The indexer KL off: a side term of the training loss whose data-dependent branch FX cannot trace; it changes no
    value of the forward."""
    computing = [module for module in model.modules() if getattr(module, "compute_indexer_loss", False)]
    for module in computing:
        module.compute_indexer_loss = False
    try:
        yield
    finally:
        for module in computing:
            module.compute_indexer_loss = True


def _record(model, inputs, stacks, positions):
    """(the values at ``positions`` of one eval-mode pass, the number of `objective` values it executed)."""
    model.eval()
    with torch.no_grad(), _without_indexer_kl(model):
        recorder = _ModuleRecorder(model, stacks)
        recorder.run(inputs)
    values = {name: [x.detach().clone() for x in _recorded_values(recorder, name, position)]
              for name, position in positions.items()}
    return values, len(recorder.objectives)


def measure(model, groups, tokens, steps, stacks, positions):
    """{(quantity, tensor): RMS}: forward at init, delta after ``steps`` AdamW steps on the arms' training loss
    (`train.training_loss`, next-token targets as train.py's batches), which must train every `objective` the forward
    executes; top-k selections held fixed through every pass (`validate.HeldSelection`, as module_conformance holds
    them)."""
    optimizer = torch.optim.AdamW(groups)
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    with HeldSelection() as held:
        before, objectives = _record(model, inputs, stacks, positions)
        for _ in range(steps):
            held.rewind()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss, indexer_terms = training_loss(model, model(inputs), targets)
            if len(indexer_terms) != objectives:
                raise ValueError(f"the training loss has {len(indexer_terms)} indexer terms for the forward's "
                                 f"{objectives} objectives: a loss input of the graph would go untrained")
            (loss + sum(indexer_terms)).backward()
            optimizer.step()
        held.rewind()
        after, _ = _record(model, inputs, stacks, positions)
    values = {}
    for name, xs in before.items():
        if len(after[name]) != len(xs):
            raise ValueError(f"{name}: recording changed across the optimizer steps")
        values["forward", name] = _rms(xs)
        values["delta", name] = _rms([_change(x, y) for x, y in zip(after[name], xs)])
    return values


def _evaluable(exponent, ratios):
    try:
        return all(math.isfinite(exponent.value(_ratios("width", ratio))) for ratio in ratios)
    except OverflowError:
        return False


def _violations(unsound):
    return [{"tensor": v.tensor, "quantity": v.quantity, "issue": v.issue} for v in unsound]


def _unsound_reason(quantity, unsound):
    ops = {}
    for v in unsound:
        ops.setdefault(v.tensor, []).append(v.quantity)
    listed = ", ".join(f"{tensor} ({', '.join(dict.fromkeys(quantities))})" for tensor, quantities in ops.items())
    return (f"the derivation's {quantity} exponent rests on violated requirements at {listed}; "
            f"first: {unsound[0].tensor} {unsound[0].quantity}: {unsound[0].issue}")


def low_side(e, power, gap, ratios, seeds):
    """The two-term law a crossover declares, RMS^power = a r^(power e) + b r^(power (e - gap)) with r the width over
    the base width, fitted per seed (``seeds``: per seed, the RMS at each ratio) by least squares relative to each
    width's seed mean (seed noise is multiplicative): a's mean, its standard error over the seeds and their degrees of
    freedom; the lack-of-fit F of the law against the seeds' pure error with its degrees of freedom (a decay the law
    cannot carry, e.g. one slower than its dropped term but still vanishing, fails it); and the cosine between the
    law's two terms over the ratios (near 1: a and b barely separable, which the standard error carries).
    Unidentifiable (a reason, not a fit) with fewer than three widths (no fit to test) or two seeds, or seeds that do
    not vary."""
    law = f"RMS^{power} = a n^{power * e:g} + b n^{power * (e - gap):g}"
    if len(set(ratios)) < 3:
        return {"law": law, "unidentifiable": f"{law}: two coefficients leave no fit to test below three widths"}
    if len(seeds) < 2:
        return {"law": law, "unidentifiable": f"{law}: a single seed gives no standard error"}
    r = np.asarray(ratios, dtype=float)
    ys = np.asarray(seeds, dtype=float) ** power                # seeds x widths
    if not (np.isfinite(ys).all() and (ys > 0).all()):
        return {"law": law, "unidentifiable": f"{law}: an RMS is zero or not finite"}
    mean = ys.mean(axis=0)
    terms = np.stack([r ** (power * e), r ** (power * (e - gap))], axis=1) / mean[:, None]
    ys = ys / mean
    a = np.linalg.lstsq(terms, ys.T, rcond=None)[0][0]
    pure = float(((ys - 1) ** 2).sum())
    se = float(a.std(ddof=1) / math.sqrt(len(a)))
    if not (se > 0 and pure > 0 and math.isfinite(se)):
        return {"law": law, "unidentifiable": f"{law}: the seeds do not vary, so a has no standard error"}
    fitted = terms @ np.linalg.lstsq(terms, np.ones(len(r)), rcond=None)[0]
    df_fit, df_pure = len(r) - 2, ys.size - len(r)
    unit = terms / np.linalg.norm(terms, axis=0)
    return {"law": law, "a": float(a.mean()), "se": se, "df": len(a) - 1,
            "F": float(len(a) * ((1 - fitted) ** 2).sum() / df_fit / (pure / df_pure)), "F_df": [df_fit, df_pure],
            "cosine": float(unit[:, 0] @ unit[:, 1])}


def criteria(arm, derivation, widths, rms, steps):
    """One row per measured quantity (``rms``: width -> quantity -> its RMS per seed): the derived width exponent e
    (forward: `Derivation.forward`, delta: the one-step `Derivation.delta`) and the measured slope of the seeds' mean
    RMS over all widths (`validate.compare`; the delta measured is the cumulative change after ``--steps`` steps,
    compared with the one-step prediction, against the crossovers that bound a change through ``steps`` steps,
    `Crossover.applies`). A row resting on no crossover along width is two-sided: within
    SLOPE_TOLERANCE of e. One resting on crossovers (`Derivation.crossovers_along`) is one-sided above, at most
    SLOPE_TOLERANCE above e, since its identity claims' dropped terms only lower the local slope; below, each distinct
    law its crossovers declare is fitted (`low_side`) and its leading coefficient must be significantly positive
    (`judge`). A quantity without a single derived exponent (missing, an Envelope, Undetermined, not finitely
    evaluable, resting on a rule requirement violated along width, `Derivation.unsound_along`, on a crossover of a
    forward rule (a forward scale may be read inversely, so the crossover's sign is not derived), or on one of a claim
    that is not an identity), or whose law is unidentifiable, is undetermined: it does not pass, and its measured slope
    is still reported (None only where the RMS is zero). So is one measured across a crossover of its exponent
    (`Derivation.crossed_along`: past a "below" one, the rank reading's, or before an "above" one of alternatives).
    Rows of a `UNSOUND_REPORTED` arm undetermined only by violated requirements are reported, not gated. Each "above"
    crossover's own minimum width (`Crossover.min_ratio` at SLOPE_TOLERANCE times ``widths[0]``, the traced base
    width) and each "below" one's maximum (`Crossover.max_ratio`) are reported, not gated: they bound nothing about
    the row. ``passed`` is set by `judge`."""
    ratios = tuple(width / widths[0] for width in widths)
    keys = list(rms[widths[0]])
    mean = {width: {key: float(np.mean(seeds)) for key, seeds in by.items()} for width, by in rms.items()}
    reasons, comparable, violations = {}, [], {}
    unsound_along_width = derivation.unsound_along({"width": Fraction(1)})
    along = derivation.crossovers_along("width", step=steps)       # the change through ``steps`` steps
    past = derivation.crossed_along("width", ratios, step=steps)
    resting = {key: tuple(c for c in found if c.holds == "above") for key, found in along.items()}
    for quantity, name in keys:
        exponent = (derivation.forward if quantity == "forward" else derivation.delta).get(name)
        unsound = unsound_along_width.get((quantity, name))
        found = resting.get((quantity, name), ())
        inverse = [str(c) for c in found if c.quantity == "forward"]
        not_identity = [str(c) for c in found if c.kind != "identity"]
        if unsound:
            violations[quantity, name] = _violations(unsound)
            reasons[quantity, name] = _unsound_reason(quantity, unsound)
        elif isinstance(exponent, Mono) and not _evaluable(exponent, ratios):
            reasons[quantity, name] = (f"the derivation's {quantity} exponent {exponent} has no finite value at the "
                                       "measured widths (an unconverged evaluation; see the arm's issues)")
        elif not isinstance(exponent, Mono):
            reasons[quantity, name] = f"the derivation's {quantity} exponent is {exponent}"
        elif past.get((quantity, name)):
            reasons[quantity, name] = ("it is measured across a crossover of its exponent: "
                                       + "; ".join(map(str, past[quantity, name])))
        elif inverse:
            reasons[quantity, name] = ("it rests on a crossover of a forward rule, and a forward scale may be read "
                                       "inversely, so the crossover's sign is not derived: " + "; ".join(inverse))
        elif not_identity:
            reasons[quantity, name] = ("it rests on crossovers of claims that are not identities, whose one-sided "
                                       "reading is not derived: " + "; ".join(not_identity))
        else:
            comparable.append((quantity, name))
    data = {ratio: {key: mean[width][key] for key in comparable} for ratio, width in zip(ratios, widths)}
    checks = {(check.quantity, check.name): check
              for check in compare(derivation.graph, derivation, "width", ratios, data, step=steps)
              } if comparable else {}
    rows = []
    for key in keys:
        check = checks.get(key)
        reason = reasons.get(key)
        if reason is None and check is None:
            reason = "no slope measured"
        if reason is None and not math.isfinite(check.engine):
            reason = f"the derived exponent's slope is {check.engine}"
        ys = [mean[width][key] for width in widths]
        measured = (check.measured if check is not None
                    else float(np.polyfit(np.log(ratios), np.log(ys), 1)[0]) if all(y > 0 for y in ys) else None)
        found = resting.get(key, ())
        fits = [] if reason else [
            low_side(check.engine, power, float(gap), ratios,
                     [[rms[width][key][seed] for width in widths] for seed in range(len(rms[widths[0]][key]))])
            for power, gap in dict.fromkeys((c.power, c.leading - c.dropped) for c in found)]
        unidentifiable = [fit["unidentifiable"] for fit in fits if "unidentifiable" in fit]
        if unidentifiable:
            reason = "the low-side law is unidentifiable at the measured widths and seeds: " + "; ".join(unidentifiable)
        rows.append({
            "arm": arm,
            "quantity": key[0],
            "tensor": key[1],
            "predicted": None if reason else check.engine,
            "one_sided": bool(found),
            "measured": measured,
            "rms": {str(width): rms[width][key] for width in widths},
            "crossovers": [str(c) for c in along.get(key, ())],      # distinct (`Derivation.crossovers`)
            "local_min_widths": [None if (low := c.min_ratio(SLOPE_TOLERANCE)) is None else low * widths[0]
                                 for c in found],
            "local_max_widths": [None if (high := c.max_ratio()) is None else high * widths[0]
                                 for c in along.get(key, ()) if c.holds == "below"],
            "low_side": [] if reason else fits,
            "violations": violations.get(key, []),
            "undetermined": reason,
            "reported": arm in UNSOUND_REPORTED and key in violations,
            "upper": reason is None and (check.measured <= check.engine + SLOPE_TOLERANCE if found
                                         else not check.exceeds(SLOPE_TOLERANCE)),
        })
    return rows


def fit_level(fits):
    """Each low-side test's level in a model run with ``fits`` low-side fits."""
    return ERROR_RATE / (len(ARCHS) * max(fits, 1))


def judge(rows):
    """Set each row's ``passed`` (``rows``: one model's run): its slope check holds and, for every low-side fit, a / se
    reaches the one-sided Student-t quantile and the law's lack-of-fit F stays within its F quantile, both at this
    run's share of ERROR_RATE (1 / len(ARCHS)) over its fits."""
    fits = [fit for row in rows for fit in row["low_side"]]
    level = fit_level(len(fits))
    for fit in fits:
        fit["level"] = level
        fit["threshold"] = float(stats.t.isf(level, fit["df"]))
        fit["F_threshold"] = float(stats.f.isf(level, *fit["F_df"]))
        fit["t"] = fit["a"] / fit["se"]
        fit["passed"] = fit["t"] >= fit["threshold"] and fit["F"] <= fit["F_threshold"]
    for row in rows:
        row["passed"] = row["upper"] and all(fit["passed"] for fit in row["low_side"])
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=ARCHS, required=True)
    parser.add_argument("--widths", default=",".join(map(str, WIDTHS)))
    seeding = parser.add_mutually_exclusive_group(required=True)
    seeding.add_argument("--pilot", action="store_true", help="run PILOT_SEEDS: the power rule's input")
    seeding.add_argument("--count", type=Path, help="the seed count `seeds.py` derived from this run's pilot")
    seeding.add_argument("--seeds", type=int, help="a diagnostic at seeds 1..N: no gate verdict")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    output = Path(args.out)
    if output.exists():
        return 0
    widths = [int(value) for value in args.widths.split(",")]
    run = (args.arch, widths, args.steps)
    if args.count is not None:
        count = json.loads(args.count.read_text())
        if not isinstance(count["seeds"], int) or count["seeds"] < 2:
            parser.error(f"{args.count} supports no seed count: {count.get('reasons')}")
        if (count["arch"], count["widths"], count["steps"]) != run:
            parser.error(f"{args.count} was derived for (arch, widths, steps) "
                         f"{(count['arch'], count['widths'], count['steps'])}, not this run's {run}")
    kind = ("pilot" if args.pilot else "diagnostic" if args.seeds is not None
            else "gate" if (tuple(widths), args.steps) == (WIDTHS, STEPS) else "CPU check")
    seeds = PILOT_SEEDS if args.pilot else range(1, (args.seeds if args.seeds is not None else count["seeds"]) + 1)
    rows, issues, gated = [], {}, {}
    for arm in ARMS:
        args.log2_lr = -8 if arm == "engine" else -10
        traced, derivation = predicted(_config(args, args.arch, arm, widths[0], 1, widths))
        issues[arm] = [str(issue) for issue in derivation.issues]    # reported: an arm's issues do not block its exponents
        positions = gated_positions(_config(args, args.arch, arm, widths[0], 1, widths), traced)
        gated[arm] = list(positions)
        rms = {}
        for width in widths:
            samples = []
            for seed in seeds:
                cfg = _config(args, args.arch, arm, width, seed, widths)
                # the traced dense MoE (train checks sparse equals it), with the indexer loss train.py builds
                model, groups, _ = build(cfg, sparse_moe=False, indexer_loss=cfg.arch == "deepseek")
                model.to(args.device)
                generator = torch.Generator(device=args.device).manual_seed(seed)
                tokens = torch.randint(
                    0, cfg.vocab, (cfg.batch_seqs, cfg.seq + 1), generator=generator, device=args.device
                )
                samples.append(measure(model, groups, tokens, args.steps, traced.stacks, positions))
                del model, groups    # freed before the next seed's build: one model in memory at a time
            rms[width] = {key: [sample[key] for sample in samples] for key in samples[0]}
        rows += criteria(arm, derivation, widths, rms, args.steps)
    judge(rows)
    failures, unmeasurable = ([], "not run: a pilot") if args.pilot else conformance_failures(args, widths)
    for failure in failures:
        print(f"conformance FAIL {failure}")
    if unmeasurable is not None:
        print(f"conformance unmeasurable (reported, not gated): {unmeasurable}")
    for row in rows:
        verdict = ("PASS" if row["passed"] else f"REPORTED ({row['undetermined']})" if row["reported"]
                   else f"UNDETERMINED ({row['undetermined']})" if row["undetermined"] else "FAIL")
        predicted_slope = ("n/a" if row["predicted"] is None else f"{row['predicted']:+.3f}"
                           + (f" (one-sided: ≤ {row['predicted'] + SLOPE_TOLERANCE:+.3f})" if row["one_sided"] else ""))
        measured_slope = "n/a" if row["measured"] is None else f"{row['measured']:+.3f}"
        print(f"{row['arm']:6s} {row['quantity']:7s} {row['tensor']:24s} derived {predicted_slope} "
              f"measured {measured_slope} {verdict}")
        for fit in row["low_side"]:
            print(f"       low side {fit['law']}: a = {fit['a']:.4g} ± {fit['se']:.2g}, t = {fit['t']:.2f} "
                  f"vs ≥ {fit['threshold']:.2f} (df {fit['df']}); fit F = {fit['F']:.2f} "
                  f"vs ≤ {fit['F_threshold']:.2f} (df {fit['F_df'][0]}, {fit['F_df'][1]}); level {fit['level']:.2g}, "
                  f"term cosine {fit['cosine']:.3f}: {'PASS' if fit['passed'] else 'FAIL'}")
    missing = sorted({(arm, quantity, tensor) for arm in ARMS for quantity in QUANTITIES for tensor in gated[arm]}
                     - {(row["arm"], row["quantity"], row["tensor"]) for row in rows})
    for arm, quantity, tensor in missing:
        print(f"{arm:6s} {quantity:7s} {tensor:24s} MISSING")
    checks_passed = (all(gated.values()) and not missing and all(row["passed"] or row["reported"] for row in rows)
                     and not failures)
    if not args.pilot:
        print(f"{kind}: {'PASS' if checks_passed else 'FAIL'} at seeds 1..{len(seeds)}, widths {widths}, "
              f"{args.steps} steps" + ("" if kind == "gate" else " (not the registered gate: no verdict)"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "arch": args.arch,
                "widths": widths,
                "steps": args.steps,
                "seeds": list(seeds),
                "kind": kind,
                "gated": gated,
                "missing": missing,
                "criteria": rows,
                "issues": issues,
                "conformance_failures": failures,
                "conformance_unmeasurable": unmeasurable,
                "checks_passed": None if args.pilot else checks_passed,
                "passed": checks_passed if kind == "gate" else None,
            },
            indent=2,
        )
        + "\n"
    )
    return 0 if args.pilot else int(not checks_passed)


if __name__ == "__main__":
    raise SystemExit(main())
