"""Gate 1a.1: measured width slopes of every arm against the exponents derived for that arm, on random token batches."""

import argparse
from contextlib import contextmanager
from fractions import Fraction
import json
import math
from pathlib import Path
import numpy as np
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
SLOPE_TOLERANCE = 0.15    # PROTOCOL 1a.1: |measured - derived| width slope of every gated quantity
ARMS = ("sp", "mup", "engine")
QUANTITIES = ("forward", "delta")
# PROTOCOL 1a.1 (change log 2026-11-03, crossovers): one step's tokens (TRACE_BATCH x SEQ, the sign law's use count)
# and the vocabulary (the head's fixed fan-out) are the crossovers' base counts: smaller ones tighten the derived
# finite-width interval. SEQ is the smallest power of two above DeepSeek's attention window (16)
VOCAB = 109
SEQ = 32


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
        VOCAB,
        SEQ,
        32,
        True,
        args.log2_lr,
        seed,
        TRACE_BATCH,
        TRACE_BATCH * SEQ * args.steps,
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
        {"batch_seqs": TRACE_BATCH, "tokens": TRACE_BATCH * SEQ * args.steps},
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
            cfg, ratios=(1, 2, 4), seeds=args.seeds, steps=1, device=args.device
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


def criteria(arm, derivation, widths, rms):
    """One row per measured quantity: the derived width exponent e (forward: `Derivation.forward`, delta: the
    one-step `Derivation.delta`), the measured slope over all widths (`validate.compare`; the delta measured is the
    cumulative change after ``--steps`` steps, compared with the one-step prediction) and whether it lies within
    SLOPE_TOLERANCE of the derived finite-width interval [e - E, e]: the dropped crossover terms only lower the local
    slopes, by at most E = `Crossovers.error` at the narrowest width (0 without crossovers). A quantity without a
    single derived exponent (missing, an Envelope, Undetermined, not finitely evaluable, resting on a rule requirement
    violated along width, `Derivation.unsound_along`, or on a crossover of unknown base) is undetermined: it does not
    pass, and its measured slope is still reported (None only where the RMS is zero). Rows resting on crossovers also
    report their minimum width (`Crossovers.min_ratio` at SLOPE_TOLERANCE times ``widths[0]``, the traced base width),
    whether it is an upper bound and the assumptions it rests on."""
    ratios = tuple(width / widths[0] for width in widths)
    keys = list(rms[widths[0]])
    reasons, comparable, found, errors, violations = {}, [], {}, {}, {}
    unsound_along_width = derivation.unsound_along({"width": Fraction(1)})
    crossovers = derivation.crossovers
    narrowest = crossovers.error(ratios[0], "width")
    for quantity, name in keys:
        exponent = (derivation.forward if quantity == "forward" else derivation.delta).get(name)
        unsound = unsound_along_width.get((quantity, name))
        resting = crossovers.rests_on((quantity, name), "width")
        unknown = crossovers.unknown((quantity, name), "width")
        if resting:
            low = None if unknown else crossovers.min_ratio((quantity, name), "width", SLOPE_TOLERANCE)
            found[quantity, name] = {
                "min_width": None if unknown else low * widths[0],
                "min_width_conservative": crossovers.conservative((quantity, name), "width"),
                "min_width_stated": sorted({s.name for c in resting for s in c.stated}),
            }
        if unsound:
            violations[quantity, name] = _violations(unsound)
            reasons[quantity, name] = _unsound_reason(quantity, unsound)
        elif isinstance(exponent, Mono) and not _evaluable(exponent, ratios):
            reasons[quantity, name] = (f"the derivation's {quantity} exponent {exponent} has no finite value at the "
                                       "measured widths (an unconverged evaluation; see the arm's issues)")
        elif not isinstance(exponent, Mono):
            reasons[quantity, name] = f"the derivation's {quantity} exponent is {exponent}"
        elif unknown:
            reasons[quantity, name] = "its finite-width error is not derived: " + "; ".join(unknown)
        else:
            comparable.append((quantity, name))
            errors[quantity, name] = narrowest.get((quantity, name), 0.0)
    data = {ratio: {key: rms[width][key] for key in comparable} for ratio, width in zip(ratios, widths)}
    checks = {(check.quantity, check.name): check
              for check in compare(derivation.graph, derivation, "width", ratios, data)} if comparable else {}
    rows = []
    for key in keys:
        check = checks.get(key)
        reason = reasons.get(key)
        if reason is None and check is None:
            reason = "validate.compare left it out (a structural zero)"
        elif reason is None and not math.isfinite(check.engine):
            reason = f"non-finite derived slope {check.engine}"
        ys = [rms[width][key] for width in widths]
        measured = (check.measured if check is not None
                    else float(np.polyfit(np.log(ratios), np.log(ys), 1)[0]) if all(y > 0 for y in ys) else None)
        error = None if reason else errors[key]
        rows.append({
            "arm": arm,
            "quantity": key[0],
            "tensor": key[1],
            "predicted": None if reason else check.engine,
            "finite_width_error": error,
            "measured": measured,
            "rms": {str(width): rms[width][key] for width in widths},
            **found.get(key, {"min_width": None, "min_width_conservative": True, "min_width_stated": []}),
            "violations": violations.get(key, []),
            "undetermined": reason,
            "passed": reason is None and (check.engine - error - SLOPE_TOLERANCE <= check.measured
                                              <= check.engine + SLOPE_TOLERANCE),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=("llama", "deepseek"), required=True)
    parser.add_argument("--widths", default="128,256,512,1024")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    output = Path(args.out)
    if output.exists():
        return 0
    widths = [int(value) for value in args.widths.split(",")]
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
            for seed in range(1, args.seeds + 1):
                cfg = _config(args, args.arch, arm, width, seed, widths)
                # the traced dense MoE (train checks sparse equals it), with the indexer loss train.py builds
                model, groups, _ = build(cfg, sparse_moe=False, indexer_loss=cfg.arch == "deepseek")
                model.to(args.device)
                generator = torch.Generator(device=args.device).manual_seed(seed)
                tokens = torch.randint(
                    0, cfg.vocab, (cfg.batch_seqs, cfg.seq + 1), generator=generator, device=args.device
                )
                samples.append(measure(model, groups, tokens, args.steps, traced.stacks, positions))
            rms[width] = {key: float(np.mean([sample[key] for sample in samples])) for key in samples[0]}
        rows += criteria(arm, derivation, widths, rms)
    failures, unmeasurable = conformance_failures(args, widths)
    for failure in failures:
        print(f"conformance FAIL {failure}")
    if unmeasurable is not None:
        print(f"conformance unmeasurable (reported, not gated): {unmeasurable}")
    for row in rows:
        verdict = "PASS" if row["passed"] else f"UNDETERMINED ({row['undetermined']})" if row["undetermined"] else "FAIL"
        predicted_slope = ("n/a" if row["predicted"] is None else f"{row['predicted']:+.3f} (finite-width "
                           f"[{row['predicted'] - row['finite_width_error']:+.3f}, {row['predicted']:+.3f}])")
        measured_slope = "n/a" if row["measured"] is None else f"{row['measured']:+.3f}"
        print(f"{row['arm']:6s} {row['quantity']:7s} {row['tensor']:24s} derived {predicted_slope} "
              f"measured {measured_slope} {verdict}")
    missing = sorted({(arm, quantity, tensor) for arm in ARMS for quantity in QUANTITIES for tensor in gated[arm]}
                     - {(row["arm"], row["quantity"], row["tensor"]) for row in rows})
    for arm, quantity, tensor in missing:
        print(f"{arm:6s} {quantity:7s} {tensor:24s} MISSING")
    passed = all(gated.values()) and not missing and all(row["passed"] for row in rows) and not failures
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "arch": args.arch,
                "widths": widths,
                "steps": args.steps,
                "gated": gated,
                "criteria": rows,
                "issues": issues,
                "conformance_failures": failures,
                "conformance_unmeasurable": unmeasurable,
                "passed": passed,
            },
            indent=2,
        )
        + "\n"
    )
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
