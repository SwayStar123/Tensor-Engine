"""Validate the range rule (`tensor_engine.precision.range`) on executed models (validation, not an engine input).

mlp (width sweep) and a pre-norm residual MLP stack (depth sweep), muP and unit gauges, three seeds pooled. Each
shape runs one forward/backward in float64 (the reference; v = torch Adam's `exp_avg_sq` after one step) and natively
in fp16 and fp32 (the null). Settings: native fp16; fp16 with the global loss-scale window's centre at the base;
E4M3 / E5M2 casts under a per-tensor scale fixed at the smallest shape (centred), and at the largest shape near the
top of the window (placement 0.9), where the shrinking tensors overflow as the axis shrinks. Events (overflow,
subnormal, flush) are counted over nonzero reference entries. bf16 shares fp32's exponent range and has no events at
these scales; its rounding boundaries are covered by the conformance casts.

Per stored tensor and threshold, scanning away from the base shape:
- exponent check (asserted): the measured onset against the onset of the base tensor's own entries rescaled by the
  derived exponent (no Gaussian law), within one grid step; excluded and listed: tensors with fewer than 10 / rate
  pooled nonzero entries, and outputs of zero-init parameters' ops, whose derived forward scale is their trained one;
- Gaussian-law check (reported): the measured onset against the stated law's crossing (`window`,
  `Quantity.crossing`, equal to `crossings` where it reports that direction); disagreements labelled readout (affine
  ops feeding the loss: softmax-gradient entries) or other;
- fraction check (reported): at every shape, measured vs rescaled fraction within 5 binomial SE; it resolves
  finite-size corrections to the exponents at these entry counts, so it is not asserted.
Unvalidated and counted: update, effective-weight and trained-regime rows (they need a trained run), graph inputs,
undetermined and empty-window rows. Backward tensors are measured at init against the derivation's backward scale.

    python -m experiments.precision_range
"""
from __future__ import annotations

import argparse
import functools
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, derive, parameterize
from tensor_engine.formats import E4M3, E5M2, FP16
from tensor_engine.model_zoo.models import mlp, prenorm_mlp_stack
from tensor_engine.parameterization import MultiplierFree, UnitInit
from tensor_engine.precision.quantity import Quantity
from tensor_engine.precision.range import (Kind, Regime, Threshold, crossings, fixed_scale, fractions, loss_scale,
                                           stored_tensors, window)
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel, Shape, loss_fn

RATES = {Threshold.OVERFLOW: 1e-3, Threshold.SUBNORMAL: 1e-2, Threshold.FLUSH: 1e-2}
BATCH, SEQ = 16, 8
RATIOS = [1, 2, 4, 8, 16]
FP8 = {E4M3: torch.float8_e4m3fn, E5M2: torch.float8_e5m2}
SETUPS = {
    "stack/depth": (prenorm_mlp_stack, {"in": 32, "d_model": 64, "d_ff": 64, "out": 32}, {"stream": 2}, "depth"),
    "mlp/width": (lambda: mlp(2), {"in": 32, "hidden": 64, "out": 32}, {}, "width"),
}
GAUGES = {"mup": MultiplierFree(), "unit": UnitInit()}
AFFINE = {"linear", "bias"}
UNVALIDATED = "update, effective-weight and trained-regime rows (they need a trained run)"


def point(axis: str, ratio: float) -> dict[str, float]:
    return {"width": 1.0, "depth": 1.0, axis: float(ratio)}


def readout(graph) -> set[str]:
    """Tensor and parameter names of the affine ops that feed the loss."""
    names, frontier = set(), list(graph.loss_inputs)
    while frontier:
        op = frontier.pop().producer
        if op is None or op.kind not in AFFINE:
            continue
        names |= {op.output.name, op.param.name}
        frontier.extend(op.inputs)
    return names


def run(graph, d, rules, setup, ratio, dtype, seed, unit, loss_scale_value=1.0):
    """Stored tensors of one forward/backward at ``dtype`` (float64: plus v after one Adam step), by measured key."""
    _, base, base_depth, axis = setup
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(base, point(axis, ratio), base_depth), unit=unit).double().to(dtype)
    gen = torch.Generator().manual_seed(1000 + seed)
    first = next(t for t in graph.tensors.values() if t.producer is None)
    size = base[first.dims[0].name]
    targets = torch.randint(0, base[graph.loss_inputs[0].dims[-1].name], (BATCH, SEQ), generator=gen)
    if first.encoding == "dense":
        inputs = {first.name: torch.randn(BATCH, SEQ, size, generator=gen, dtype=torch.float64).to(dtype)}
        logits, recorded = model(None, record=True, retain_grad=True, inputs=inputs)
    else:
        logits, recorded = model(torch.randint(0, size, (BATCH, SEQ), generator=gen), record=True, retain_grad=True)
    (loss_fn(logits, targets) * loss_scale_value).backward()
    out = {}
    for name, values in recorded.items():
        out[Kind.ACTIVATION, name] = [v.detach() for v in values]
        out[Kind.BACKWARD, name] = [v.grad for v in values if v.grad is not None]
    for key, p in model.params.items():
        name = key.rsplit("__", 1)[0]
        out.setdefault((Kind.WEIGHT, name), []).append(p.detach())
        if p.grad is not None:
            out.setdefault((Kind.GRADIENT, name), []).append(p.grad)
    stored = {key: torch.cat([v.double().flatten() for v in values]) for key, values in out.items() if values}
    if dtype is torch.float64:    # after the copies above: the step changes the weights in place
        opt = torch.optim.Adam(model.parameters())
        opt.step()
        v = {}
        for key, p in model.params.items():
            if p.grad is not None:
                v.setdefault((Kind.SECOND_MOMENT, key.rsplit("__", 1)[0]), []).append(opt.state[p]["exp_avg_sq"])
        stored.update({key: torch.cat([x.flatten() for x in values]) for key, values in v.items()})
    return stored


def measured(stored) -> tuple[dict, list]:
    """Engine key -> measured key for the rows an init run measures (the init gradient where it differs), and the
    unvalidated rows."""
    keys, unvalidated = {}, []
    for t in stored:
        has_init = any(s.key == (t.kind, t.name, Regime.INIT) for s in stored)
        if t.kind in (Kind.UPDATE, Kind.EFFECTIVE_WEIGHT) or (t.regime is Regime.TRAINED and (
                t.kind in (Kind.ACTIVATION, Kind.WEIGHT) or has_init)):
            unvalidated.append(t)
        else:
            keys[t.key] = (t.kind, t.name)
    return keys, unvalidated


def nonzero(x: torch.Tensor) -> torch.Tensor:
    return x[x != 0]


def law_rms(x: torch.Tensor, power: int) -> float:
    """RMS of the law variable (v = variable^2: sqrt of its mean)."""
    return (x.abs().mean() if power == 2 else x.pow(2).mean()).sqrt().item()


def thresholds_hit(x: torch.Tensor, fmt) -> dict[Threshold, torch.Tensor]:
    """Entries the format rounds past each threshold (round-to-nearest-even boundaries, `formats`)."""
    a = x.abs()
    return {Threshold.OVERFLOW: a >= float(fmt.overflow), Threshold.SUBNORMAL: a < float(fmt.normal),
            Threshold.FLUSH: a <= float(fmt.flush)}


def stored_events(stored: torch.Tensor, dtype) -> dict[Threshold, torch.Tensor]:
    """Events of values already held in ``dtype`` (as float64)."""
    return {Threshold.OVERFLOW: ~torch.isfinite(stored), Threshold.SUBNORMAL: stored.abs() < torch.finfo(dtype).tiny,
            Threshold.FLUSH: stored == 0}


def cast_events(x: torch.Tensor, dtype) -> dict[Threshold, torch.Tensor]:
    """Events of a cast; overflow = differs from the same rounding two binades lower (|x| >= 1), which also catches
    E4M3's saturation."""
    cast = x.to(dtype).double()
    ideal = (x / 4).to(dtype).double() * 4
    return {Threshold.OVERFLOW: (x.abs() >= 1) & (cast != ideal),
            Threshold.SUBNORMAL: cast.abs() < torch.finfo(dtype).tiny, Threshold.FLUSH: cast == 0}


def grid_onset(series, rate):
    """First ratio of the scan whose fraction reaches ``rate`` (None: none in the sweep)."""
    return next((ratio for ratio, value in series if value >= rate), None)


def onsets_agree(predicted, measured, end) -> bool:
    """Within one grid step. ``predicted`` may lie one step past the sweep's ``end`` (the extended grid point); a
    measured None means past the end, so it agrees with a prediction at the end or past it."""
    if measured is None:
        return predicted is None or predicted == end or predicted not in RATIOS
    return predicted is not None and abs(math.log2(predicted / measured)) <= 1


def check(label, fmt, stored, keys, setting, base_ratio, axis, excluded, rows):
    """``setting(key, ratio) -> (reference nonzero entries as stored values, their measured events)``. Per tensor and
    threshold, scanning away from ``base_ratio`` over the grid and one extended point past its end: the exponent check
    (asserted), the Gaussian-law onset and the per-ratio fractions (reported)."""
    scan = RATIOS if base_ratio == RATIOS[0] else RATIOS[::-1]
    extended = scan + [scan[-1] * (2 if base_ratio == RATIOS[0] else 0.5)]
    overflow_rate, underflow_rate = RATES[Threshold.OVERFLOW], RATES[Threshold.SUBNORMAL]
    setting = functools.cache(setting)
    base_values = {t.key: law_rms(setting(keys[t.key], base_ratio)[0], t.power) for t in stored}
    engine = {(c.tensor.key, c.threshold): c.size for c in crossings(
        stored, fmt, base_values, {axis: base_ratio}, overflow_rate, underflow_rate)}
    for t in stored:
        reference, _ = setting(keys[t.key], base_ratio)
        unit = Quantity(t.rms, 1.0)
        relative = {r: unit.at(point(axis, r)) / unit.at(point(axis, base_ratio)) for r in extended}
        bounds = window(fmt, t.power, overflow_rate, underflow_rate)
        for threshold, rate in RATES.items():
            row = {"setting": label, "tensor": f"{t.kind.value}:{t.name}:{t.regime.value}", "event": threshold.value,
                   "exponent": str(t.rms) if t.power == 1 else f"({t.rms})^2", "fractions": []}
            fraction_ok, series, rescaled_series, gaussian = True, [], [], []
            for ratio in extended:
                rescaled = reference * relative[ratio] ** t.power
                n_e, k_e = rescaled.numel(), thresholds_hit(rescaled, fmt)[threshold].sum().item()
                rescaled_series.append((ratio, k_e / n_e))
                law = fractions(fmt, base_values[t.key] * relative[ratio], t.power)
                gaussian.append((ratio, {Threshold.OVERFLOW: law.overflow, Threshold.SUBNORMAL: law.subnormal,
                                         Threshold.FLUSH: law.flush}[threshold]))
                if ratio not in RATIOS:
                    continue
                values, events = setting(keys[t.key], ratio)
                n_m, k_m = values.numel(), events[threshold].sum().item()
                pooled = max((k_m + k_e) / (n_m + n_e), 1 / (n_m + n_e))
                ok = abs(k_m / n_m - k_e / n_e) <= 5 * math.sqrt(pooled * (1 - pooled) * (1 / n_m + 1 / n_e))
                fraction_ok &= ok
                series.append((ratio, k_m / n_m))
                row["fractions"].append((ratio, n_m, k_m / n_m, k_e / n_e, ok))
            measured_onset, rescaled_onset = grid_onset(series, rate), grid_onset(rescaled_series, rate)
            event = " (event)" if {measured_onset, rescaled_onset} != {None} else " (no event)"
            entries = min(n for _, n, *_ in row["fractions"])
            agrees = onsets_agree(rescaled_onset, measured_onset, scan[-1])
            verdict = ("agrees" if agrees else "DISAGREES") + event
            if t.kind is Kind.ACTIVATION and t.name in excluded["zero-init output"]:
                row["exponent_check"] = f"excluded (zero-init output: its forward scale is not its init scale): " \
                                        f"{verdict.lower()}"
            elif entries < 10 / rate:
                row["exponent_check"] = f"excluded ({entries} entries): {verdict.lower()}"
            else:
                row["exponent_check"] = verdict
            row["fraction_check"] = ("within 5 SE" if fraction_ok else "outside 5 SE") + event
            row.update(measured_onset=measured_onset, rescaled_onset=rescaled_onset)
            if bounds.empty:
                row["law_check"] = "skipped: empty window"
                rows.append(row)
                continue
            crossing = Quantity(t.rms, base_values[t.key]).crossing(bounds.bound(threshold), axis, base_ratio)
            if (t.key, threshold) in engine:          # the engine's crossing, where it reports this direction
                assert math.isclose(engine[t.key, threshold], crossing), (t.key, threshold)
            gaussian_onset = grid_onset(gaussian, rate)
            law_agrees = onsets_agree(gaussian_onset, measured_onset, scan[-1])
            cause = "readout" if t.name in excluded["readout"] else "other"
            row.update(crossing=crossing, gaussian_onset=gaussian_onset)
            row["law_check"] = ("agrees" if law_agrees else f"disagrees ({cause})") + event
            rows.append(row)


def pool(runs: list[dict]) -> dict:
    return {key: torch.cat([r[key] for r in runs]) for key in runs[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="results/precision_range")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, null, unvalidated = [], [], set()
    seeds = range(args.seeds)
    for setup_name, setup in SETUPS.items():
        build, _, _, axis = setup
        graph = build()
        d = derive(graph, init_independent_of=("depth",))
        excluded = {"readout": readout(graph), "zero-init output": {
            op.output.name for op in graph.ops if op.param is not None and op.param.zero_init}}
        for gauge_name, gauge in GAUGES.items():
            rules = parameterize(d, ADAM, gauge)
            stored, _ = stored_tensors(d, ADAM, gauge)
            keys, skipped = measured(stored)
            unvalidated |= {f"{t.kind.value}:{t.name}:{t.regime.value}" for t in skipped}
            unit = gauge_name == "unit"
            label = f"{setup_name}/{gauge_name}"

            def runs(dtype, scale=1.0):
                return {r: pool([run(graph, d, rules, setup, r, dtype, s, unit, scale) for s in seeds]) for r in RATIOS}

            reference, native, fp32 = runs(torch.float64), runs(torch.float16), runs(torch.float32)
            for r in RATIOS:
                for k, x in reference[r].items():
                    if k[0] is Kind.SECOND_MOMENT:      # v is kept in the reference run only: stored by a cast
                        native[r][k], fp32[r][k] = x.to(torch.float16).double(), x.to(torch.float32).double()
                null.append(max(e.double().mean().item() for k in reference[r] for e in stored_events(
                    fp32[r][k][reference[r][k] != 0], torch.float32).values()))
            unvalidated |= {f"{t.kind.value}:{t.name}:{t.regime.value} (graph input, not recorded)" for t in stored
                            if t.key in keys and keys[t.key] not in reference[RATIOS[0]]}
            unvalidated |= {f"{t.kind.value}:{t.name}:{t.regime.value} ({t.rms.reason})" for t in stored
                            if t.key in keys and isinstance(t.rms, Undetermined)}
            measured_tensors = [t for t in stored if t.key in keys and keys[t.key] in reference[RATIOS[0]]
                                and not isinstance(t.rms, Undetermined)]

            def native_setting(key, ratio, scale=1.0, held=native):
                mask = reference[ratio][key] != 0
                return reference[ratio][key][mask] * scale, stored_events(held[ratio][key][mask], torch.float16)

            check(f"{label}/fp16", FP16, measured_tensors, keys, native_setting, RATIOS[0], axis, excluded, rows)
            base_rms = {t.key: law_rms(nonzero(reference[RATIOS[0]][keys[t.key]]), t.power) for t in measured_tensors}
            loss_window = loss_scale(measured_tensors, FP16, base_rms, point(axis, RATIOS[0]), {axis: RATIOS[0]},
                                     RATES[Threshold.OVERFLOW], RATES[Threshold.SUBNORMAL])
            s = (math.sqrt(loss_window.low * loss_window.high) if loss_window.low <= loss_window.high
                 else loss_window.high)
            scaled_runs = runs(torch.float16, s)
            check(f"{label}/fp16 loss scale {s:.3g} (window closes at {dict(loss_window.closes)[axis]})", FP16,
                  [t for t in measured_tensors if t.loss_scaled], keys,
                  lambda key, ratio: native_setting(key, ratio, s, scaled_runs), RATIOS[0], axis, excluded, rows)
            for fmt, dtype in FP8.items():
                for base_ratio, placement in ((RATIOS[0], 0.5), (RATIOS[-1], 0.9)):
                    placed = fixed_scale(measured_tensors, fmt, placement, RATES[Threshold.OVERFLOW],
                                         RATES[Threshold.SUBNORMAL])
                    scale = {keys[t.key]: (law_rms(nonzero(reference[base_ratio][keys[t.key]]), t.power)
                                           / placed[t.key]) ** t.power for t in measured_tensors if t.key in placed}
                    unvalidated |= {f"{t.kind.value}:{t.name}:{t.regime.value} in {fmt.name} (empty window)"
                                    for t in measured_tensors if t.key not in placed}

                    def fp8_setting(key, ratio, scale=scale, dtype=dtype):
                        x = nonzero(reference[ratio][key]) / scale[key]
                        return x, cast_events(x, dtype)

                    check(f"{label}/{fmt.name} scale fixed at ratio {base_ratio}, placement {placement}", fmt,
                          [t for t in measured_tensors if t.key in placed], keys, fp8_setting, base_ratio, axis,
                          excluded, rows)
    report(rows, null, unvalidated, out)


def report(rows, null, unvalidated, out):
    (out / "rows.json").write_text(json.dumps({"rows": rows, "null": null, "unvalidated": sorted(unvalidated)},
                                              indent=1, default=str))
    counts = {name: {} for name in ("exponent", "law", "fraction")}
    for row in rows:
        for name, tally in counts.items():
            status = row[f"{name}_check"]
            status = status.split(":")[0] if status.startswith("skipped") else status
            tally[status] = tally.get(status, 0) + 1
    asserted = [row for row in rows if row["exponent_check"] == "agrees (event)"]
    lines = [f"fp32 null max event fraction: {max(null):g}",
             *(f"{name} checks: {dict(sorted(tally.items()))}" for name, tally in counts.items()),
             f"asserted rows with an event: {len(asserted)} (by threshold: "
             f"{ {t.value: sum(row['event'] == t.value for row in asserted) for t in Threshold} })",
             f"unvalidated ({UNVALIDATED}; graph inputs; undetermined and empty-window rows): {len(unvalidated)}, "
             f"listed in rows.json"]
    for row in rows:
        detail = (f"{row['setting']} | {row['tensor']} {row['event']} | onsets: measured {row['measured_onset']}, "
                  f"rescaled base {row['rescaled_onset']}, gaussian {row.get('gaussian_onset')} | fractions (ratio, n, "
                  f"measured, rescaled base): {[(r, n, f'{m:.3g}', f'{e:.3g}') for r, n, m, e, _ in row['fractions']]}")
        if "disagrees" in row["exponent_check"].lower():
            lines.append(f"exponent {row['exponent_check']}: {detail}")
        if "disagrees" in row["law_check"]:
            lines.append(f"gaussian law {row['law_check']}: {detail}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    assert max(null) == 0, "fp32 null shows events"
    assert not any(row["exponent_check"].startswith("DISAGREES") for row in rows), "exponent onsets disagree"


if __name__ == "__main__":
    main()
