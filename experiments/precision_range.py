"""Validate the range rule (`tensor_engine.precision.range`) on executed models (validation, not an engine input).

For mlp (width sweep) and a pre-norm residual MLP stack (depth sweep), each under the muP and unit gauges, one
forward/backward runs in float64 (the reference) and natively in fp16 / bf16 / fp32 (fp32: the null), and torch Adam
takes one step on the reference to give v (`exp_avg_sq`). Per stored tensor the float64 RMS at the base shape is the
caller's base value (v: its law variable's RMS, sqrt(mean v)); the engine's crossing ratio (`crossings`) predicts the
onset of each event, compared with the measured onset in the native run (overflow = a nonzero reference entry stored
as inf / NaN; subnormal = stored below the smallest normal; flush = stored as zero), over the nonzero entries (a ReLU's
exact zeros are representable). Two scaled settings are checked the same way: fp8 (E4M3 / E5M2) casts of the reference
under a per-tensor scale fixed at the base (centred in its window), and an fp16 run whose loss is scaled by the global
loss-scale window's geometric centre at the base. Measured tensors are init-regime ones (weights, activations, the
init gradient where it differs) and the derivation's backward scale, which equals its init scale on these models.

Tolerance: the measured onset is the first grid ratio (factor 2 apart) whose event fraction reaches the rate; it
agrees when it is within one grid step of the first grid ratio at or past the engine's crossing, since near the
crossing the fraction sits at the rate and Monte Carlo noise can move the first exceedance by one point. Rows are
excluded from the assertion, and listed, when (a) the tensor has fewer than 10 / rate entries at the base, so one
entry moves the fraction by more than a tenth of the rate, or (b) it is a readout tensor (the affine ops feeding the loss and their
parameters), whose entries follow the softmax gradient's one-hot structure rather than the stated Gaussian law.

    python -m experiments.precision_range [--seeds 3]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from tensor_engine import ADAM, derive, parameterize
from tensor_engine.formats import BF16, E4M3, E5M2, FP16, FP32
from tensor_engine.model_zoo.models import mlp, prenorm_mlp_stack
from tensor_engine.parameterize import MultiplierFree, UnitInit
from tensor_engine.precision.range import (Kind, Regime, crossings, fixed_scale, fractions, loss_scale,
                                           stored_tensors)
from tensor_engine.torch_model import GraphModel, Shape, loss_fn

OVERFLOW_RATE, UNDERFLOW_RATE = 1e-4, 1e-2
RATES = {"overflow": OVERFLOW_RATE, "subnormal": UNDERFLOW_RATE, "flush": UNDERFLOW_RATE}
BATCH, SEQ = 8, 8
RATIOS = [1, 2, 4, 8, 16]
NATIVE = {FP16: torch.float16, BF16: torch.bfloat16}
FP8 = {E4M3: torch.float8_e4m3fn, E5M2: torch.float8_e5m2}
SETUPS = {
    "stack/depth": (prenorm_mlp_stack, {"in": 32, "d_model": 64, "d_ff": 64, "out": 32}, {"stream": 2}, "depth"),
    "mlp/width": (lambda: mlp(2), {"in": 32, "hidden": 64, "out": 32}, {}, "width"),
}
GAUGES = {"mup": MultiplierFree(), "unit": UnitInit()}
AFFINE = {"linear", "bias"}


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


def run(graph, d, rules, base, base_depth, ratios, dtype, seed, unit, loss_scale_value=1.0):
    """Stored tensors of one forward/backward at ``dtype`` (float64: plus v after one Adam step), by measured key."""
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(base, ratios, base_depth), unit=unit).double().to(dtype)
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


def measured_key(stored) -> dict:
    """Engine key -> measured key for the regimes the run measures (init; backward: the derivation's scale)."""
    keys = {}
    for t in stored:
        if t.kind in (Kind.UPDATE, Kind.EFFECTIVE_WEIGHT) or (t.kind is Kind.ACTIVATION and t.regime is Regime.TRAINED):
            continue
        if t.kind in (Kind.GRADIENT, Kind.SECOND_MOMENT) and t.regime is Regime.TRAINED and any(
                s.key == (t.kind, t.name, Regime.INIT) for s in stored):
            continue
        keys[t.key] = (t.kind, t.name)
    return keys


def law_rms(x: torch.Tensor, power: int) -> float:
    """RMS of the law variable over the nonzero entries (v = variable^2: sqrt of its mean)."""
    nonzero = x[x != 0]
    return (nonzero.mean() if power == 2 else nonzero.pow(2).mean()).sqrt().item()


def events(reference: torch.Tensor, stored: torch.Tensor, tiny: float) -> dict[str, float]:
    s = stored[reference != 0]
    return {"overflow": (~torch.isfinite(s)).double().mean().item(), "subnormal": (s.abs() < tiny).double().mean().item(),
            "flush": (s == 0).double().mean().item()}


def cast_events(x: torch.Tensor, dtype) -> dict[str, float]:
    """Events of a cast over the nonzero entries; overflow = differs from the same rounding two binades lower
    (|x| >= 1), which also catches E4M3's saturation."""
    x = x[x != 0]
    cast = x.to(dtype).double()
    ideal = (x / 4).to(dtype).double() * 4
    return {"overflow": ((x.abs() >= 1) & (cast != ideal)).double().mean().item(),
            "subnormal": (cast.abs() < torch.finfo(dtype).tiny).double().mean().item(),
            "flush": (cast == 0).double().mean().item()}


def grid_onset(value):
    return next((r for r in RATIOS if r >= value), None) if value is not None else None


def compare(label, fmt, stored, keys, base_values, axis, per_ratio, entries, excluded_names, rows):
    """One row per measured tensor and event: engine crossing, its grid onset, the measured onset, the verdict."""
    crossing = {(c.tensor.key, c.threshold.value): c for c in crossings(
        stored, fmt, base_values, {axis: 1.0}, OVERFLOW_RATE, UNDERFLOW_RATE)}
    for t in stored:
        if t.key not in keys:
            continue
        for event, rate in RATES.items():
            found = crossing.get((t.key, event))
            row = {"setting": label, "tensor": f"{t.kind.value}:{t.name}:{t.regime.value}", "event": event,
                   "exponent": str(t.rms) if t.power == 1 else f"({t.rms})^2",
                   "crossing": found.size if found else None, "why": found.why if found else "does not move toward it"}
            measured = [(r, per_ratio[r][keys[t.key]][event]) for r in RATIOS if keys[t.key] in per_ratio[r]]
            if keys[t.key] not in entries:
                row["status"] = "skipped: not recorded by the executor (a graph input)"
            elif found is not None and found.size is None:
                row["status"] = f"skipped: {found.why}"
            elif t.key not in base_values:
                row["status"] = "skipped: not measured at the base"
            else:
                row["measured_onset"] = next((r for r, value in measured if value >= rate), None)
                at_base = getattr(fractions(fmt, base_values[t.key], t.power), event) >= rate
                row["predicted_onset"] = 1 if at_base else grid_onset(row["crossing"])
                p, m = row["predicted_onset"], row["measured_onset"]
                agree = p == m or (None not in (p, m) and abs(math.log2(p / m)) <= 1) or (
                    {p, m} & {None} and (p or m) == RATIOS[-1])
                if t.name in excluded_names:
                    row["status"] = f"excluded (readout law): {'agrees' if agree else 'disagrees'}"
                elif entries[keys[t.key]] < 10 / rate:
                    row["status"] = f"excluded ({entries[keys[t.key]]} entries): {'agrees' if agree else 'disagrees'}"
                else:
                    row["status"] = "agrees" if agree else "DISAGREES"
                row["fractions"] = measured
            rows.append(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="results/precision_range")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, null = [], []
    for setup, (build, base, base_depth, axis) in SETUPS.items():
        graph = build()
        d = derive(graph, init_independent_of=("depth",))
        excluded = readout(graph)
        for gauge_name, gauge in GAUGES.items():
            rules = parameterize(d, ADAM, gauge)
            stored, _ = stored_tensors(d, rules, ADAM)
            keys = measured_key(stored)
            unit = gauge_name == "unit"
            for seed in range(args.seeds):
                label = f"{setup}/{gauge_name}/seed{seed}"
                reference = {r: run(graph, d, rules, base, base_depth, point(axis, r), torch.float64, seed, unit)
                             for r in RATIOS}
                entries = {k: v.numel() for k, v in reference[1].items()}
                base_rms = {t.key: law_rms(reference[1][keys[t.key]], t.power) for t in stored
                            if t.key in keys and keys[t.key] in reference[1]}
                for fmt, dtype in {**NATIVE, FP32: torch.float32}.items():
                    per_ratio = {}
                    for r in RATIOS:
                        native = run(graph, d, rules, base, base_depth, point(axis, r), dtype, seed, unit)
                        native.update({k: v.to(dtype).double() for k, v in reference[r].items()
                                       if k[0] is Kind.SECOND_MOMENT})
                        per_ratio[r] = {k: events(reference[r][k], native[k], torch.finfo(dtype).tiny)
                                        for k in reference[r] if k in native}
                    if fmt is FP32:
                        null.append(max(v for m in per_ratio.values() for e in m.values() for v in e.values()))
                        continue
                    compare(f"{label}/{fmt.name}", fmt, stored, keys, base_rms, axis, per_ratio, entries, excluded,
                            rows)
                for fmt, dtype in FP8.items():
                    placed = fixed_scale(stored, fmt, 0.5, OVERFLOW_RATE, UNDERFLOW_RATE)
                    scale = {keys[k]: (base_rms[k] / placed[k]) ** t.power for t in stored
                             for k in (t.key,) if k in base_rms and k in placed}
                    per_ratio = {r: {k: cast_events(x / scale[k], dtype) for k, x in reference[r].items() if k in scale}
                                 for r in RATIOS}
                    compare(f"{label}/{fmt.name}-fixed-scale", fmt, stored, keys, placed, axis, per_ratio, entries,
                            excluded, rows)
                window = loss_scale(stored, FP16, base_rms, point(axis, 1), {axis: 1.0}, OVERFLOW_RATE, UNDERFLOW_RATE)
                s = math.sqrt(window.low * window.high) if window.low <= window.high else window.high
                per_ratio = {}
                for r in RATIOS:
                    native = run(graph, d, rules, base, base_depth, point(axis, r), torch.float16, seed, unit, s)
                    per_ratio[r] = {k: events(reference[r][k] * s, native[k], torch.finfo(torch.float16).tiny)
                                    for k in reference[r] if k in native and k[0] in (Kind.BACKWARD, Kind.GRADIENT)}
                scaled = [t for t in stored if t.loss_scaled]
                compare(f"{label}/fp16-loss-scale={s:.3g} (closes at {dict(window.closes)[axis]})", FP16, scaled,
                        keys, {t.key: base_rms[t.key] * s for t in scaled if t.key in base_rms}, axis, per_ratio,
                        entries, excluded, rows)
    (out / "rows.json").write_text(json.dumps({"rows": rows, "null": null}, indent=1))
    counts = {}
    for row in rows:
        status = row["status"].split(":")[0] if row["status"].startswith("skipped") else row["status"]
        if not status.startswith("skipped"):     # whether an onset occurred on either side within the sweep
            status += " (event)" if {row["predicted_onset"], row["measured_onset"]} != {None} else " (no event)"
        counts[status] = counts.get(status, 0) + 1
    disagree = [row for row in rows if row["status"] == "DISAGREES"]
    lines = [f"{'setting':58} {'tensor':34} {'event':9} {'crossing':>9} {'pred':>4} {'meas':>4} status"]
    for row in rows:
        cross = "-" if row["crossing"] is None else f"{row['crossing']:.3g}"
        lines.append(f"{row['setting']:58} {row['tensor']:34} {row['event']:9} {cross:>9} "
                     f"{str(row.get('predicted_onset', '-')):>4} {str(row.get('measured_onset', '-')):>4} "
                     f"{row['status']}")
    lines.append(f"rows by status: {dict(sorted(counts.items()))}; fp32 null max event fraction: {max(null):g}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print(lines[-1])
    for row in disagree:
        print("DISAGREES", row["setting"], row["tensor"], row["event"], row["crossing"], row["fractions"])
    assert max(null) == 0, "fp32 null shows events"
    assert not disagree, f"{len(disagree)} onsets outside one grid step"


if __name__ == "__main__":
    main()
