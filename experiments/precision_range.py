"""Validate the range rule (`tensor_engine.precision.range`) on executed models (validation, not an engine input).

For mlp (width sweep) and a pre-norm residual MLP stack (depth sweep), each under the muP and unit gauges, one
forward/backward runs in float64 (the reference values) and natively in fp16 / bf16 / fp32 (fp32: the null). Per
stored tensor, the float64 RMS at the base shape is the caller's base value; the derived exponent then predicts the
event fractions and crossing ratios at every shape, which are compared with the events measured in the native run:
overflow = a finite reference entry stored as inf, subnormal = a nonzero reference entry stored below the smallest
normal, flush = a nonzero reference entry stored as zero. Two scaled settings are checked the same way: fp8
(E4M3 / E5M2) casts of the reference tensors under a per-tensor scale fixed at the base (centred in its window), and an
fp16 run whose loss is scaled by the global loss-scale window's geometric centre at the base. Adam's v is checked as
the cast of the squared reference gradient (its steady state, v ~ E[g^2]).

The entry law is applied to the nonzero entries (a ReLU's exact zeros are representable).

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
from tensor_engine.precision.quantity import Quantity
from tensor_engine.precision.range import Kind, crossings, fixed_scale, fractions, loss_scale, stored_tensors
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel, Shape, loss_fn

OVERFLOW_RATE, UNDERFLOW_RATE = 1e-4, 1e-2
BATCH, SEQ = 8, 8
DTYPES = {FP16: torch.float16, BF16: torch.bfloat16, FP32: torch.float32}
FP8 = {E4M3: torch.float8_e4m3fn, E5M2: torch.float8_e5m2}
SETUPS = {
    "stack/depth": (prenorm_mlp_stack, {"in": 32, "d_model": 64, "d_ff": 64, "out": 32}, {"stream": 2}, "depth",
                    [1, 2, 4, 8, 16, 32]),
    "mlp/width": (lambda: mlp(2), {"in": 32, "hidden": 64, "out": 32}, {}, "width", [1, 2, 4, 8, 16, 32]),
}
GAUGES = {"mup": MultiplierFree(), "unit": UnitInit()}


def point(axis: str, ratio: float) -> dict[str, float]:
    return {"width": 1.0, "depth": 1.0, axis: float(ratio)}


def run(graph, d, rules, base, base_depth, ratios, dtype, seed, unit, loss_scale_value=1.0):
    """Stored tensors of one forward/backward at ``dtype``: key -> list of per-layer tensors."""
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(base, ratios, base_depth), unit=unit).double()
    model = model.to(dtype)
    gen = torch.Generator().manual_seed(1000 + seed)
    first = next(t for t in graph.tensors.values() if t.producer is None)
    vocab_or_features = base[first.dims[0].name]
    targets = torch.randint(0, base[graph.loss_inputs[0].dims[-1].name], (BATCH, SEQ), generator=gen)
    if first.encoding == "dense":
        inputs = {first.name: torch.randn(BATCH, SEQ, vocab_or_features, generator=gen, dtype=torch.float64).to(dtype)}
        logits, recorded = model(None, record=True, retain_grad=True, inputs=inputs)
    else:
        tokens = torch.randint(0, vocab_or_features, (BATCH, SEQ), generator=gen)
        logits, recorded = model(tokens, record=True, retain_grad=True)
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
            out.setdefault((Kind.SECOND_MOMENT, name), []).append(p.grad.double() ** 2)
    return {key: torch.cat([v.double().flatten() for v in values]) for key, values in out.items() if values}


def rms(x: torch.Tensor) -> float:
    nonzero = x[x != 0]
    return nonzero.pow(2).mean().sqrt().item() if nonzero.numel() else 0.0


def events(reference: torch.Tensor, stored: torch.Tensor, tiny: float) -> dict[str, float]:
    """Events of a native run, over the nonzero reference entries."""
    s = stored[reference != 0]
    return {"overflow": (torch.isinf(s) | torch.isnan(s)).double().mean().item(),
            "subnormal": (s.abs() < tiny).double().mean().item(),
            "flush": (s == 0).double().mean().item()}


def cast_events(x: torch.Tensor, dtype) -> dict[str, float]:
    """Events of a cast, over the nonzero entries; overflow = differs from the same rounding two binades lower
    (|x| >= 1), which also catches E4M3's saturation."""
    x = x[x != 0]
    cast = x.to(dtype).double()
    ideal = (x / 4).to(dtype).double() * 4
    return {"overflow": ((x.abs() >= 1) & (cast != ideal)).double().mean().item(),
            "subnormal": (cast.abs() < torch.finfo(dtype).tiny).double().mean().item(),
            "flush": (cast == 0).double().mean().item()}


def predicted(fmt, t, base_rms, axis, ratio):
    """Event fractions at ``ratio`` from the law variable's base RMS and derived exponent."""
    f = fractions(fmt, Quantity(t.rms, base_rms).at(point(axis, ratio)), t.power)
    return {"overflow": f.overflow, "subnormal": f.subnormal, "flush": f.flush}


def onset(series, rate):
    """First ratio at which the fraction reaches ``rate`` (None: never in the sweep)."""
    return next((ratio for ratio, value in series if value >= rate), None)


def compare(label, fmt, stored, base_values, axis, ratios, per_ratio, rows):
    """Measured vs predicted event fractions and onsets per stored tensor, with the engine's crossing ratio."""
    crossing = {(c.tensor.key, c.threshold.value): c.size
                for c in crossings(stored, fmt, base_values, {axis: 1.0}, OVERFLOW_RATE, UNDERFLOW_RATE)}
    for t in stored:
        if t.key not in base_values or isinstance(t.rms, Undetermined):
            continue
        law_base = base_values[t.key]
        for event, rate in (("overflow", OVERFLOW_RATE), ("subnormal", UNDERFLOW_RATE), ("flush", UNDERFLOW_RATE)):
            measured = [(r, per_ratio[r][t.key][event]) for r in ratios if t.key in per_ratio[r]]
            expected = [(r, predicted(fmt, t, law_base, axis, r)[event]) for r in ratios]
            if not measured or not any(v >= rate for _, v in measured + expected):
                continue
            rows.append({"setting": label, "tensor": f"{t.kind.value}:{t.name}", "exponent": str(t.rms * t.power),
                         "event": event, "crossing": crossing.get((t.key, event)),
                         "predicted_onset": onset(expected, rate),
                         "measured_onset": onset(measured, rate),
                         "fractions": [(r, m, e) for (r, m), (_, e) in zip(measured, expected)]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="results/precision_range")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, null = [], []
    for setup, (build, base, base_depth, axis, ratios) in SETUPS.items():
        graph = build()
        d = derive(graph, init_independent_of=("depth",))
        for gauge_name, gauge in GAUGES.items():
            rules = parameterize(d, ADAM, gauge)
            stored, _ = stored_tensors(d, rules, ADAM)
            unit = gauge_name == "unit"
            for seed in range(args.seeds):
                reference = {r: run(graph, d, rules, base, base_depth, point(axis, r), torch.float64, seed, unit)
                             for r in ratios}
                # the law variable's base RMS (v: the gradient's), measured on the base model as a user would
                law = {t.key: (Kind.GRADIENT, t.name) if t.kind is Kind.SECOND_MOMENT else t.key for t in stored}
                base_rms = {t.key: rms(reference[1][law[t.key]]) for t in stored if t.key in reference[1]}
                label = f"{setup}/{gauge_name}/seed{seed}"
                for fmt, dtype in DTYPES.items():
                    per_ratio = {}
                    for r in ratios:
                        native = run(graph, d, rules, base, base_depth, point(axis, r), dtype, seed, unit)
                        native.update({k: v.to(dtype).double() for k, v in reference[r].items()
                                       if k[0] is Kind.SECOND_MOMENT})
                        per_ratio[r] = {k: events(reference[r][k], native[k], torch.finfo(dtype).tiny)
                                        for k in reference[r] if k in native}
                    if fmt is FP32:
                        null.append({"setting": label, "max_event_fraction": max(
                            v for m in per_ratio.values() for e in m.values() for v in e.values())})
                        continue
                    compare(f"{label}/{fmt.name}", fmt, stored, base_rms, axis, ratios, per_ratio, rows)
                for fmt, dtype in FP8.items():
                    placed = fixed_scale(stored, fmt, 0.5, OVERFLOW_RATE, UNDERFLOW_RATE)
                    scale = {k: base_rms[k] / placed[k] for k in base_rms if k in placed}
                    per_ratio = {r: {k: cast_events(x / scale[k] ** (2 if k[0] is Kind.SECOND_MOMENT else 1), dtype)
                                     for k, x in reference[r].items() if k in scale}
                                 for r in ratios}
                    compare(f"{label}/{fmt.name}-fixed-scale", fmt, stored, placed, axis, ratios, per_ratio, rows)
                window = loss_scale(stored, FP16, base_rms, point(axis, 1), {axis: 1.0}, OVERFLOW_RATE, UNDERFLOW_RATE)
                s = math.sqrt(window.low * window.high) if window.low <= window.high else window.high
                per_ratio = {}
                for r in ratios:
                    native = run(graph, d, rules, base, base_depth, point(axis, r), torch.float16, seed, unit, s)
                    per_ratio[r] = {k: events(reference[r][k] * s, native[k], torch.finfo(torch.float16).tiny)
                                    for k in reference[r] if k in native and k[0] in (Kind.BACKWARD, Kind.GRADIENT)}
                scaled_base = {k: v * s for k, v in base_rms.items() if k[0] in (Kind.BACKWARD, Kind.GRADIENT)}
                compare(f"{label}/fp16-loss-scale={s:.3g}(closes at {dict(window.closes)[axis]})", FP16,
                        [t for t in stored if t.loss_scaled], scaled_base, axis, ratios, per_ratio, rows)
    (out / "rows.json").write_text(json.dumps({"rows": rows, "null": null}, indent=1))
    lines = [f"{'setting':60} {'tensor':28} {'exponent':14} {'event':9} {'crossing':>9} {'pred':>5} {'meas':>5}"]
    for row in rows:
        cross = "-" if row["crossing"] is None else f"{row['crossing']:.3g}"
        lines.append(f"{row['setting']:60} {row['tensor']:28} {row['exponent']:14} {row['event']:9} {cross:>9} "
                     f"{str(row['predicted_onset']):>5} {str(row['measured_onset']):>5}")
    agree = sum(row["predicted_onset"] == row["measured_onset"] for row in rows)
    near = sum(None not in (row["predicted_onset"], row["measured_onset"])
               and abs(math.log2(row["predicted_onset"] / row["measured_onset"])) <= 1 for row in rows)
    lines.append(f"onsets agreeing on the grid: {agree}/{len(rows)}, within one grid step: {near}/{len(rows)}; "
                 f"fp32 null max event fraction: {max(n['max_event_fraction'] for n in null):g}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
