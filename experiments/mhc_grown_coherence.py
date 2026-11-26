"""Measure cross-layer coherence of trained mHC gate changes (validation only)."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.frontier_check import text
from experiments.frontier_mhc_depth import rendered_predictions
from experiments.frontier_transfer import engine, require_finite_parameters, train
from experiments.models.deepseek import HyperConnection, Sublayer

DEFAULT_WIDTH = 64
DEFAULT_EXPERTS = 4
DEFAULT_BATCH = 8
DEFAULT_LOG2_LR = -6
DEFAULT_NULL_DRAWS = 1000


def gate_parameters(hc: HyperConnection) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().clone() for name, parameter in hc.named_parameters()}


def reset_gate_parameters(hc: HyperConnection, state: dict[str, torch.Tensor]) -> None:
    current = dict(hc.named_parameters())
    if set(current) != set(state):
        raise ValueError(f"HyperConnection parameter mismatch: current={sorted(current)}, saved={sorted(state)}")
    with torch.no_grad():
        for name, parameter in current.items():
            parameter.copy_(state[name])


def kappa(parts: list[torch.Tensor]) -> float:
    if not parts:
        raise ValueError("kappa requires at least one part")
    denominator = sum(part.double().square().sum() for part in parts)
    if denominator == 0:
        raise ValueError("kappa is undefined when every part is zero")
    return ((torch.stack(parts).sum(0).double().square().sum() / denominator).item())


def sign_null(parts: list[torch.Tensor], draws: int, seed: int) -> dict[str, float]:
    gen = torch.Generator(device=parts[0].device).manual_seed(seed)
    values = []
    for _ in range(draws):
        signs = torch.randint(0, 2, (len(parts),), generator=gen, device=parts[0].device) * 2 - 1
        values.append(kappa([part * sign for part, sign in zip(parts, signs)]))
    q = np.quantile(values, [0.025, 0.975])
    return {"mean": float(np.mean(values)), "q025": float(q[0]), "q975": float(q[1])}


def part_statistics(parts: list[torch.Tensor], draws: int, seed: int) -> dict:
    norms = [part.double().square().sum().sqrt().item() for part in parts]
    denom = sum(value * value for value in norms)
    ceiling = (sum(norms) ** 2 / denom) if denom else float("nan")
    return {"kappa": kappa(parts), "null": sign_null(parts, draws, seed),
            "log2_equal_direction_ceiling": math.log2(ceiling),
            "positive_control": kappa([parts[0]] * len(parts))}


def _forward(net, probe):
    captured = {}
    handle = net.collapse.register_forward_pre_hook(lambda _m, args: captured.update(stream=args[0].detach()))
    with torch.no_grad():
        logits = net(probe).detach()
    handle.remove()
    return captured["stream"], logits


def _gate_maps(subs, inputs, baseline):
    maps = {key: [] for key in ("dA", "dC", "dB")}
    for sub, X, initial in zip(subs, inputs, baseline):
        trained = gate_parameters(sub.hc)
        with torch.no_grad():
            current = sub.hc(X)
            reset_gate_parameters(sub.hc, initial)
            original = sub.hc(X)
            reset_gate_parameters(sub.hc, trained)
        for key, now, before in zip(maps, current, original):
            maps[key].append(now - before)
    return maps


def measure(net, probe, baseline, draws: int, seed: int) -> dict:
    subs = [module for module in net.modules() if isinstance(module, Sublayer)]
    inputs = [None] * len(subs)
    handles = [sub.register_forward_pre_hook(lambda _m, args, i=i: inputs.__setitem__(i, args[0].detach()))
               for i, sub in enumerate(subs)]
    stream, logits = _forward(net, probe)
    for handle in handles:
        handle.remove()
    maps = _gate_maps(subs, inputs, baseline)
    stream_parts, logit_parts = [], []
    for sub, initial in zip(subs, baseline):
        trained = gate_parameters(sub.hc)
        reset_gate_parameters(sub.hc, initial)
        ablated_stream, ablated_logits = _forward(net, probe)
        reset_gate_parameters(sub.hc, trained)
        stream_parts.append(stream - ablated_stream)
        logit_parts.append(logits - ablated_logits)
    trained_states = [gate_parameters(sub.hc) for sub in subs]
    for sub, initial in zip(subs, baseline):
        reset_gate_parameters(sub.hc, initial)
    all_stream, all_logits = _forward(net, probe)
    for sub, state in zip(subs, trained_states):
        reset_gate_parameters(sub.hc, state)

    def effects(parts, joint):
        total = torch.stack(parts).sum(0)
        denominator = joint.double().square().sum().sqrt().item()
        linearity = ((joint - total).double().square().sum().sqrt().item() / denominator
                     if denominator else float("nan"))
        return {**part_statistics(parts, draws, seed), "joint_rms": joint.double().square().mean().sqrt().item(),
                "linearity_ratio": linearity}

    result = {name: part_statistics(parts, draws, seed) for name, parts in maps.items()}
    result["stream"] = effects(stream_parts, stream - all_stream)
    result["logits"] = effects(logit_parts, logits - all_logits)
    return result


def random_perturbation_control(trained_net, trained_baseline, probe, draws, seed):
    control = copy.deepcopy(trained_net)
    subs = [module for module in control.modules() if isinstance(module, Sublayer)]
    trained_subs = [module for module in trained_net.modules() if isinstance(module, Sublayer)]
    counts = (len(subs), len(trained_subs), len(trained_baseline))
    if len(set(counts)) != 1:
        raise ValueError(f"HyperConnection count mismatch: control={counts[0]}, trained={counts[1]}, saved={counts[2]}")
    generators = {}
    with torch.no_grad():
        for sub, trained_sub, initial in zip(subs, trained_subs, trained_baseline):
            reset_gate_parameters(sub.hc, initial)
            trained = dict(trained_sub.hc.named_parameters())
            if set(trained) != set(initial):
                raise ValueError("trained and initial HyperConnection parameters differ")
            for name, parameter in sub.hc.named_parameters():
                change = trained[name].detach() - initial[name]
                device = parameter.device
                if device not in generators:
                    generators[device] = torch.Generator(device=device).manual_seed(9000 + seed)
                gen = generators[device]
                noise = torch.randn(parameter.shape, generator=gen, device=parameter.device, dtype=parameter.dtype)
                noise_norm = noise.double().square().mean().sqrt()
                change_norm = change.double().square().mean().sqrt()
                if noise_norm == 0:
                    raise RuntimeError(f"random perturbation for {name} has zero norm")
                noise *= change_norm.to(noise) / noise_norm.to(noise)
                parameter.add_(noise)
    return measure(control, probe, trained_baseline, draws, seed + 10000)


CONFIG_FIELDS = ("model", "arm", "width", "experts", "batch", "sequence_length", "steps", "log2_lr", "null_draws")
ROW_FIELDS = (*CONFIG_FIELDS, "depth", "seed")


def _key(row):
    missing = [name for name in ROW_FIELDS if name not in row]
    if missing:
        raise ValueError(f"incomplete mHC coherence record missing: {', '.join(missing)}")
    return tuple(row[name] for name in ROW_FIELDS)


def load(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def require_finite_measurements(value, path="measurement"):
    if isinstance(value, dict):
        for name, child in value.items():
            require_finite_measurements(child, f"{path}.{name}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            require_finite_measurements(child, f"{path}[{index}]")
    elif isinstance(value, (float, int)) and not math.isfinite(value):
        raise RuntimeError(f"non-finite {path}: {value}")


def kappa_slopes(rows, statistic, source="trained", field="kappa"):
    """Per-seed log-log slopes used by both the report and release criteria."""
    slopes = []
    for seed in sorted({row["seed"] for row in rows}):
        per = sorted((row["sublayers"], row[source][statistic][field])
                     for row in rows if row["seed"] == seed)
        if len(per) >= 2 and all(value > 0 for _, value in per):
            slopes.append(float(np.polyfit(np.log2([x for x, _ in per]),
                                           np.log2([y for _, y in per]), 1)[0]))
    return slopes


def report(rows, rules_by_model):
    for row in rows:
        _key(row)
    missing = sorted({row["model"] for row in rows} - rules_by_model.keys())
    if missing:
        raise ValueError(f"results contain models not requested by --models: {', '.join(missing)}")
    configurations = sorted({tuple(row[name] for name in CONFIG_FIELDS) for row in rows})
    for configuration in configurations:
        selected = [row for row in rows if tuple(row[name] for name in CONFIG_FIELDS) == configuration]
        settings = dict(zip(CONFIG_FIELDS, configuration))
        model = settings["model"]
        predictions = rendered_predictions(rules_by_model[model])
        print(f"\n{model} rendered gate lr depth exponents: alpha_res={predictions['d_a_res'][0]:+.3g}, "
              f"base_res={predictions['d_base_res'][0]:+.3g}, hc.fn={predictions['hc_fn'][0]:+.3g}")
        print("== " + ", ".join(f"{name}={settings[name]}" for name in CONFIG_FIELDS if name != "model") + " ==")
        for statistic in ("dA", "dC", "dB", "stream", "logits"):
            pieces = []
            for depth in sorted({row["depth"] for row in selected}):
                at_depth = [row for row in selected if row["depth"] == depth]
                values = [row["trained"][statistic]["kappa"] for row in at_depth]
                null = [row["trained"][statistic]["null"] for row in at_depth]
                random = [row["random_control"][statistic]["kappa"] for row in at_depth]
                pieces.append(f"L={depth}: {np.mean(values):.3g} +- {np.std(values):.3g}, null "
                              f"{np.mean([x['mean'] for x in null]):.3g} "
                              f"[{np.mean([x['q025'] for x in null]):.3g}, "
                              f"{np.mean([x['q975'] for x in null]):.3g}], random {np.mean(random):.3g}")

            slopes = kappa_slopes(selected, statistic)
            slope_text = "n/a" if not slopes else f"{np.mean(slopes):+.3g} +- {np.std(slopes):.3g} ({slopes})"
            random_slopes = kappa_slopes(selected, statistic, "random_control")
            random_slope = "n/a" if not random_slopes else f"{np.mean(random_slopes):+.3g} +- {np.std(random_slopes):.3g}"
            null_slopes = []
            for seed in sorted({row["seed"] for row in selected}):
                per = sorted((row["sublayers"], row["trained"][statistic]["null"]["mean"])
                             for row in selected if row["seed"] == seed)
                if len(per) >= 2 and all(value > 0 for _, value in per):
                    null_slopes.append(float(np.polyfit(np.log2([x for x, _ in per]),
                                                        np.log2([y for _, y in per]), 1)[0]))
            null_slope = "n/a" if not null_slopes else f"{np.mean(null_slopes):+.3g} +- {np.std(null_slopes):.3g}"
            positives = [row["trained"][statistic]["positive_control"] for row in selected]
            ceilings = [row["trained"][statistic]["log2_equal_direction_ceiling"] for row in selected]
            linearity = [row["trained"][statistic].get("linearity_ratio") for row in selected]
            extra = f"; ceiling log2 {np.mean(ceilings):.3g}"
            if all(value is not None for value in linearity):
                extra += f"; linearity {np.mean(linearity):.3g}"
            print(f"{statistic}: {'; '.join(pieces)}; slope {slope_text}; null slope {null_slope}; "
                  f"random slope {random_slope}; "
                  f"positive {np.mean(positives):.3g}{extra}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="deepseek_v4", help="comma-separated deepseek_v4,deepseek_v41")
    parser.add_argument("--arms", default="engine,published")
    parser.add_argument("--depths", default="1,2,4,8")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=DEFAULT_LOG2_LR, help="base-2 logarithm of learning rate")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--experts", type=int, default=DEFAULT_EXPERTS)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--sequence-length", type=int, default=None,
                        help="override the replica sequence length (primarily for smoke runs)")
    parser.add_argument("--null-draws", type=int, default=DEFAULT_NULL_DRAWS)
    parser.add_argument("--out", required=True)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    models, arms = args.models.split(","), args.arms.split(",")
    depths = [int(value) for value in args.depths.split(",")]
    seeds = [int(value) for value in args.seeds.split(",")]
    rows = load(args.out)
    done = {_key(row) for row in rows}
    rules_by_model = {}
    for model in models:
        traced, rules = engine(model)
        rules_by_model[model] = rules
        if args.report:
            continue
        from experiments.models.frontier import REPLICAS
        data = text(REPLICAS[model].seq)
        if args.sequence_length is not None:
            data.seq = args.sequence_length
        (probe,), _ = next(data.eval_batches("val", size=args.batch))
        for arm in arms:
            for depth in depths:
                sizes = {"width": args.width, "depth": depth, "experts": args.experts}
                for seed in seeds:
                    sequence_length = data.seq
                    identity_row = {"model": model, "arm": arm, "depth": depth, "seed": seed,
                                    "steps": args.steps, "log2_lr": args.lr, "width": args.width,
                                    "experts": args.experts, "batch": args.batch,
                                    "sequence_length": sequence_length, "null_draws": args.null_draws}
                    identity = _key(identity_row)
                    if identity in done:
                        continue
                    from experiments.frontier_transfer import build
                    # --lr states no build: the base lr is its value at the trace base
                    initial, _, _ = build(model, arm, sizes, seed, 2.0 ** args.lr, traced, rules, traced.bases)
                    baseline = [gate_parameters(module.hc) for module in initial.modules()
                                if isinstance(module, Sublayer)]
                    del initial
                    net, loss = train(model, arm, sizes, 2.0 ** args.lr, seed, args.steps, args.batch,
                                      data, traced, rules, traced.bases)
                    if not math.isfinite(loss):
                        raise RuntimeError(f"non-finite training loss for {model}/{arm}, depth={depth}, seed={seed}: {loss}")
                    require_finite_parameters(net, f"for {model}/{arm}, depth={depth}, seed={seed}")
                    trained = measure(net, probe, baseline, args.null_draws, seed)
                    control = random_perturbation_control(net, baseline, probe, args.null_draws, seed)
                    row = {**identity_row, "sublayers": len(baseline), "train_loss": loss,
                           "trained": trained, "random_control": control}
                    require_finite_measurements(row)
                    with open(args.out, "a", encoding="utf-8") as destination:
                        destination.write(json.dumps(row, allow_nan=False) + "\n")
                    rows.append(row)
                    done.add(identity)
                    del net
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
    if args.report:
        report(rows, rules_by_model)


if __name__ == "__main__":
    main()
