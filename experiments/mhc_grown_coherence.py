"""Measure cross-layer coherence of trained mHC gate changes (validation only)."""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import torch

from experiments.frontier_check import DEVICE, text
from experiments.frontier_mhc_depth import rendered_predictions
from experiments.frontier_transfer import engine, train
from experiments.models.deepseek import HyperConnection, Sublayer

def gate_parameters(hc: HyperConnection) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().clone() for name, parameter in hc.named_parameters()}


def reset_gate_parameters(hc: HyperConnection, state: dict[str, torch.Tensor]) -> None:
    """Restore every trainable map parameter of one HyperConnection."""
    current = dict(hc.named_parameters())
    if set(current) != set(state):
        raise ValueError(f"HyperConnection parameter mismatch: current={sorted(current)}, saved={sorted(state)}")
    with torch.no_grad():
        for name, parameter in current.items():
            parameter.copy_(state[name])


def kappa(parts: list[torch.Tensor]) -> float:
    """Squared norm of the sum divided by the sum of squared norms."""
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


def random_perturbation_control(model, arm, sizes, seed, lr, traced, rules, trained_baseline, trained_net,
                                probe, draws):
    from experiments.frontier_transfer import build
    control, _, _ = build(model, arm, sizes, seed, lr, traced, rules)
    subs = [module for module in control.modules() if isinstance(module, Sublayer)]
    trained_subs = [module for module in trained_net.modules() if isinstance(module, Sublayer)]
    baseline = [gate_parameters(sub.hc) for sub in subs]
    gen = torch.Generator(device=DEVICE).manual_seed(9000 + seed)
    with torch.no_grad():
        for sub, trained_sub, initial in zip(subs, trained_subs, trained_baseline):
            for name, parameter in sub.hc.named_parameters():
                change = dict(trained_sub.hc.named_parameters())[name].detach() - initial[name]
                noise = torch.randn(parameter.shape, generator=gen, device=parameter.device, dtype=parameter.dtype)
                noise *= change.double().square().mean().sqrt().to(noise) / noise.double().square().mean().sqrt().to(noise)
                parameter.add_(noise)
    return measure(control, probe, baseline, draws, seed + 10000)


def _key(row):
    return tuple(row[name] for name in ("model", "arm", "depth", "seed", "steps", "log2_lr"))


def load(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def report(rows, rules_by_model):
    for model in sorted({row["model"] for row in rows}):
        predictions = rendered_predictions(rules_by_model[model])
        print(f"\n{model} rendered gate lr depth exponents: alpha_res={predictions['d_a_res'][0]:+.3g}, "
              f"base_res={predictions['d_base_res'][0]:+.3g}, hc.fn={predictions['hc_fn'][0]:+.3g}")
        for arm in sorted({row["arm"] for row in rows if row["model"] == model}):
            selected = [row for row in rows if row["model"] == model and row["arm"] == arm]
            print(f"== {arm} ==")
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

                def fitted(source, field):
                    slopes = []
                    for seed in sorted({row["seed"] for row in selected}):
                        per = sorted((row["sublayers"], row[source][statistic][field])
                                     for row in selected if row["seed"] == seed)
                        if len(per) >= 2 and all(value > 0 for _, value in per):
                            slopes.append(float(np.polyfit(np.log2([x for x, _ in per]),
                                                           np.log2([y for _, y in per]), 1)[0]))
                    return slopes

                slopes = fitted("trained", "kappa")
                slope_text = "n/a" if not slopes else f"{np.mean(slopes):+.3g} +- {np.std(slopes):.3g} ({slopes})"
                random_slopes = fitted("random_control", "kappa")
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
    parser.add_argument("--lr", type=float, default=-6, help="base-2 logarithm of learning rate")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=None,
                        help="override the replica sequence length (primarily for smoke runs)")
    parser.add_argument("--null-draws", type=int, default=1000)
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
                    identity = (model, arm, depth, seed, args.steps, args.lr)
                    if identity in done:
                        continue
                    from experiments.frontier_transfer import build
                    initial, _, _ = build(model, arm, sizes, seed, 2.0 ** args.lr, traced, rules)
                    baseline = [gate_parameters(module.hc) for module in initial.modules()
                                if isinstance(module, Sublayer)]
                    del initial
                    net, loss = train(model, arm, sizes, 2.0 ** args.lr, seed, args.steps, args.batch,
                                      data, traced, rules)
                    trained = measure(net, probe, baseline, args.null_draws, seed)
                    control = random_perturbation_control(model, arm, sizes, seed, 2.0 ** args.lr, traced, rules,
                                                          baseline, net, probe, args.null_draws)
                    row = {"model": model, "arm": arm, "depth": depth, "sublayers": len(baseline), "seed": seed,
                           "steps": args.steps, "log2_lr": args.lr, "width": args.width, "experts": args.experts,
                           "batch": args.batch, "train_loss": loss, "trained": trained, "random_control": control}
                    with open(args.out, "a", encoding="utf-8") as destination:
                        destination.write(json.dumps(row) + "\n")
                    rows.append(row)
                    done.add(identity)
                    del net
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
    if args.report:
        report(rows, rules_by_model)


if __name__ == "__main__":
    main()
