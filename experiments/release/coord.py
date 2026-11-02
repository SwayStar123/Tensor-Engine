"""Stage 0.4 coordinate check on random token batches."""

import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from tensor_engine.validate import DEFAULT_RATIOS

from .arms import build, engine_conformance
from .config import RunConfig


TOLERANCE = 0.4    # PROTOCOL 1a.1: the engine arm's module_conformance slopes
CONFORMANCE_SEEDS = 49    # PROTOCOL 1a.1 (2026-10-31): each model's parameter checks meet FAMILY_WISE_MISS at it
FAMILY_WISE_MISS = 0.05   # bound on P(any null parameter check misses) per model's run, `conformance_failures`
DEPTH_RATIOS = (2, 4, 8)  # every other axis at module_conformance's DEFAULT_RATIOS


def miss(nu, k, deviation=0.0):
    """Probability that a parameter check whose per-seed mean square is chi^2_nu misses by more than TOLERANCE at k
    seeds: the slope error over three sizes each twice the last is deviation + log(M_4 / M_1) / (4 ln 2) with
    M ~ chi^2_(k nu) / (k nu), an F ratio."""
    low, high = (math.exp(4 * math.log(2) * (bound - deviation)) for bound in (-TOLERANCE, TOLERANCE))
    return stats.f.cdf(low, k * nu, k * nu) + stats.f.sf(high, k * nu, k * nu)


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
        8,
        8 * 128 * args.steps,
        8,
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
        {"batch_seqs": 8, "tokens": 8 * 128 * args.steps},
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
    """Engine-arm checks missing the measured slope by more than TOLERANCE, the error that stopped the measurement (its
    type and message), or too few CONFORMANCE_SEEDS for the parameter checks measured: Boole's bound on a null miss
    among them, each bounded by chi^2_1 per seed (`miss`), above FAMILY_WISE_MISS; PROTOCOL 1a.1 gates all three."""
    cfg = _config(args, args.arch, "engine", widths[0], 1, widths)
    if any(tuple(r) != (r[0], 2 * r[0], 4 * r[0]) for r in (DEPTH_RATIOS, DEFAULT_RATIOS)):
        return ["the seed bound (`miss`) reads three sizes each twice the last"]
    try:
        # float64: the engine's claims are exact-arithmetic ones; mHC's cancelled parts sit at float32's floor (1a.1)
        checks = engine_conformance(
            cfg, ratios={"depth": DEPTH_RATIOS}, seeds=CONFORMANCE_SEEDS, steps=1, device=args.device, dtype=torch.float64
        )
    except Exception as error:  # broad on purpose: any measurement error fails the gate with its cause
        return [f"{type(error).__name__}: {error}"]
    params = sum(check.quantity == "param" for axis_checks in checks.values() for check in axis_checks)
    bound = params * miss(1, CONFORMANCE_SEEDS)
    seeds = ([] if bound <= FAMILY_WISE_MISS else
             [f"{params} parameter checks at {CONFORMANCE_SEEDS} seeds: a null miss among them has probability up to "
              f"{bound:.3f} > {FAMILY_WISE_MISS} (raise CONFORMANCE_SEEDS)"])
    return seeds + [
        f"{axis}: {check}"
        for axis, axis_checks in checks.items()
        for check in axis_checks
        if check.exceeds(TOLERANCE)
    ]


def _measure(model, tokens):
    values = {}
    handles = []
    stacks = (
        model.blocks if hasattr(model, "blocks") else list(model.enc) + list(model.dec)
    )
    for index, block in enumerate(stacks):
        handles.append(
            block.register_forward_hook(
                lambda _m, _i, output, key=f"block_{index}": values.__setitem__(
                    key, float(output.detach().square().mean().sqrt())
                )
            )
        )
    norm = model.norm
    handles.append(
        norm.register_forward_pre_hook(
            lambda _m, inputs: values.__setitem__(
                "final_residual", float(inputs[0].detach().square().mean().sqrt())
            )
        )
    )
    logits = model(tokens)
    values["logits"] = float(logits.detach().square().mean().sqrt())
    for handle in handles:
        handle.remove()
    return values, logits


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
    collected = {arm: {} for arm in ("sp", "mup", "engine")}
    for arm in collected:
        for width in widths:
            samples = []
            for seed in range(1, args.seeds + 1):
                args.log2_lr = -8 if arm == "engine" else -10
                cfg = _config(args, args.arch, arm, width, seed, widths)
                model, groups, _ = build(cfg)
                model.to(args.device)
                optimizer = torch.optim.AdamW(groups)
                generator = torch.Generator(device=args.device).manual_seed(seed)
                tokens = torch.randint(
                    0, cfg.vocab, (8, cfg.seq), generator=generator, device=args.device
                )
                initial, _ = _measure(model, tokens)
                for _ in range(args.steps):
                    optimizer.zero_grad(set_to_none=True)
                    _, logits = _measure(model, tokens)
                    F.cross_entropy(logits.flatten(0, 1), tokens.flatten()).backward()
                    optimizer.step()
                final, _ = _measure(model, tokens)
                samples.append(
                    {f"init_{key}": value for key, value in initial.items()}
                    | {f"trained_{key}": value for key, value in final.items()}
                )
            collected[arm][width] = {
                key: float(np.mean([sample[key] for sample in samples]))
                for key in samples[0]
            }
    failed = False
    criteria = []
    failures = conformance_failures(args, widths)
    for failure in failures:
        print(f"conformance FAIL {failure}")
    x = np.log2(widths)
    for arm, by_width in collected.items():
        print(arm)
        for key in next(iter(by_width.values())):
            slope = float(
                np.polyfit(x, np.log2([by_width[width][key] for width in widths]), 1)[0]
            )
            meets = (
                abs(slope) <= 0.15
                if arm in {"mup", "engine"}
                else key != "trained_logits" or slope >= 0.3
            )
            failed |= not meets
            threshold = 0.15 if arm in {"mup", "engine"} else 0.3
            when, tensor = key.split("_", 1)
            criteria.append(
                {
                    "arm": arm,
                    "tensor": tensor,
                    "when": when,
                    "slope": slope,
                    "threshold": threshold,
                    "passed": meets,
                }
            )
            print(f"  {key}: slope={slope:+.4f} {'PASS' if meets else 'FAIL'}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "arch": args.arch,
                "widths": widths,
                "criteria": criteria,
                "conformance_failures": failures,
                "passed": not failed and not failures,
            },
            indent=2,
        )
        + "\n"
    )
    return int(failed or bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
