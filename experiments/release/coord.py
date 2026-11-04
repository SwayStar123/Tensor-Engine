"""Stage 0.4 coordinate check on random token batches."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from tensor_engine.validate import UnsupportedMeasurementError, off

from .arms import build, engine_conformance
from .config import RunConfig


# PROTOCOL 1a.1's 0.4, `validate.off`'s finite-size allowance: how far the engine arm's slopes at widths 128-1024 may
# sit from the exponent, subleading 1/sqrt(n) terms bending the fit.
FINITE_SIZE = 0.4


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
    """(engine-arm checks failing `off` at FINITE_SIZE, the reason the engine could not measure the model or None);
    PROTOCOL 1a.1 gates the former and reports the latter."""
    cfg = _config(args, args.arch, "engine", widths[0], 1, widths)
    try:
        checks = engine_conformance(
            cfg, ratios=(1, 2, 4), seeds=args.seeds, steps=1, device=args.device
        )
    except (UnsupportedMeasurementError, ValueError) as error:
        return [], f"{type(error).__name__}: {error}"
    failures = [f"{axis}: {failure}" for axis, axis_checks in checks.items()
                for failure in off(axis_checks, FINITE_SIZE)]
    return failures, None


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
    failures, unmeasurable = conformance_failures(args, widths)
    for failure in failures:
        print(f"conformance FAIL {failure}")
    if unmeasurable is not None:
        print(f"conformance unmeasurable (reported, not gated): {unmeasurable}")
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
                "conformance_unmeasurable": unmeasurable,
                "passed": not failed and not failures,
            },
            indent=2,
        )
        + "\n"
    )
    return int(failed or bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
