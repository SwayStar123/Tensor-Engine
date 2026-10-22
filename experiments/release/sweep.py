"""Generate the pre-registered release run matrix."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

# Single source of truth for protocol dimensions, grids, and compute accounting.
PROTOCOL = {
    "variants": {
        "small": {
            "D_W": 1_050_000_000,
            "d_L": {"llama": 512, "deepseek": 512},
            "targets": {"llama": (1024, 16), "deepseek": (1024, 4)},
        },
        "medium": {
            "D_W": 2_100_000_000,
            "d_L": {"llama": 1024, "deepseek": 512},
            "targets": {"llama": (2048, 24), "deepseek": (1536, 6)},
        },
        "large": {
            "D_W": 4_200_000_000,
            "d_L": {"llama": 1024, "deepseek": 1024},
            "targets": {"llama": (2560, 32), "deepseek": (2048, 8)},
        },
    },
    "widths": [256, 512, 1024, 2048],
    "depths": {"llama": [4, 8, 16, 32], "deepseek": [1, 2, 4, 8]},
    "proxy": {"llama": (512, 8), "deepseek": (512, 2)},
    "centres": {
        "llama": {"sp": -10, "mup": -10, "engine": -8},
        "deepseek": {"sp": -10, "mup": -10, "engine": -8},
    },
    "grid_points": {"W": 7, "L": 7, "D": 7, "P": 9},
    "seeds": [1, 2, 3],
    "peak_flops": 989e12,
    "budget_runs": {
        "W": 4 * 3 * 7,
        "L": 4 * 3 * 7,
        "D": 3 * 2 * 7,
        "P": 2 * 2 * 9 * 3,
        "T": 3 + 7 + 1 + 1 + 1,
    },
}

DEEPSEEK_DIMS = {
    "head_dim": 64,
    "rotary_dim": 16,
    "index_dim": 32,
    "index_heads": 4,
    "window": 128,
    "topk_encoder": 64,
    "topk_decoder": 128,
    "groups": 2,
}


def half_grid(center: float, points: int) -> list[float]:
    return [center + 0.5 * (i - points // 2) for i in range(points)]


def _shape(stage, arch, variant):
    v = PROTOCOL["variants"][variant]
    if stage == "W":
        return [(w, 8 if arch == "llama" else 2) for w in PROTOCOL["widths"]]
    if stage == "L":
        return [(v["d_L"][arch], d) for d in PROTOCOL["depths"][arch]]
    if stage in ("P", "D"):
        return [PROTOCOL["proxy"][arch]]
    return [v["targets"][arch]]


def _estimate_params(arch, width, depth, vocab=50304, experts=8):
    multiplier = 12 if arch == "llama" else 18 + 8 * experts
    return 2 * vocab * width + multiplier * depth * width * width


def base_config(variant, stage, arch, arm, width, depth, lr, seed):
    params = _estimate_params(arch, width, depth)
    tokens = (
        PROTOCOL["variants"][variant]["D_W"] if stage in ("W", "L") else 20 * params
    )
    if stage == "D":
        tokens = 20 * params
    batch = 128 if stage == "P" else 256 if arch == "llama" else 512
    if stage in ("W", "L", "D"):
        batch = 256
    # Conservative microbatches for 96 GB GH200s; node count keeps estimated long runs below 12 h segments.
    micro = 2 if width <= 1024 else 1
    nodes = min(8, max(1, math.ceil(params * tokens / 2e18)))
    reference = {"batch_seqs": batch, "tokens": tokens}
    proxy_w, proxy_d = PROTOCOL["proxy"][arch]
    if stage == "T":
        pp = _estimate_params(arch, proxy_w, proxy_d)
        reference = {"batch_seqs": 128, "tokens": 20 * pp}
    dims = dict(DEEPSEEK_DIMS) if arch == "deepseek" else {}
    steps = max(1, tokens // (batch * 1024))
    return {
        "name": "",
        "stage": stage,
        "arch": arch,
        "arm": arm,
        "width": width,
        "depth": depth,
        "experts": 8 if arch == "deepseek" else 0,
        "dims": dims,
        "vocab": 50304,
        "seq": 1024,
        "head_dim": 64,
        "qk_norm": arch == "llama",
        "log2_lr": lr,
        "seed": seed,
        "batch_seqs": batch,
        "tokens": tokens,
        "micro_seqs": micro,
        "warmup_frac": 0.02,
        "final_lr_frac": 0.1,
        "betas": [0.9, 0.95],
        "eps": 1e-8,
        "weight_decay": 0.1,
        "clip": None if arm == "engine" else 1.0,
        "sp_init_std": 0.02 if arch == "llama" else 0.006,
        "mup_base_width": min(PROTOCOL["widths"]) if stage == "W" else proxy_w,
        "trace_axes": {
            "width": [256, 512],
            "depth": [1, 2],
            **({"experts": [4, 8]} if arch == "deepseek" else {}),
        },
        "reference": reference,
        "eval_every": steps // 10,
        "eval_tokens": 2**21,
        "final_eval_tokens": 10 * 2**20,
        "data_dir": "data",
        "compile": True,
        "act_ckpt": arch == "deepseek",
        "parallel": "fsdp" if params > 1.5e9 else "ddp",
        "ckpt_minutes": 30,
        "deterministic": False,
        "engine_hold_betas": False,
        "nodes": nodes,
    }


def run_name(c):
    suffix = "-beta" if c["engine_hold_betas"] else ""
    if c.get("gauge", "mup") != "mup":
        suffix += f'-{c["gauge"]}'
    return f'{c["stage"]}-{c["arch"]}-{c["arm"]}-d{c["width"]}-L{c["depth"]}-lr{c["log2_lr"]:.1f}-s{c["seed"]}{suffix}'


def _results(root):
    ans = []
    for path in Path(root).glob("*/final.json"):
        try:
            ans.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return ans


def best_lr(rows):
    finite = [
        r
        for r in rows
        if r.get("val_loss") is not None and math.isfinite(r["val_loss"])
    ]
    return (
        min(finite, key=lambda r: (r["val_loss"], r["log2_lr"]))["log2_lr"]
        if finite
        else None
    )


def target_sp_center(rows):
    grouped = {}
    for r in rows:
        if r.get("stage") == "W" and r.get("arm") == "sp" and r.get("seed") == 1:
            grouped.setdefault((r["arch"], r["width"]), []).append(r)
    points = []
    for (_, _), values in grouped.items():
        lr = best_lr(values)
        chosen = min(values, key=lambda r: abs(r["log2_lr"] - lr))
        points.append((math.log2(chosen["nonembedding_params"]), lr))
    if len(points) < 2:
        raise ValueError("target requires at least two W optima")
    import numpy as np

    slope, intercept = np.polyfit(*zip(*points), 1)
    target_params = max(x for x, _ in points)
    return round(2 * (slope * target_params + intercept)) / 2


def generate(variant, stage, phase, results):
    arms = ["sp", "mup", "engine"] if stage != "D" else ["sp", "engine"]
    rows = _results(results)
    configs = []
    if phase == "tiny":
        for arch in ("llama", "deepseek"):
            depth = 4 if arch == "llama" else 2
            for arm in ("sp", "mup", "engine"):
                for width in (128, 256, 512):
                    for lr in half_grid(PROTOCOL["centres"][arch][arm], 7):
                        config = base_config(
                            variant, "smoke", arch, arm, width, depth, lr, 1
                        )
                        config.update(
                            batch_seqs=64,
                            tokens=2000 * 64 * 1024,
                            compile=False,
                            nodes=1,
                            reference={"batch_seqs": 64, "tokens": 2000 * 64 * 1024},
                        )
                        configs.append(config)
    elif phase == "gpuresume":
        for arch in ("llama", "deepseek"):
            width, depth = PROTOCOL["proxy"][arch]
            for deterministic in (True, False):
                for stopped in (False, True):
                    config = base_config(
                        variant,
                        "smoke",
                        arch,
                        "engine",
                        width,
                        depth,
                        PROTOCOL["centres"][arch]["engine"],
                        1,
                    )
                    config.update(
                        tokens=60 * config["batch_seqs"] * 1024,
                        compile=False,
                        deterministic=deterministic,
                        stop_at_step=30 if stopped else None,
                        nodes=1,
                    )
                    configs.append(config)
    elif phase == "grid":
        for arch in ("llama", "deepseek"):
            for arm in arms:
                for width, depth in _shape(stage, arch, variant):
                    for lr in half_grid(
                        PROTOCOL["centres"][arch][arm], PROTOCOL["grid_points"][stage]
                    ):
                        configs.append(
                            base_config(variant, stage, arch, arm, width, depth, lr, 1)
                        )
    elif phase in ("extend", "seeds"):
        keys = {
            (r["arch"], r["arm"], r["width"], r["depth"])
            for r in rows
            if r.get("stage") == stage
        }
        for key in keys:
            curve = [
                r
                for r in rows
                if (r.get("arch"), r.get("arm"), r.get("width"), r.get("depth")) == key
                and r.get("stage") == stage
                and r.get("seed") == 1
            ]
            optimum = best_lr(curve)
            if optimum is None:
                continue
            lrs = sorted(r["log2_lr"] for r in curve)
            chosen = (
                (
                    [lrs[0] - 1, lrs[0] - 0.5]
                    if optimum == lrs[0]
                    else [lrs[-1] + 0.5, lrs[-1] + 1] if optimum == lrs[-1] else []
                )
                if phase == "extend"
                else [optimum - 0.5, optimum, optimum + 0.5]
            )
            for lr in chosen:
                for seed in ([1] if phase == "extend" else [2, 3]):
                    configs.append(
                        base_config(variant, stage, *key[:2], key[2], key[3], lr, seed)
                    )
    elif phase == "target":
        center = target_sp_center(rows)
        for arch in ("llama", "deepseek"):
            w, d = _shape("T", arch, variant)[0]
            for lr in half_grid(center, 5):
                configs.append(base_config(variant, "T", arch, "sp", w, d, lr, 1))
    elif phase in ("smoke", "bench", "parity"):
        for arch in ("llama", "deepseek"):
            for arm in (["sp", "mup", "engine"] if phase == "smoke" else ["engine"]):
                for w, d in (
                    [(64, 2), (128, 2)]
                    if phase == "smoke"
                    else _shape("W", arch, variant)
                ):
                    c = base_config(
                        variant,
                        "smoke" if phase == "smoke" else stage,
                        arch,
                        arm,
                        w,
                        d,
                        PROTOCOL["centres"][arch][arm],
                        1,
                    )
                    if phase == "smoke":
                        c.update(
                            seq=128,
                            vocab=320,
                            tokens=60 * c["batch_seqs"] * 128,
                            compile=False,
                            deterministic=True,
                            ckpt_minutes=0.05,
                            eval_every=0,
                            final_eval_tokens=1024,
                            data_dir="data/bytes",
                        )
                    configs.append(c)
    else:
        raise ValueError(f"unsupported phase {phase}")
    for index, c in enumerate(configs):
        c.setdefault("stop_at_step", None)
        c.setdefault("gauge", "mup")
        c.setdefault("role_lr", {})
        c["name"] = run_name(c)
        if phase == "gpuresume":
            mode = "det" if c["deterministic"] else "bf16"
            kind = "stop" if c["stop_at_step"] else "full"
            c["name"] += f"-{mode}-{kind}"
    return configs


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=PROTOCOL["variants"], required=True)
    p.add_argument("--stage", required=True)
    p.add_argument(
        "--phase",
        choices=(
            "grid",
            "seeds",
            "extend",
            "target",
            "smoke",
            "bench",
            "parity",
            "tiny",
            "gpuresume",
        ),
        required=True,
    )
    p.add_argument("--results")
    a = p.parse_args(argv)
    root = Path(
        os.environ.get("RELEASE_ROOT", Path(__file__).parents[2] / "results/release")
    ).resolve()
    configs = generate(a.variant, a.stage, a.phase, a.results or root / "runs")
    out = root / "configs" / a.variant / a.stage
    out.mkdir(parents=True, exist_ok=True)
    groups = {}
    for c in configs:
        path = out / f'{c["name"]}.json'
        content = json.dumps(c, indent=2) + "\n"
        if path.exists() and path.read_text() != content:
            raise RuntimeError(f"refusing to overwrite different config: {path}")
        path.write_text(content)
        groups.setdefault(c["nodes"], []).append(str(path.resolve()))
    for nodes, paths in groups.items():
        (out.parent / f"{a.stage}-{a.phase}-n{nodes}.list").write_text(
            "\n".join(paths) + "\n"
        )
    print(f"wrote {len(configs)} runs")


if __name__ == "__main__":
    main()
