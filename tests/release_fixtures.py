"""Synthetic release runs as train.py leaves them, shared by the advance, ladder and tools tests."""

import functools
import json
import math
import random
from experiments import verdicts
from experiments.release import sweep


LANDSCAPES = ("W", "L", "D")


QUIET = 0.1    # the noise scale of the other stages: P's spread sets the seed count and X's paired gaps meet Δ


CURVATURE = 0.4    # the planted κ of every landscape, in nats per octave²


def seed_noise(config):
    """A deterministic per-run loss offset, uniform within a bound. Landscapes: 0.01 for seed 1, 0.08
    for seeds 2 and 3, enough to move the seed-averaged best point off the seed-1 best (where the ladder ran them).
    Other stages: QUIET times that, a nonzero spread (the power rule needs one) well below Δ = κh²/8 = 0.0125 (planted
    κ = 0.4)."""
    bound = (1.0 if config["stage"] in LANDSCAPES else QUIET) * (0.01 if config["seed"] == 1 else 0.08)
    return bound * random.Random(_noise_key(config)).uniform(-1, 1)


def _noise_key(config):
    """A run's place on its curves, spelled as the fixtures' draws were calibrated (stage, arch, arm, shape, lr, seed,
    batch, tokens and the controls): independent of the content hash that names it."""
    suffix = "-beta" if config["engine_hold_betas"] else ""
    if config.get("duration_factor", 1) != 1:
        suffix += f"-Dx{config['duration_factor']:g}"
    if config.get("scan_role"):
        suffix += f"-{config['scan_role']}x{config['role_lr'][config['scan_role']]:g}"
    if config.get("transfer_source"):
        suffix += f"-{config['transfer_source']}"
    return (f"{config['stage']}-{config['arch']}-{config['arm']}-d{config['width']}-L{config['depth']}"
            f"-lr{config['log2_lr']:.1f}-s{config['seed']}-B{config['batch_seqs']}-tok{config['tokens']}{suffix}")


@functools.cache
def nonembedding_params(arch, width, depth):
    """As train.py records them (the target SP grid is centred on the W fit at the target's count)."""
    return sweep.nonembedding_params(sweep.base_config("small", "W", arch, "sp", width, depth, 0.0, 1))


def write_run(root, config, events=(), **result):
    """One run directory: its config, final.json (the config's fields, the embedded config and ``result``) and log."""
    path = root / "runs" / config["name"]
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config))
    (path / "final.json").write_text(json.dumps({**config, "config": config, **result}))
    (path / "log.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))


def planted_optimum(config, engine_drift=0.0):
    """SP's log2 lr optimum falls half an octave per width doubling from -10 at d256; the other arms' sits at -8, moved
    by ``engine_drift`` per doubling."""
    doublings = math.log2(config["width"] / 256)
    return -10 - 0.5 * doublings if config["arm"] == "sp" else -8 + engine_drift * doublings


def planted_result(config, engine_drift=0.0, noise=True):
    """A finished run on the planted landscape; every role multiplier off 1 costs its squared octaves. Val loss gets
    the seed noise (``noise`` False: none on the landscapes, whose planted optima are then exact; P and the other stages
    keep their quiet noise), test loss stays exact (the target gates compare it)."""
    loss = 1 + CURVATURE / 2 * (config["log2_lr"] - planted_optimum(config, engine_drift)) ** 2
    roles = sum(math.log2(value) ** 2 for value in config["role_lr"].values())
    return {
        "finished": True,
        "val_loss": loss + roles + (seed_noise(config) if noise or config["stage"] not in LANDSCAPES else 0),
        "test_loss": loss + roles,
        "gpu_seconds": 3600.0 * config["nodes"] * sweep.GPUS_PER_NODE,
        "nonembedding_params": nonembedding_params(config["arch"], config["width"], config["depth"]),
    }


def write_planted(root, configs, engine_drift=0.0, noise=True):
    for config in configs:
        write_run(root, config, **planted_result(config, engine_drift, noise))


def due_looks(variant, stage, results):
    """The configs of every sequential look reached (P's κ looks, W's later regret looks; one phase per look) that have
    not run yet: the runs the ladder submits next."""
    prefix, count = {"P": ("kappa-seeds", len(verdicts.LOOKS)), "W": ("w-seeds", len(verdicts.DRIFT_LOOKS) - 1)}[stage]
    return [c for look in range(1, count + 1) for c in sweep.generate(variant, stage, f"{prefix}-{look}", results)
            if not (results / c["name"] / "final.json").exists()]
