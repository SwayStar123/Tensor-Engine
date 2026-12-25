"""Measure the per-step output change against the frozen bound (`freeze`): train each Stiefel arm, record every
step's output change on the probes, and at check steps each use's weight change against its step bound, each weight
norm against its horizon bound, and the premises against the stated ones.

    python -m experiments.t4_bound.measure --widths 64,128      # writes results/t4_bound/measured/*.json
"""
from __future__ import annotations

import argparse
import json
import math

import torch

from tensor_engine import lipschitz as L
from tensor_engine.primitives import of

from . import bound as B
from .arms import HORIZON, MODELS, SEEDS, STEPS, WIDTHS, build, data, forward, inputs, train_step
from .freeze import OUT

FROZEN_TOLERANCE = 1e-3      # the rerun's bound against the frozen one (float32 reruns of one seed)


def used(built) -> dict[str, torch.Tensor]:
    return {name: built.model.used_parameter(op, layer).detach().double().clone()
            for name, (_, op, layer) in built.certificate.weights.items()}


def checked(step: int, steps: int) -> bool:
    return step < 3 or step % 25 == 0 or step == steps - 1


def run(model: str, width: int, seed: int, frozen: dict, steps: int | None = None) -> dict:
    built = build(model, "stiefel", width, seed)
    cert = built.certificate
    x, y, probe = data(built, seed)
    probe_inputs = inputs(built, probe)
    steps = steps or STEPS.get(width, HORIZON)
    deltas, horizon = frozen["deltas"], frozen["horizon"]["norms"]
    changes, losses, checks = [], [], []
    with torch.no_grad():
        before = forward(built, probe)
    for step in range(steps):
        check = checked(step, steps)
        if check:
            old, first = used(built), L.spread_operands(cert, built.model, probe_inputs)
        losses.append(train_step(built, x, y, step))
        with torch.no_grad():
            after = forward(built, probe)
        changes.append(L.measure(after - before, "rms", 1))
        before = after
        if step == 0:       # the frozen bound, recomputed from the same init and first step
            again, _ = B.output_bound(built, B.horizon_norms(built, deltas, HORIZON), B.step_bounds(built),
                                      frozen["inputs"])
            if not math.isclose(again, frozen["horizon"]["unconditional"], rel_tol=FROZEN_TOLERANCE):
                raise ValueError(f"the rerun's bound {again} is not the frozen {frozen['horizon']['unconditional']}")
        if not check:
            continue
        new = used(built)
        moved = {name: of(op).weight_norm(op, new[name] - old[name], built.model.ctx)
                 for name, (_, op, _) in cert.weights.items()}
        norms = L.weight_norms(cert, built.model)
        premises = B.premises_at(built, first, L.spread_operands(cert, built.model, probe_inputs), probe_inputs)
        # the certificate at this step's own point: measured norms and premises, measured weight changes
        local, _ = B.output_bound(built, norms, moved, frozen["inputs"], premises)
        checks.append({"step": step, "moved": moved, "norms": {k: norms[k] for k in moved}, "premises": premises,
                       "local_bound": local, "change": changes[-1]})
    return {"model": model, "width": width, "seed": seed, "steps": steps, "changes": changes, "losses": losses,
            "checks": checks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--widths", default=",".join(map(str, WIDTHS)))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--steps", type=int, default=None, help="measure fewer steps than the protocol's (a deviation)")
    args = ap.parse_args()
    frozen = json.loads((OUT / "frozen.json").read_text())
    (OUT / "measured").mkdir(exist_ok=True)
    for width in map(int, args.widths.split(",")):
        for model in args.models.split(","):
            for seed in map(int, args.seeds.split(",")):
                path = OUT / "measured" / f"{model}_{width}_{seed}.json"
                if path.exists():
                    continue
                result = run(model, width, seed, frozen[f"{model}/stiefel/{width}/{seed}"], args.steps)
                path.write_text(json.dumps(result))
                print(f"{model} {width} seed {seed}: max change {max(result['changes']):.4g} over {result['steps']} "
                      f"steps, loss {result['losses'][0]:.3f} -> {result['losses'][-1]:.3f}", flush=True)


if __name__ == "__main__":
    main()
