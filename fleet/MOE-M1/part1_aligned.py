"""Exploratory (not preregistered): attain M1's bound in the shipped `GraphModel`. The engine-initialised MoE block
with (i) every token's embedding sharing a common direction of weight ``common`` (kernel between positions = common),
(ii) the router's rows orthogonal to that direction (selection read off the token-specific part: balanced, and
independent of the shared part), (iii) one target class at every position (aligned output gradients). The members'
uses are then aligned across positions that select different members. Gradients are those of the mean loss at init.

usage: part1_aligned.py <common weight in [0, 1)>"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from tensor_engine import validate
from tensor_engine.calculus import SGD
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives.route import MOE_BASE, moe_block
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import GraphModel, Shape

ROWS = ("W_down", "W_up", "W_gate", "W_shared_up", "W_shared_down", "unembed")
RATIOS, BATCH, SEQ, SEEDS, AXIS = (1, 2, 4, 8), 8, 64, 6, "experts"


def main(common: float) -> None:
    graph = validate.at_measurement(moe_block("sqrt_softplus", shared_act="softplus"), MOE_BASE, {}, batch=BATCH,
                                    seq=SEQ)
    d = derive_for(graph, SGD, init_independent_of=("depth",))
    graph, rules = d.graph, validate._unrefused(parameterize(d, SGD))
    squares = {row: np.zeros((len(RATIOS), SEEDS)) for row in ROWS}
    shares = np.zeros((len(RATIOS), SEEDS))     # sum_e f_e^2 / N: the aligned mean's mean square over one block's
    for i, ratio in enumerate(RATIOS):
        shape = Shape(MOE_BASE, validate._ratios(AXIS, ratio), {})
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            model = GraphModel(graph, d, rules, shape)
            with torch.no_grad():
                embed, router = model.params["embed__0"], model.params["W_router__0"]
                direction = torch.randn(embed.shape[0], 1) * embed.std()
                embed.copy_(common ** 0.5 * direction + (1 - common) ** 0.5 * embed)
                centred = direction[:, 0] - direction.mean()        # the shared part as the pre-norm passes it on
                unit = centred / centred.norm()
                router.sub_((router @ unit)[:, None] * unit[None, :])
            inputs = validate._inputs(graph, shape, BATCH, SEQ)
            targets = torch.zeros(BATCH, SEQ, dtype=torch.long)
            logits, rec = model(None, record=True, inputs=inputs)
            validate.mean_loss(graph, logits, targets, BATCH, shape.ratios).backward()
            members = rec["scores"][0].shape[-1]
            index = rec["scores"][0].detach().topk(MOE_BASE["topk"], dim=-1).indices
            f = torch.bincount(index.reshape(-1), minlength=members).double() / (BATCH * SEQ)
            shares[i, seed] = float((f ** 2).mean())
            for row in ROWS:
                squares[row][i, seed] = model.params[f"{row}__0"].grad.pow(2).mean().item()

    def slope(values) -> float:
        return float(np.polyfit(np.log(RATIOS), np.log(values.mean(1)), 1)[0] / 2)

    def jackknife(values) -> float:
        drops = np.array([slope(np.delete(values, s, axis=1)) for s in range(SEEDS)])
        return float(np.sqrt((SEEDS - 1) / SEEDS * ((drops - drops.mean()) ** 2).sum()))
    print(f"common weight {common}: batch {BATCH} seq {SEQ}, {SEEDS} seeds, ratios {RATIOS}, init gradients")
    print(f"aligned-bound slope from the executed selection shares, sqrt(mean_e f_e^2): {slope(shares):+.3f} "
          f"(balanced: -1; one use's, the engine's reading: -0.5)")
    out = {"share_slope": slope(shares)}
    for row in ROWS:
        out[row] = dict(slope=slope(squares[row]), se=jackknife(squares[row]), rms=np.sqrt(squares[row].mean(1)).tolist())
        print(f"  {row:16s} measured slope {out[row]['slope']:+.3f} +- {out[row]['se']:.3f}   RMS per ratio "
              + " ".join(f"{v:.3e}" for v in out[row]["rms"]))
    Path(__file__).with_name(f"part1_aligned_{common}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(float(sys.argv[1]))
