"""Phase 2: the gains' executed init gradients, split exactly into the target-averaged part M and the noise N.

Per width, seed, batch and gain: g under `validate.mean_loss` (cross-entropy at uniform hard targets, the shipped
measurement), M = E_y g (the same loss at uniform soft targets: the gradient is linear in the target), N = g - M; and
`ln_f`'s gradient under a linear loss -c sum t.z, t ~ N(0, 1) (cotangent independent of the logits).

    python fleet/V31/measure.py fleet/V31/measured.json
"""
from __future__ import annotations

import json
import sys

import torch

from tensor_engine.validate import mean_loss

from common import BATCHES, GAINS, RATIOS, SEEDS, derivation, draw, gain_params


def ms(grads) -> float:
    return torch.cat([g.double().flatten() for g in grads]).pow(2).mean().item()


def main(path: str):
    torch.set_num_threads(4)
    out = {}
    for batch in BATCHES:
        d, rules = derivation(batch)
        for ratio in RATIOS:
            for seed in SEEDS:
                model, shape, inputs, targets = draw(d, rules, ratio, seed, batch)
                params = {name: gain_params(model, name) for name in GAINS}
                flat = [p for ps in params.values() for p in ps]
                (logits,), _ = model(None, inputs=inputs)
                positions = logits.shape[0] * logits.shape[1]
                hard = mean_loss(d.graph, [logits], targets, batch)
                soft = (torch.logsumexp(logits, -1) - logits.mean(-1)).sum() / positions
                linear = -(torch.randn_like(logits) * logits).sum() / positions
                grads = {}
                for label, loss in (("g", hard), ("M", soft), ("lin", linear)):
                    got = torch.autograd.grad(loss, flat, retain_graph=True)
                    grads[label] = dict(zip(GAINS, [got[i:i + 1] for i in range(len(GAINS))]))
                assert all(len(ps) == 1 for ps in params.values())
                row = {"n": params["ln_f"][0].numel(), "loss_scale": (hard / (
                    torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum")
                    / positions)).item()}
                for name in GAINS:
                    g, m = grads["g"][name][0], grads["M"][name][0]
                    row[name] = {"g": ms([g]), "M": ms([m]), "N": ms([g - m]), "lin": ms(grads["lin"][name]),
                                 "M_mean": m.double().mean().item()}
                out[f"{batch}/{ratio}/{seed}"] = row
                print(batch, ratio, seed, {k: (v if not isinstance(v, dict) else {a: float(f"{b:.3g}") for a, b in v.items()})
                                           for k, v in row.items() if k in ("n", "loss_scale", "ln_f")}, flush=True)
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
