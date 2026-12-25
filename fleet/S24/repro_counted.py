"""F200-S24 repro 1+2: `finite_width.counted` gives P_eff = uses per step (certified, error 0) for reads whose graph
structure contradicts `UNCORRELATED_INPUTS`: a read after ReLU (shared mean) and a read of a normalised embedding
(token collisions). Expected values come from the engine's own laws (`gaussian`, `collisions`)."""
import math

import numpy as np
import torch
from torch import nn

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine import finite_width
from tensor_engine.effective_positions import collisions, gaussian
from tensor_engine.frontend import trace

BATCH, SEQ, VOCAB = 2, 32, 256
T = BATCH * SEQ


class Narrow(nn.Module):
    def __init__(self, width=64, granularity=1):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, width)
        self.norm = nn.RMSNorm(width)
        self.up = nn.Linear(width, width // 2 // granularity, bias=False)
        self.down = nn.Linear(width // 2 // granularity, width, bias=False)
        self.head = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.embed(idx)
        return self.head(h + self.down(torch.relu(self.up(self.norm(h)))))


traced = trace(Narrow, lambda m: (torch.randint(0, VOCAB, (BATCH, SEQ)),), None, {"idx": "BT"},
               axes={"width": (64, 128), "granularity": (1, 2)})
d = derive_for(traced.graph, ADAM)
rules = parameterize(d, ADAM)
counted = finite_width.counted(d)
by_param = {op.param.name: op.output.name for op in d.graph.ops if op.param is not None}
print("counted reads:", {k: v.value for k, v in counted.items()})
for name in ("up.weight", "down.weight"):
    if by_param[name] not in counted:
        print(name, "has no counted P_eff")
        continue
    p = counted[by_param[name]]
    print(f"{name}: counted P_eff = {p.value:g} certified={p.certified} error={p.error} "
          f"under {[s.name for s in p.stated]}")

# expected, down.weight: its input is relu(z), z independent Gaussian across distinct uses (best case: no collisions):
# S = E x_u x_v = 1/2 on the diagonal, 1/(2 pi) off it (the shared mean E relu(z) = 1/sqrt(2 pi))
gram = np.full((T, T), 1 / (2 * math.pi)) + (0.5 - 1 / (2 * math.pi)) * np.eye(T)
relu = gaussian(gram)
print(f"down.weight expected (engine's `gaussian` on the ReLU Gram, isotropic cotangents): P_eff = {relu.value:.3f}, "
      f"meeting fan-in {math.pi * relu.value / 2 - 1:.1f} against counted {math.pi * T / 2 - 1:.1f}")
# expected, up.weight: its input is a function of its use's token id alone
ids = collisions(BATCH, SEQ, vocab=VOCAB)
print(f"up.weight expected (engine's `collisions`): P_eff = {ids.value:.3f} bracket {ids.bracket}")

declared = finite_width.declare(d, ADAM, counted, damping=0.0)
for read in finite_width.report(d, ADAM, counted, "width", (1, 2), damping=0.0):
    print("REPORT", read)
lr = rules["down.weight"].lr
print("down.weight lr envelope:", lr)
print("BRANCH", finite_width.branch(declared, "down.weight", lr, {"width": 2, "granularity": 1}, "width",
                                    "down.weight.lr"))
fan = 64  # down's fan-in at width x2
print(f"down.weight at fan-in {fan}: counted side = {'before' if fan < math.pi * T / 2 - 1 else 'after'}, "
      f"ReLU-Gram side = {'before' if fan < math.pi * relu.value / 2 - 1 else 'after'}")
for cs in d.crossovers.values():
    for c in cs:
        if c.tensor == by_param["down.weight"] and c.claim == "sign_update_coherence":
            print("HARD", c)
            pass
