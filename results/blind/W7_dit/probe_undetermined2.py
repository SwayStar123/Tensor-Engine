"""Bisect 2 of the derivation.undetermined() crash: DiT's final-layer pattern (zero-init adaLN modulating a LayerNorm
output read by a zero-init linear), its block pattern, and DiT itself along width only."""
import torch
import torch.nn as nn

import model as M
from tensor_engine import ADAM, derive_for, trace


class Final(nn.Module):
    BLOCK, IDS = False, False

    def __init__(self, width):
        super().__init__()
        self.inp = nn.Linear(16, width)
        self.emb = nn.Embedding(10, width) if self.IDS else nn.Linear(8, width)
        self.block_ada = nn.Linear(width, 2 * width)
        self.fc = nn.Linear(width, width)
        self.ada = nn.Linear(width, 2 * width)
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.out = nn.Linear(width, 4)
        for m in (self.block_ada, self.ada, self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, c):
        h = self.inp(x)
        c = self.emb(c)
        if self.BLOCK:
            scale, gate = self.block_ada(nn.functional.silu(c)).chunk(2, dim=1)
            h = h + gate.unsqueeze(1) * self.fc(M.modulate(self.norm(h), torch.zeros_like(scale), scale))
        shift, scale = self.ada(nn.functional.silu(c)).chunk(2, dim=1)
        return self.out(M.modulate(self.norm(h), shift, scale))


def ids_example(_m):
    return torch.randn(2, 4, 16), torch.randint(0, 10, (2,))


RUNS = [("final", type("final", (Final,), {}), lambda _m: (torch.randn(2, 4, 16), torch.randn(2, 8)),
         {"x": "BTF", "c": "BF"}),
        ("final_ids", type("final_ids", (Final,), {"IDS": True}), ids_example, {"x": "BTF", "c": "B"}),
        ("block_final_ids", type("bfi", (Final,), {"IDS": True, "BLOCK": True}), ids_example, {"x": "BTF", "c": "B"})]
for name, cls, example, layouts in RUNS:
    try:
        traced = trace(cls, example, (32, 64), layouts)
        d = derive_for(traced.graph, ADAM)
        print(f"== {name}: undetermined = {d.undetermined()!r}"[:400])
    except Exception as error:
        print(f"== {name}: {type(error).__name__}: {error}"[:600])
try:
    def dit_batch(_m):
        torch.manual_seed(0)
        return M.training_batch(M.BATCH)[0]
    traced = trace(lambda width: M.Model(width=width), dit_batch, (32, 64), {"x": "BCHW", "t": "B", "y": "B"})
    d = derive_for(traced.graph, ADAM)
    print(f"== dit_width_only: undetermined = {d.undetermined()!r}"[:400])
except Exception as error:
    print(f"== dit_width_only: {type(error).__name__}: {error}"[:600])
