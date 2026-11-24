"""Expert choice as reference code writes it: per-expert top-c over the batch's tokens, gather, per-expert bmm, scale by the affinity, index_add back."""
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, derive_for, parameterize, trace


class EC(nn.Module):
    def __init__(self, width, experts=4, k=2):
        super().__init__()
        self.embed = nn.Embedding(32, width)
        self.router = nn.Linear(width, experts, bias=False)
        self.up = nn.Parameter(torch.randn(experts, 2 * width, width) / width ** 0.5)
        self.down = nn.Parameter(torch.randn(experts, width, 2 * width) / (2 * width) ** 0.5)
        self.head = nn.Linear(width, 32, bias=False)
        self.experts, self.k = experts, k

    def forward(self, tokens):
        h = self.embed(tokens)
        rows = h.reshape(-1, h.shape[-1])
        capacity = rows.shape[0] * self.k // self.experts
        probs = torch.softmax(self.router(rows), dim=-1)

        gates, index = torch.topk(probs.t(), capacity, dim=-1)          # (experts, capacity)
        chosen = rows[index]                                            # (experts, capacity, width)
        y = torch.bmm(F.gelu(torch.bmm(chosen, self.up.transpose(1, 2))), self.down.transpose(1, 2))
        out = torch.zeros_like(rows).index_add_(0, index.reshape(-1), (y * gates.unsqueeze(-1)).reshape(-1, rows.shape[-1]))
        return self.head(h + out.reshape(h.shape))


traced = trace(lambda width: EC(width), lambda m: (torch.randint(0, 32, (2, 4)),), (8, 16), {"tokens": "BT"})
print(sorted({op.kind for op in traced.graph.ops}))
for op in traced.graph.ops:
    if op.kind in ("route", "grouped") or op.param is not None and op.param.name in ("router.weight", "up", "down"):
        print(op.kind, op.output.name, op.param.name if op.param else "", op.attrs.get("top_dim"))
rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
for name, rule in rules.items():
    print(name, rule)
