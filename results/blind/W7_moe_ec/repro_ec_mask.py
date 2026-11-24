"""Expert choice as the same function computed densely: every expert on every token, weighted by the affinity where the expert chose the token (a 0/1 mask scattered from the top-c ids), else 0."""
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

        index = torch.topk(probs.t(), capacity, dim=-1).indices         # (experts, capacity)
        mask = torch.zeros_like(probs.t()).scatter(-1, index, 1.0).t()  # (tokens, experts)
        y = F.gelu(rows @ self.up.transpose(1, 2)) @ self.down.transpose(1, 2)   # (experts, tokens, width)
        out = ((probs * mask).t().unsqueeze(-1) * y).sum(0)
        return self.head(h + out.reshape(h.shape))


traced = trace(lambda width: EC(width), lambda m: (torch.randint(0, 32, (2, 4)),), (8, 16), {"tokens": "BT"})
print(sorted({op.kind for op in traced.graph.ops}))
for op in traced.graph.ops:
    if op.kind in ("route", "grouped") or op.param is not None and op.param.name in ("router.weight", "up", "down"):
        print(op.kind, op.output.name, op.param.name if op.param else "", op.attrs.get("top_dim"))
rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
for name, rule in rules.items():
    print(name, rule)
