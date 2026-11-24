"""Which dense pairwise-message forms trace (one tiny layer each)."""
import traceback

import torch
import torch.nn as nn

from tensor_engine import ADAM, derive_for, format_table, parameterize, trace

N = 6


def inputs():
    adj = (torch.rand(4, N, N) < 0.5).float()
    return torch.randn(4, N, 4), torch.randn(4, N, N, 3), adj


class Base(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.enc = nn.Linear(4, width)
        self.eenc = nn.Linear(3, width)
        self.msg = nn.Linear(3 * width, width)
        self.a = nn.Linear(width, width)
        self.b = nn.Linear(width, width, bias=False)
        self.c = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 1)

    def forward(self, nodes, edges, adj):
        h = self.enc(nodes)
        e = self.eenc(edges)
        return self.head((h + self.layer(h, e, adj)).mean(1))


def expand_cat(self, h, e, adj):
    r = h.unsqueeze(2).expand(-1, -1, N, -1)
    s = h.unsqueeze(1).expand(-1, N, -1, -1)
    return (torch.relu(self.msg(torch.cat([r, s, e], -1))) * adj.unsqueeze(-1)).sum(2)


def repeat_cat(self, h, e, adj):
    r = h.unsqueeze(2).repeat(1, 1, N, 1)
    s = h.unsqueeze(1).repeat(1, N, 1, 1)
    return (torch.relu(self.msg(torch.cat([r, s, e], -1))) * adj.unsqueeze(-1)).sum(2)


def split_sum(self, h, e, adj):
    m = self.a(h).unsqueeze(2) + self.b(h).unsqueeze(1) + self.c(e)
    return (torch.relu(m) * adj.unsqueeze(-1)).sum(2)


def no_mask(self, h, e, adj):
    m = self.a(h).unsqueeze(2) + self.b(h).unsqueeze(1) + self.c(e)
    return torch.relu(m).sum(2)


def mask_matmul(self, h, e, adj):
    return adj @ self.a(h)


for form in (expand_cat, repeat_cat, split_sum, no_mask, mask_matmul):
    Model = type(form.__name__, (Base,), {"layer": form})
    try:
        traced = trace(Model, lambda _m: inputs(), (32, 64), {"nodes": "BTF", "edges": "BTSF", "adj": "BTS"})
        print(form.__name__, "TRACED")
        print(format_table(parameterize(derive_for(traced.graph, ADAM), ADAM)))
    except Exception:
        print(form.__name__, "FAILED:", traceback.format_exc().strip().splitlines()[-1])
