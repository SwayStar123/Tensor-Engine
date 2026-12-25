"""Second pass: dense adjacency held as a module buffer (the first pass's global float32 table failed the float64
graph check), and attention pooling with a learned seed vector scoring the set."""
import torch
from torch import nn
from harness import B, FIN, compare
from gnn import ADJ, DEG, NODES

AGG = {
    "adj_matmul": lambda m, h: m.adj @ h,
    "adj_rownorm_matmul": lambda m, h: m.adj_mean @ h,
    "adj_matmul_div_deg": lambda m, h: (m.adj @ h) / m.deg[None, :, None],
    "gcn_dense": lambda m, h: m.adj_gcn @ h,
    "index_add_ref": lambda m, h: torch.zeros_like(h).index_add_(1, m.dst, h[:, m.src]),
}
PMA = {
    "softmax_weighted_sum": lambda m, h: ((h @ m.seed).softmax(-1).unsqueeze(-1) * h).sum(1),
    "softmax_matmul": lambda m, h: ((h @ m.seed).softmax(-1).unsqueeze(1) @ h).squeeze(1),
    "softmax_einsum": lambda m, h: torch.einsum("bn,bnf->bf", (h @ m.seed).softmax(-1), h),
    "exp_normalised": lambda m, h: (((h @ m.seed).exp() / (h @ m.seed).exp().sum(-1, keepdim=True)).unsqueeze(-1) * h).sum(1),
    "logsumexp_weights": lambda m, h: (((h @ m.seed) - (h @ m.seed).logsumexp(-1, keepdim=True)).exp().unsqueeze(-1) * h).sum(1),
}


def make(op):
    from gnn import SRC, DST

    class Net(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.enc = nn.Linear(FIN, width, bias=False)
            self.upd = nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, 2, bias=False)
            self.seed = nn.Parameter(torch.randn(width) / width)
            for name, value in (("adj", ADJ), ("adj_mean", ADJ / DEG[:, None]), ("deg", DEG), ("src", SRC),
                                ("dst", DST), ("adj_gcn", ADJ / (DEG[:, None] * DEG[None, :]).sqrt())):
                self.register_buffer(name, value.clone())

        def forward(self, x):
            h = op(self, torch.relu(self.enc(x)))
            h = torch.relu(self.upd(h))
            return self.head(h.mean(1) if h.dim() == 3 else h)
    return Net


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(B, NODES, FIN)
    for cases in (AGG, PMA):
        compare({k: (make(p), lambda m: (x,), {"x": "BTF"}) for k, p in cases.items()})
