"""Set size tied to the scaling axis (N = width elements per set): every pooling spelling must agree or refuse.
Also the pool over a growing *feature* axis (channels as set elements), and dense adjacency held as a buffer."""
import sys
import torch
from torch import nn
from harness import B, FIN, compare, table, SGD, ADAM

POOLS = {
    "sum": lambda m, h: h.sum(1),
    "mean": lambda m, h: h.mean(1),
    "sum_div_width": lambda m, h: h.sum(1) / m.width,
    "sum_div_sqrt_width": lambda m, h: h.sum(1) / m.width ** 0.5,
    "loop_add": lambda m, h: sum(h[:, i] for i in range(h.shape[1])),
    "cumsum_last": lambda m, h: h.cumsum(1)[:, -1],
    "ones_buffer_matmul": lambda m, h: (m.ones @ h),
    "ones_buffer_einsum": lambda m, h: torch.einsum("n,bnf->bf", m.ones, h),
    "ones_row_matmul": lambda m, h: (m.ones[None, :] @ h).squeeze(1),
    "avg_buffer_matmul": lambda m, h: (m.avg @ h),
    "index_add_buffer": lambda m, h: torch.zeros(h.shape[0], 1, h.shape[2]).index_add_(1, m.zero_index, h)[:, 0],
    "amax": lambda m, h: h.amax(1),
    "logsumexp": lambda m, h: h.logsumexp(1),
}


def make(pool, trainable_phi=True, shift=0.0):
    class GrowingSet(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.phi = nn.Linear(FIN, width, bias=False)
            self.phi.weight.requires_grad_(trainable_phi)
            self.rho = nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, 2, bias=False)
            self.register_buffer("ones", torch.ones(width))
            self.register_buffer("avg", torch.ones(width) / width)
            self.register_buffer("zero_index", torch.zeros(width, dtype=torch.long))

        def forward(self, x):
            return self.head(torch.relu(self.rho(pool(self, torch.relu(self.phi(x))))))
    return GrowingSet


def example(m):
    torch.manual_seed(0)
    return (torch.randn(B, m.width, FIN),)       # a set of `width` elements


if __name__ == "__main__":
    opt = {"adam": ADAM, "sgd": SGD}[sys.argv[1] if len(sys.argv) > 1 else "adam"]
    frozen = "frozen" in sys.argv
    only = [a for a in sys.argv[2:] if a != "frozen"]
    cases = {k: (make(p, not frozen), example, {"x": "BTF"}) for k, p in POOLS.items() if not only or k in only}
    compare(cases, opt=opt, stated=True)
