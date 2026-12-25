"""(a) Pool raw set elements over a growing set (N = width) before any weight: centred vs shifted example data.
(b) Pool over the growing feature axis (channels as the set) spelled as reductions, buffers and constant Linears."""
import sys
import torch
from torch import nn
from harness import B, FIN, compare, SGD, ADAM

RAW = {
    "sum": lambda m, x: x.sum(1),
    "mean": lambda m, x: x.mean(1),
    "sum_div_width": lambda m, x: x.sum(1) / m.width,
    "sum_div_sqrt_width": lambda m, x: x.sum(1) / m.width ** 0.5,
    "mean_of_relu": lambda m, x: torch.relu(x).mean(1),
    "sum_of_relu_div_width": lambda m, x: torch.relu(x).sum(1) / m.width,
    "mean_of_tanh": lambda m, x: torch.tanh(x).mean(1),
    "mean_of_abs": lambda m, x: x.abs().mean(1),
    "mean_of_square": lambda m, x: (x * x).mean(1),
    "var": lambda m, x: x.var(1),
    "std": lambda m, x: x.std(1),
}


def raw(pool, shift):
    class RawPool(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.rho = nn.Linear(FIN, width, bias=False)
            self.mid = nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, 2, bias=False)

        def forward(self, x):
            return self.head(torch.relu(self.mid(torch.relu(self.rho(pool(self, x))))))

    def example(m):
        torch.manual_seed(0)
        return (torch.randn(B, m.width, FIN) + shift,)
    return RawPool, example, {"x": "BTF"}


FEAT = {
    "sum": lambda m, h: h.sum(-1, keepdim=True),
    "mean": lambda m, h: h.mean(-1, keepdim=True),
    "sum_div_width": lambda m, h: h.sum(-1, keepdim=True) / m.width,
    "ones_buffer_matmul": lambda m, h: (h @ m.ones).unsqueeze(-1),
    "ones_buffer_linear": lambda m, h: torch.nn.functional.linear(h, m.ones[None]),
    "frozen_ones_linear": lambda m, h: m.frozen_ones(h),
    "frozen_avg_linear": lambda m, h: m.frozen_avg(h),
    "trainable_ones_linear": lambda m, h: m.train_ones(h),
    "trainable_avg_linear": lambda m, h: m.train_avg(h),
    "amax": lambda m, h: h.amax(-1, keepdim=True),
    "logsumexp": lambda m, h: h.logsumexp(-1, keepdim=True),
}


def feat(pool, act):
    class ChannelPool(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.phi = nn.Linear(FIN, width, bias=False)
            self.register_buffer("ones", torch.ones(width))
            for name, value, train in (("frozen_ones", 1.0, False), ("frozen_avg", 1 / width, False),
                                       ("train_ones", 1.0, True), ("train_avg", 1 / width, True)):
                if pool is FEAT.get({"frozen_ones": "frozen_ones_linear", "frozen_avg": "frozen_avg_linear",
                                     "train_ones": "trainable_ones_linear", "train_avg": "trainable_avg_linear"}[name]):
                    layer = nn.Linear(width, 1, bias=False)
                    nn.init.constant_(layer.weight, value)
                    layer.weight.requires_grad_(train)
                    setattr(self, name, layer)
            self.out = nn.Linear(1, 2, bias=False)

        def forward(self, x):
            return self.out(pool(self, act(self.phi(x))))

    def example(m):
        torch.manual_seed(0)
        return (torch.randn(B, FIN),)
    return ChannelPool, example, {"x": "BF"}


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "raw":
        shift = float(sys.argv[2])
        compare({k: raw(p, shift) for k, p in RAW.items()}, stated=True)
    else:
        act = {"relu": torch.relu, "tanh": torch.tanh}[sys.argv[2]]
        compare({k: feat(p, act) for k, p in FEAT.items()}, stated=False)
