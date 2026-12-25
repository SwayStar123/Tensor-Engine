"""Growing time length (axis "seq") with the recurrence respelled so every build traces to one graph."""
import warnings
import torch
from torch import nn
from tensor_engine import ADAM, MSE, derive_for, format_table, parameterize, trace

B, F = 4, 5


class Base(nn.Module):
    def __init__(self, width, seq=3, depth=1):
        super().__init__()
        self.seq = seq
        self.inp = nn.Linear(F, width, bias=False)
        self.mid = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones(seq, seq)))

    def feats(self, x):
        return torch.tanh(self.mid(torch.tanh(self.inp(x))))


class Cumsum(Base):             # refused (p3): the reference spelling
    def forward(self, x):
        return self.head(torch.cumsum(self.feats(x), dim=1))


class MaskMatmul(Base):         # the same prefix sum as a matmul by a tril buffer
    def forward(self, x):
        return self.head(self.mask @ self.feats(x))


class MaskEinsum(Base):
    def forward(self, x):
        return self.head(torch.einsum("ts,bsf->btf", self.mask, self.feats(x)))


class FlipCumsum(Base):         # suffix sum
    def forward(self, x):
        return self.head(torch.cumsum(self.feats(x).flip(1), dim=1))


class LinAttn(Base):            # causal linear attention, o_t = sum_{s<=t} (q_t.k_s) v_s
    def __init__(self, width, seq=3):
        super().__init__(width, seq)
        self.q, self.k, self.v = (nn.Linear(width, width, bias=False) for _ in range(3))

    def forward(self, x):
        u = self.inp(x)
        scores = (self.q(u) @ self.k(u).transpose(1, 2)) * self.mask
        return self.head(scores @ self.v(u))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(width, width, bias=False)

    def forward(self, h):
        return h + torch.tanh(self.fc(h))


class TiedStack(nn.Module):     # one block applied `depth` times: a recurrence over depth with tied weights
    def __init__(self, width, depth, tied=True):
        super().__init__()
        self.seq = 3
        self.inp = nn.Linear(F, width, bias=False)
        block = Block(width)
        self.blocks = nn.ModuleList([block if tied else Block(width) for _ in range(depth)])
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        return self.head(h)


def run(name, build, axes, **kw):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            traced = trace(build, lambda m: (torch.randn(B, m.seq, F),), widths=None, axes=axes,
                           layouts={"x": "BTF"}, objective=MSE, **kw)
            derivation = derive_for(traced.graph, ADAM)
            table = format_table(parameterize(derivation, ADAM))
    except Exception as exc:
        print(f"== {name}: REFUSED {type(exc).__name__}: {str(exc)[:500]}")
        return
    print(f"== {name}: ANSWERED\n" + "\n".join(l for l in table.splitlines() if not l.startswith("+")))


if __name__ == "__main__":
    seq = {"width": (4, 8), "seq": (3, 6)}
    for name, build in [("cumsum", Cumsum), ("tril-buffer matmul", MaskMatmul), ("tril-buffer einsum", MaskEinsum),
                        ("flip cumsum", FlipCumsum), ("linear attention (mask)", LinAttn)]:
        run(name, build, seq)
    depth = {"width": (4, 8), "depth": (1, 2)}
    run("untied stack", lambda width, depth: TiedStack(width, depth, tied=False), depth)
    run("tied stack (auto)", TiedStack, depth)
    run("tied stack (stacks=)", TiedStack, depth, stacks={"blocks": "depth"})
