"""Time length T as a scaling axis ("seq"): the recurrence as a python loop, a cumsum, a sum, tied and untied."""
import warnings
import torch
from torch import nn
from tensor_engine import ADAM, MSE, derive_for, format_table, parameterize, trace

B, F = 4, 5


class Base(nn.Module):
    def __init__(self, width, seq):
        super().__init__()
        self.seq = seq
        self.inp = nn.Linear(F, width, bias=False)
        self.mid = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def feats(self, x):
        return torch.tanh(self.mid(torch.tanh(self.inp(x))))


class SumLoopLast(Base):        # h_T = sum_t w_t, as a loop
    def forward(self, x):
        w = self.feats(x)
        h = w[:, 0]
        for t in range(1, x.shape[1]):
            h = h + w[:, t]
        return self.head(h)


class SumLast(Base):            # the same value, as a reduction
    def forward(self, x):
        return self.head(self.feats(x).sum(dim=1))


class CumsumLast(Base):         # the same value, as a scan
    def forward(self, x):
        return self.head(torch.cumsum(self.feats(x), dim=1)[:, -1])


class Elman(Base):              # tied recurrent weight, T-1 uses
    def forward(self, x):
        h = torch.tanh(self.inp(x[:, 0]))
        for t in range(1, x.shape[1]):
            h = torch.tanh(self.inp(x[:, t]) + self.mid(h))
        return self.head(h)


class ResidualTied(Base):       # h <- h + tanh(W h), W tied over T steps
    def forward(self, x):
        h = torch.tanh(self.inp(x[:, 0]))
        for t in range(1, x.shape[1]):
            h = h + torch.tanh(self.mid(h))
        return self.head(h)


class ResidualTiedInput(Base):  # h <- h + tanh(W h + U x_t)
    def forward(self, x):
        h = torch.tanh(self.inp(x[:, 0]))
        for t in range(1, x.shape[1]):
            h = h + torch.tanh(self.mid(h) + self.inp(x[:, t]))
        return self.head(h)


def run(name, build, axes):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            traced = trace(build, lambda m: (torch.randn(B, m.seq, F),), widths=None, axes=axes,
                           layouts={"x": "BTF"}, objective=MSE)
            derivation = derive_for(traced.graph, ADAM)
            table = format_table(parameterize(derivation, ADAM))
    except Exception as exc:
        print(f"== {name}: REFUSED {type(exc).__name__}: {str(exc)[:500]}")
        return
    print(f"== {name}: ANSWERED\n" + "\n".join(l for l in table.splitlines() if not l.startswith("+")))


if __name__ == "__main__":
    axes = {"width": (4, 8), "seq": (3, 6)}
    for name, build in [("loop sum last", SumLoopLast), ("sum(dim=1)", SumLast), ("cumsum last", CumsumLast),
                        ("Elman loop", Elman), ("residual tied loop", ResidualTied),
                        ("residual tied loop + input", ResidualTiedInput)]:
        run(name, build, axes)
