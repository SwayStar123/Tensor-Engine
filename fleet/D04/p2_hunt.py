import torch
from torch import nn
from common import run, F, B
from tensor_engine import ADAM, MSE, derive_for, format_table, parameterize, trace


class Base(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.inp = nn.Linear(F, w, bias=False)
        self.mid = nn.Linear(w, w, bias=False)
        self.head = nn.Linear(w, 2, bias=False)


class SumScan(Base):
    def forward(self, x):
        return self.head(torch.cumsum(torch.tanh(self.mid(torch.tanh(self.inp(x)))), dim=1))


class SumLoop(Base):
    def forward(self, x):
        w = torch.tanh(self.mid(torch.tanh(self.inp(x))))
        h = w[:, 0]
        outs = [h]
        for t in range(1, x.shape[1]):
            h = h + w[:, t]
            outs.append(h)
        return self.head(torch.stack(outs, dim=1))


class SumLoopLast(Base):
    def forward(self, x):
        w = torch.tanh(self.mid(torch.tanh(self.inp(x))))
        h = w[:, 0]
        for t in range(1, x.shape[1]):
            h = h + w[:, t]
        return self.head(h)


class SumScanLast(Base):
    def forward(self, x):
        return self.head(torch.cumsum(torch.tanh(self.mid(torch.tanh(self.inp(x)))), dim=1)[:, -1])


class SumLast(Base):
    def forward(self, x):
        return self.head(torch.tanh(self.mid(torch.tanh(self.inp(x)))).sum(dim=1))


if __name__ == "__main__":
    for name, build in [("cumsum", SumScan), ("loop sum, stacked", SumLoop), ("loop sum, last", SumLoopLast),
                        ("cumsum last", SumScanLast), ("sum(dim=1)", SumLast)]:
        run(name, build)
