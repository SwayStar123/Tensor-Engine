"""F200-D13 probe harness: trace -> derive -> table for an MLP whose middle is one elementwise op, per spelling."""
import sys
import traceback
import warnings

import torch
from torch import nn

from tensor_engine import ADAM, MSE, derive_for, format_table, parameterize, trace

warnings.simplefilter("ignore")
X = torch.randn(32, 8, generator=torch.Generator().manual_seed(0))


def net(op, extra=None):
    class Net(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc1 = nn.Linear(8, width, bias=False)
            self.fc2 = nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, 2, bias=False)
            if extra:
                extra(self, width)

        def forward(self, x):
            return self.head(op(self, self.fc2(torch.tanh(self.fc1(x)))))
    return Net


def table(op, extra=None, widths=(4, 8), optimizer=ADAM):
    """The rule table, or the refusal's first line."""
    try:
        traced = trace(net(op, extra), lambda m: (X,), widths=widths, layouts={"x": "BF"}, objective=MSE)
        d = derive_for(traced.graph, optimizer)
        return format_table(parameterize(d, optimizer)), traced, d
    except Exception as e:
        return f"REFUSED {type(e).__name__}: {str(e).splitlines()[0][:300]}", None, None


def compare(title, spellings, extra=None):
    print(f"=== {title}")
    out = {}
    for name, op in spellings.items():
        out[name] = table(op, extra)[0]
    first = next(iter(out.values()))
    for name, t in out.items():
        tag = "same" if t == first else "DIFFERS"
        print(f"--- {name}: {tag}")
        if t != first or name == next(iter(out)):
            print(t)
    sys.stdout.flush()
    return out


def post(op, extra=None):
    """The op on the readout's output (vanishing at init, Theta(1) once trained), then a fixed 2 x 2 map."""
    class Post(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc1 = nn.Linear(8, width, bias=False)
            self.head = nn.Linear(width, 2, bias=False)
            self.out = nn.Linear(2, 2, bias=False)
            if extra:
                extra(self, width)

        def forward(self, x):
            return self.out(op(self, self.head(torch.tanh(self.fc1(x)))))
    return Post


def compare_post(title, spellings, extra=None, optimizer=ADAM):
    print(f"=== POST {title}")
    out = {}
    for name, op in spellings.items():
        try:
            traced = trace(post(op, extra), lambda m: (X,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
            d = derive_for(traced.graph, optimizer)
            out[name] = format_table(parameterize(d, optimizer))
        except Exception as e:
            out[name] = f"REFUSED {type(e).__name__}: {str(e).splitlines()[0][:300]}"
    first = next(iter(out.values()))
    for name, t in out.items():
        print(f"--- {name}: {'same' if t == first else 'DIFFERS'}")
        if t != first or name == next(iter(out)):
            print(t)
    sys.stdout.flush()
