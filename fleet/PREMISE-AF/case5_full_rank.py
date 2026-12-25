"""(5) Linear(4, n) -> Linear(n, n) -> Linear(n, 3), no nonlinearity: the middle weight's gradient is
W3^T (dL/dy) x^T W1^T, of rank <= min(3, 4) = 3 at every width and batch, yet the rank the rules read grows with n."""
import torch
from torch import nn
from tensor_engine import ADAMUON, MSE, SHAMPOO, Chain, Graph, Kronecker, Orthogonal, trace
from tensor_engine import calculus
from common import report


class M(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(4, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.fc3 = nn.Linear(width, 3, bias=False)

    def forward(self, x):
        return self.fc3(self.fc2(self.fc1(x)))


torch.manual_seed(0)
x = torch.randn(64, 4, dtype=torch.float64)
for w in (8, 64, 512):
    m = M(w).double()
    m(x).square().mean().backward()
    s = torch.linalg.svdvals(m.fc2.weight.grad)
    print(f"width {w}: fc2 gradient rank = {int((s > 1e-10 * s[0]).sum())} of min(fans) = {w} (batch 64)")


def graph():
    g = Graph()
    n = g.dim("n", width=1)
    h = g.linear(g.linear(g.input("x", g.dim("in"), encoding="dense"), n, "fc1"), n, "fc2")
    g.loss(g.linear(h, g.dim("out"), "fc3"))
    return g


traced = trace(M, lambda m: (x.float(),), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
RANK = (calculus.FULL_RANK_GRADIENT.name, calculus.RANK_READING.name, calculus.CAPPED_RANK_GRADIENT.name)
MUON_LINEAR = Chain(Orthogonal(branch="linear"), "muon_linear")
# the true rank is the fixed 3: the exponent of a rank declared "one"
TRUTH = {"shampoo": Chain(Kronecker(rank="one"), "shampoo_rank_one"), "muon_linear": None, "adamuon": None}
for label, model, mid in (("Graph API", graph(), "fc2"), ("traced", traced, "fc2.weight")):
    for opt in (SHAMPOO, MUON_LINEAR, ADAMUON):
        print(f"=== {label}, {opt.name}")
        try:
            d, rules = report(model, opt, names=[mid], show=RANK)
        except Exception as error:
            print(f"refused: {type(error).__name__}: {error}")
            continue
        rule = rules[mid]
        print(f"{mid} assumes:", [s.name for s in rule.assumes if s.name in RANK])
        print(f"{mid} rank crossovers:", sorted({str(c) for cs in d.crossovers.values() for c in cs
                                                  if c.tensor == mid and "rank" in c.claim}))
        if TRUTH[opt.name] is not None:
            print(f"--- {label}, the same step at the true rank exponent (rank='one')")
            try:
                report(model, TRUTH[opt.name], names=[], show=())
            except Exception as error:
                print(f"refused: {type(error).__name__}: {error}")
