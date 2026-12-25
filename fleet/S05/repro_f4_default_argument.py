"""F4: a non-tensor forward argument the example omits is specialised to its default, unstated."""
import warnings; warnings.filterwarnings("ignore")
import torch, torch.nn as nn
from tensor_engine import trace, MSE, derive_for, ADAM
x = torch.randn(32, 8)
class M(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)
    def forward(self, x, linear: bool = False):
        h = self.fc1(x)
        if not linear:
            h = torch.tanh(h)
        return self.head(h)
traced = trace(M, lambda m: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
print("got     : accepted; ops =", [op.kind for op in traced.graph.ops])
stated = [s.name for s in (*traced.graph.stated, *derive_for(traced.graph, ADAM).stated) if "argument" in s.name]
print("got     : stated premises naming the specialised argument:", stated)
print("expected: refusal, or a stated premise 'forward argument linear=False is fixed'")
