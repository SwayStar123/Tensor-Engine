"""F2: fx drops a `with torch.no_grad():` block; a zero-initialised head hides it from the gradient check."""
import warnings; warnings.filterwarnings("ignore")
import torch, torch.nn as nn
from tensor_engine import trace, MSE
x = torch.randn(32, 8)
def make(zero_head):
    class M(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc1 = nn.Linear(8, width, bias=False)
            self.fc2 = nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, 2, bias=False)
            if zero_head:
                nn.init.zeros_(self.head.weight)
        def forward(self, x):
            h = torch.tanh(self.fc1(x))
            with torch.no_grad():               # g is a constant to autograd
                g = torch.tanh(h)
            return self.head(torch.tanh(self.fc2(h + g)))
    return M
for zero_head in (False, True):
    try:
        traced = trace(make(zero_head), lambda m: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
        print(f"zero_head={zero_head} got     : accepted; ops =", [op.kind for op in traced.graph.ops])
    except Exception as e:
        print(f"zero_head={zero_head} got     : refused:", str(e)[:90])
print("expected: refusal in both cases, or a stop_gradient op on the second act (the module's g carries no gradient)")
