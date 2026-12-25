"""F200-S06 finding 1: a norm module's eps that changes with width is read at the base build only (frontend.py:6779)."""
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import MSE, FrontendError, trace

warnings.filterwarnings("ignore")
x = torch.randn(32, 8)


def model(norm, functional=False):
    class M(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.fc1 = nn.Linear(8, width, bias=False)
            self.fc2 = nn.Linear(width, width, bias=False)
            self.norm = norm(width)
            self.head = nn.Linear(width, 2, bias=False)

        def forward(self, x):
            h = self.fc2(torch.tanh(self.fc1(x)))
            if functional:
                h = F.layer_norm(h, (self.width,), eps=float(self.width ** 2))
            return self.head(self.norm(h))
    return M


CASES = {
    "nn.RMSNorm(eps=width**2)": model(lambda w: nn.RMSNorm(w, eps=float(w * w))),
    "nn.LayerNorm(eps=width**2)": model(lambda w: nn.LayerNorm(w, eps=float(w * w))),
    "nn.BatchNorm1d(eps=width**2), train": model(lambda w: nn.BatchNorm1d(w, eps=float(w * w))),
    "F.layer_norm(eps=width**2) [control]": model(lambda w: nn.Identity(), functional=True),
}
for name, cls in CASES.items():
    try:
        traced = trace(cls, lambda m: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
    except FrontendError as error:
        print(f"{name}: refused: {str(error)[:80]}")
        continue
    got = [op.attrs["eps"] for op in traced.graph.ops if op.kind == "norm"]
    print(f"{name}: got accepted, graph eps {got} (one constant); expected a refusal: the builds' eps are "
          f"{[cls(w).norm.eps for w in (4, 8, 16)]}")
