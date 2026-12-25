"""F200-S07 finding 1: the default norm eps rule reads torch.finfo(dtype).eps, but torch's rms_norm(eps=None)
executes float32's eps (1.19e-7) on float16 / bfloat16 inputs (finfo: 9.8e-4 / 7.8e-3), so the traced eps, the
graph's execution and validate.executed_eps are off by 8,192x / 65,536x in half precision, with no refusal.
Run: python fleet/S07/repro_eps_cast.py"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from tensor_engine import MSE, trace
import tensor_engine.frontend as fe
from tensor_engine.validate import executed_eps

torch.manual_seed(0)
X = 1e-2 * torch.randn(6, 8)          # small activations: mean square ~ 3e-5, between the two eps readings

print("torch itself: implied eps of F.rms_norm(h, eps=None) per dtype (ms / out_ms - ms)")
h = 5e-3 * torch.randn(4, 16)
for dtype in (torch.float16, torch.bfloat16, torch.float32):
    ms = float(h.to(dtype).double().square().mean())
    out = float(F.rms_norm(h.to(dtype), (16,)).double().square().mean())
    print(f"  {str(dtype)[6:]:9s} finfo.eps={torch.finfo(dtype).eps:.3g}  out rms={math.sqrt(out):.4f}  "
          f"(finfo.eps would give {math.sqrt(ms / (ms + torch.finfo(dtype).eps)):.4f}, "
          f"float32's eps gives {math.sqrt(ms / (ms + torch.finfo(torch.float32).eps)):.4f})")


class Model(nn.Module):
    def __init__(self, width, cast):
        super().__init__()
        self.cast = cast
        self.fc1 = nn.Linear(8, width, bias=False)
        self.norm = nn.RMSNorm(width, eps=None, elementwise_affine=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = self.fc1(x)
        if self.cast == "functional":     # frontend.py:7469
            return self.head(F.rms_norm(h.to(torch.float16), (h.shape[-1],)).float())
        if self.cast == "module":         # frontend.py:6781
            return self.head(self.norm(h.to(torch.float16)).float())
        return self.head(self.norm(h))    # a plain float32 trace, run in bfloat16 below


for cast in ("functional", "module", None):
    try:
        traced = trace(lambda width: Model(width, cast), lambda m: (X,), widths=(4, 8), layouts={"x": "BF"},
                       objective=MSE)
    except fe.FrontendError as error:
        print(f"[{cast}] refused: {error}")
        continue
    norm = next(op for op in traced.graph.ops if op.kind == "norm")
    print(f"[{cast}] traced with no refusal: norm eps={norm.attrs['eps']:.3g} default_eps={norm.attrs.get('default_eps')}"
          f"; validate.executed_eps at bfloat16 = {executed_eps(norm, torch.bfloat16, norm.attrs['eps']):.3g}"
          f" (torch executes {torch.finfo(torch.float32).eps:.3g})")
    if cast is None:
        torch.manual_seed(1)
        model = Model(4, cast)
        engine, _ = fe._build_check_graph(traced, model)
        for dtype in (torch.float32, torch.bfloat16):
            expected = model.to(dtype)(X.to(dtype)).detach().float()
            got = engine.to(dtype)(None, inputs={"x": X.to(dtype)}, record=True)[0][0].detach().float()
            print(f"    run in {str(dtype)[6:]:9s}: got (graph) max|out|={float(got.abs().max()):.4f}   "
                  f"expected (module) max|out|={float(expected.abs().max()):.4f}")
