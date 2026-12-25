"""The eps a default-eps (eps=None) nn.RMSNorm executes, measured: out = x * rsqrt(mean(x^2) + eps) on a constant row."""
import torch
from torch import nn

print("torch", torch.__version__)
norm = nn.RMSNorm(4, elementwise_affine=False)
for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
    for c in (1e-2, 1e-3, 1e-5):
        x = torch.full((1, 4), c, dtype=dtype)
        out = float(norm(x)[0, 0])            # c / sqrt(c^2 + eps)
        eps = (c / out) ** 2 - c * c if out else float("inf")
        print(f"{str(dtype):15s} x={c:g}: out {out:.6g} -> executed eps ~ {eps:.3g}   (finfo eps {torch.finfo(dtype).eps:.3g})")
x = torch.full((1, 4), 1e-3)
with torch.autocast("cpu", dtype=torch.bfloat16):
    y = norm(x)
    z = norm(nn.Linear(4, 4, bias=False)(x) * 0 + 1e-3)
print("autocast, f32 input:", y.dtype, float(y[0, 0]), "| autocast, bf16 input:", z.dtype, float(z[0, 0]))
