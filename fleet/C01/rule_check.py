"""F200-C01: torch's default eps for rms_norm, measured directly. x = 1e-3 everywhere: eps = finfo(float32).eps gives
y ~ 0.945, eps = finfo(bfloat16).eps = 7.8e-3 gives y ~ 0.0113. Fused and unfused paths (weight dtype) both checked."""
import math
import warnings

import torch
import torch.nn.functional as F

warnings.simplefilter("ignore")
print("torch", torch.__version__)
C = 1e-3
for dtype in (torch.float64, torch.float32, torch.bfloat16, torch.float16):
    for weight_dtype in (None, torch.float32, dtype):
        for autocast in (False, True):
            x = torch.full((2, 16), C, dtype=dtype)
            c = float(x[0, 0])
            weight = None if weight_dtype is None else torch.ones(16, dtype=weight_dtype)
            try:
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                    y = F.rms_norm(x, (16,), weight)
                    explicit = F.rms_norm(x, (16,), weight, torch.finfo(dtype).eps)
            except RuntimeError as error:
                print(f"{str(dtype):15} weight={str(weight_dtype):15} autocast={autocast!s:5} ERROR {str(error)[:60]}")
                continue
            v = float(y[0, 0])
            eps = c * c * (1 / (v * v) - 1)
            print(f"{str(dtype):15} weight={str(weight_dtype):15} autocast={autocast!s:5} out={str(y.dtype):14} "
                  f"y={v:.4g} default eps~{eps:.3g} | finfo.eps={torch.finfo(dtype).eps:.3g}, "
                  f"y at explicit finfo eps={float(explicit[0, 0]):.4g}")
