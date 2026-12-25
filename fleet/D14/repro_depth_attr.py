"""Finding 2: a residual multiplier that is a constant of the total depth, held in a float attribute of each block.
got: FrontendError "added blocks do not execute the same operations as the base block"; expected: alpha = 1/2 read."""
import sys
import torch
from tensor_engine import MSE, trace
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import zoo2
from zoo import ZOO

x = torch.randn(16, 8)
for name in ("DepthAttrZero", "DepthAttr"):       # scale 0.5 in every build; scale (2 L)^-1/2
    try:
        trace(ZOO[name], lambda m: (x,), None, {"x": "BF"}, axes={"width": (8, 16), "depth": (1, 2)}, objective=MSE)
        print(name, "traced")
    except Exception as e:
        print(name, "REFUSED:", e)
