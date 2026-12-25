"""F1: a normalised route (eps = 0) on scores whose selected sum is not bounded away from 0 is derived, not refused."""
import torch
from moe import moe, stated
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.primitives.route import route

torch.manual_seed(0)
out = route(torch.relu(torch.randn(32, 4)), torch.randn(32, 4, 8), 2)
print("relu scores, N=4 k=2: NaN positions", int(out.isnan().any(-1).sum()), "of 32 (law: 32 * 2^-4 = 2)")
for n in (10**3, 10**5, 10**7):
    top = torch.randn(n, 4).topk(2, -1).values
    w = top / top.sum(-1, keepdim=True)
    print(f"raw scores, N=4 k=2: mean w^2 over {n} positions = {float((w ** 2).mean()):.3g} (rule: Theta(1/k^2))")
for label, router in (("relu", "relu"), ("raw", None)):
    d = derive_for(moe(router=router), ADAM)
    r = parameterize(d, ADAM)["W_down"]
    print(f"{label}: got W_down lr {r.lr}, eps {r.eps}; 'spread routing weights' stated:",
          "spread routing weights" in stated(d), "| expected: refused (normaliser not bounded away from 0)")
