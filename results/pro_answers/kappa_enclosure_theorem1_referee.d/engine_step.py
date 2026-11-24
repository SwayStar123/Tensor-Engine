# the engine's executed first Adam step equals g/(|g|+eps) (bias-corrected), not the raw (1-b1) g/(sqrt(1-b2)|g|+eps)
import sys, torch
sys.path.insert(0, "/home/user/Tensor-Engine")
from tensor_engine.calculus import ADAM
g = torch.tensor([[1e-9, -3e-9, 0.5, -2.0]], dtype=torch.float64)
eps = 1e-8
for t in (ADAM.transform,):
    try:
        u = t.execute(g.clone(), {}, 1, (0.9, 0.99), eps)
        print(type(t).__name__, u.tolist())
        break
    except Exception as e:
        print(type(t).__name__, "error", e)
print("g/(|g|+eps)     ", (g/(g.abs()+eps)).tolist())
print("raw (no bias c.)", (0.1*g/(0.1*g.abs()+eps)).tolist())
