import sys, math, time
sys.path.insert(0, "/home/user/rev249")
import torch; torch.set_num_threads(1)
from tests.test_mean_susceptibility import _drawn
from tensor_engine.validate import mean_susceptibility
n = int(sys.argv[1])
p = torch.randn(n*n, 1, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
factor = torch.cat([p / p.norm() / math.sqrt(2), 1e-3 * torch.eye(n*n, dtype=torch.float64)], 1)
t=time.time()
found = mean_susceptibility(_drawn(n, factor), seeds=int(sys.argv[2]) if len(sys.argv)>2 else 3)
print("n", n, "margins", {k: [round(m,2) for m in v] for k, v in found.margins.items()})
print("confirmed", found.confirmed, "refuted", getattr(found, "refuted", None), "partial", getattr(found,"partial",None))
print("unmeasured", dict(found.unmeasured))
print("W_h1 smallest", found.smallest.get("W_h1"), round(time.time()-t))
