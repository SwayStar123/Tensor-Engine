import sys, math
sys.path.insert(0, "/home/user/rev249")
import torch; torch.set_num_threads(2)
from tests.test_mean_susceptibility import _muon_step, EPS0
from tensor_engine.validate import _least, susceptibility, DEFAULT_EPS
n=int(sys.argv[1])
p = torch.randn(n*n, 1, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
factor = torch.cat([p / p.norm() / math.sqrt(2), 1e-3 * torch.eye(n*n, dtype=torch.float64)], 1)
step = _muon_step((n,n), DEFAULT_EPS)
g=torch.Generator().manual_seed(7)
least = _least(step, factor, torch.eye(n*n, dtype=torch.float64), (n,n), count=2, draws=200, generator=g)
print(susceptibility(step, factor, least | {"bad ray a": p.view(n,n)}, draws=2000, generator=torch.Generator().manual_seed(11)))
