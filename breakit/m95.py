import sys, time, dataclasses, json
sys.path.insert(0, "/home/user/rev249")
import torch; torch.set_num_threads(1)
from experiments.fuzz import optimum
from experiments.fuzz.quadratic import Quadratic, Condition
from tensor_engine.calculus import Chain, Orthogonal
mom, k0, ratio, kind, seed = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4], int(sys.argv[5])
chain = Chain(Orthogonal(momentum=mom))
quad = Quadratic(ratio=ratio)
t = time.time()
s = optimum.slope(chain, quad, kind, Condition(1, k0), seed=seed)
print(json.dumps(dict(mom=mom, k0=k0, ratio=ratio, kind=kind, seed=seed, pred=float(s.predicted) if s.predicted is not None else None,
  measured=s.measured, sd=s.sd, optima=s.optima, boundary=s.boundary, reason=s.reason, secs=round(time.time()-t))), flush=True)
