import torch
from harness import report
O = torch.optim
one = lambda kind, **kw: (lambda m: (kind(m.parameters(), **kw), None))
report("negative lr", one(O.SGD, lr=0.1), mutate=lambda o: o.param_groups[0].update(lr=-0.1))
report("momentum 1.5", one(O.SGD, lr=0.1, momentum=0.9), mutate=lambda o: o.param_groups[0].update(momentum=1.5))
