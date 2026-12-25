import torch, math
from torch import nn
from harness import run, X

class MLP(nn.Module):
    def __init__(self, w, init=None):
        super().__init__()
        self.fc1 = nn.Linear(8, w, bias=False)
        self.fc2 = nn.Linear(w, w, bias=False)
        self.head = nn.Linear(w, 2, bias=False)
        if init: init(self)
    def forward(self, x):
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))

def stats(m):
    return {n: (round(float(p.mean()), 4), round(float(p.std()), 4)) for n, p in m.named_parameters()}

cases = {
 "default": None,
 "const 0.01 hidden": lambda m: nn.init.constant_(m.fc2.weight, 0.01),
 "mean 0.5 std 1 hidden": lambda m: nn.init.normal_(m.fc2.weight, 0.5, 1.0),
 "uniform(0,1) hidden": lambda m: nn.init.uniform_(m.fc2.weight, 0, 1),
 "trunc_normal": lambda m: [nn.init.trunc_normal_(p, std=0.02) for p in m.parameters()],
 "orthogonal": lambda m: [nn.init.orthogonal_(p) for p in m.parameters()],
 "eye hidden": lambda m: nn.init.eye_(m.fc2.weight),
 "zero head": lambda m: nn.init.zeros_(m.head.weight),
 "manual_seed in build": lambda m: (torch.manual_seed(0), [nn.init.normal_(p, std=0.02) for p in m.parameters()]),
 "own generator": lambda m: [nn.init.normal_(p, std=0.02, generator=torch.Generator().manual_seed(3)) for p in m.parameters()],
 "sparse": lambda m: nn.init.sparse_(m.fc2.weight, sparsity=0.5),
 "width-dependent std 1/w": lambda m: nn.init.normal_(m.fc2.weight, std=1.0 / m.fc2.weight.shape[0]),
 "kaiming fan_out": lambda m: nn.init.kaiming_normal_(m.fc1.weight, mode="fan_out"),
}
import sys
for name, init in cases.items():
    if len(sys.argv) > 1 and sys.argv[1] not in name: continue
    print(f"== {name}")
    r = run(lambda w: MLP(w, init))
    if r: print("  applied (mean,std):", stats(r[3]))
