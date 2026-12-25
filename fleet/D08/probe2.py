import types
import torch
from torch import nn
from harness import MLP, X, report, traced, run
from tensor_engine import MSE, trace
from tensor_engine.stock_reading import read_optimizer
O, S = torch.optim, torch.optim.lr_scheduler

def read(label, optimizer, model, tr=None):
    try:
        r = read_optimizer(optimizer, tr or traced(), model)
        print(f"{label}: READ {r.optimizer.name} bases {r.bases}")
    except Exception as e:
        print(f"{label}: REFUSED {str(e)[:200]}")

m = MLP(4); o = O.AdamW(m.parameters(), lr=0.01); s = S.LinearLR(o, start_factor=0.1, total_iters=100)
print("step patched:", "step" in vars(o), [k for k in o.param_groups[0] if "initial" in k])
read("warmup LinearLR", o, m)
m = MLP(4); o = O.AdamW(m.parameters(), lr=0.01); s = S.OneCycleLR(o, max_lr=0.1, total_steps=100)
read("OneCycleLR", o, m)
m = MLP(4); o = O.SGD(m.parameters(), lr=0.01, momentum=0.9); s = S.CyclicLR(o, base_lr=0.001, max_lr=0.1)
read("CyclicLR sgd", o, m)
m = MLP(4); o = O.AdamW(m.parameters(), lr=0.01); s = S.CosineAnnealingLR(o, T_max=10)
for _ in range(5): o.step(); s.step()
read("cosine mid-run", o, m)
m = MLP(4); o = O.SGD(m.parameters(), lr=0.1)
o.register_step_post_hook(lambda opt, a, k: [p.data.sign_() for g in opt.param_groups for p in g["params"]])
read("post hook", o, m)
m = MLP(4); o = O.SGD(m.parameters(), lr=0.1)
for p in m.parameters(): p.register_hook(torch.sign)
read("tensor grad hook sign", o, m)
m = MLP(4); o = O.SGD(m.parameters(), lr=0.1)
o.step = types.MethodType(lambda self, closure=None: None, o)
read("instance step override", o, m)
m = MLP(4); o = O.SGD(m.parameters(), lr=0.1); o.param_groups[0]["lr"] = -0.1
read("negative lr (ascent)", o, m)
m = MLP(4); o = O.SGD(m.parameters(), lr=0.1, momentum=0.9); o.param_groups[0]["momentum"] = 1.5
read("momentum 1.5", o, m)

# trace freezes fc1.weight; the trained model does not
def frozen(width):
    model = MLP(width); model.fc1.weight.requires_grad_(False); return model
tr = trace(frozen, lambda model: (X,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
print("trace trainable:", {n: p.trainable for n, p in tr.graph.params.items()})
m = MLP(4); read("trace-frozen, optimizer-trained", O.AdamW(m.parameters(), lr=0.01), m, tr)

class Extra(MLP):
    def __init__(self, width):
        super().__init__(width); self.adapter = nn.Linear(width, width)
    def forward(self, x):
        h = torch.tanh(self.fc1(x)); return self.fc2(h + self.adapter(h))
m = Extra(4); read("extra trained module absent from trace", O.AdamW(m.parameters(), lr=0.01), m)
