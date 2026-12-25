"""`read_optimizer` on stock torch.optim instances: what each reads as, against the engine's own descriptors.
    python experiments/hunt_train_a/optim_reading.py"""
import sys
import warnings

import torch
from torch import nn

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from harness import COEFFICIENTS, Net  # noqa: E402
from tensor_engine import ADAM, derive_for, parameterize, read_optimizer, trace  # noqa: E402
from tensor_engine.calculus import SGD  # noqa: E402
from tensor_engine.objectives import CROSS_ENTROPY  # noqa: E402

warnings.simplefilter("ignore")
build = lambda width: Net(width, lambda a: torch.relu(a), 1)  # noqa: E731
traced = trace(build, lambda m: (torch.randn(3, 5, 8),), (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
model = build(8)


def table(descriptor):
    d = derive_for(traced.graph, descriptor)
    return {name: tuple(str(getattr(r, c)) for c in COEFFICIENTS) for name, r in parameterize(d, descriptor).items()}


REFERENCE = {"ADAM": table(ADAM), "SGD": table(SGD)}
p = list(model.parameters())
half = [{"params": p[:2]}, {"params": p[2:], "lr": 0.0}]


class MyAdam(torch.optim.Adam):
    def step(self, closure=None):
        for group in self.param_groups:
            for q in group["params"]:
                if q.grad is not None:
                    q.data.add_(q.grad, alpha=-group["lr"])


def patched():
    opt = torch.optim.Adam(p)
    opt.step = lambda closure=None: None
    return opt


def hooked():
    opt = torch.optim.SGD(p, lr=0.1)
    opt.register_step_pre_hook(lambda o, a, k: [q.grad.sign_() for q in p if q.grad is not None])
    return opt


CASES = {
    "Adam": lambda: torch.optim.Adam(p),
    "Adam wd (coupled L2)": lambda: torch.optim.Adam(p, weight_decay=0.1),
    "Adam decoupled": lambda: torch.optim.Adam(p, weight_decay=0.1, decoupled_weight_decay=True),
    "Adam amsgrad": lambda: torch.optim.Adam(p, amsgrad=True),
    "Adam beta1=0": lambda: torch.optim.Adam(p, betas=(0.0, 0.999)),
    "Adam beta2=0 (sign)": lambda: torch.optim.Adam(p, betas=(0.9, 0.0)),
    "Adam eps=1 (SGD-like)": lambda: torch.optim.Adam(p, eps=1.0),
    "Adam eps=0": lambda: torch.optim.Adam(p, eps=0.0),
    "Adam lr tensor": lambda: torch.optim.Adam(p, lr=torch.tensor(1e-3)),
    "Adam group lr=0": lambda: torch.optim.Adam(half),
    "Adam maximize": lambda: torch.optim.Adam(p, maximize=True),
    "Adam subclass": lambda: MyAdam(p),
    "Adam patched step": patched,
    "AdamW": lambda: torch.optim.AdamW(p),
    "AdamW wd=0": lambda: torch.optim.AdamW(p, weight_decay=0.0),
    "SGD": lambda: torch.optim.SGD(p, lr=0.1),
    "SGD momentum": lambda: torch.optim.SGD(p, lr=0.1, momentum=0.9),
    "SGD nesterov": lambda: torch.optim.SGD(p, lr=0.1, momentum=0.9, nesterov=True),
    "SGD dampening": lambda: torch.optim.SGD(p, lr=0.1, momentum=0.9, dampening=0.5),
    "SGD wd": lambda: torch.optim.SGD(p, lr=0.1, weight_decay=0.1),
    "SGD step pre-hook (sign)": hooked,
    "RMSprop": lambda: torch.optim.RMSprop(p),
    "RMSprop eps=1": lambda: torch.optim.RMSprop(p, eps=1.0),
    "RMSprop momentum": lambda: torch.optim.RMSprop(p, momentum=0.9),
    "RMSprop centered": lambda: torch.optim.RMSprop(p, centered=True),
    "ASGD": lambda: torch.optim.ASGD(p),
    "ASGD lambd=0": lambda: torch.optim.ASGD(p, lambd=0.0),
    "ASGD lambd=0 t0=0": lambda: torch.optim.ASGD(p, lambd=0.0, t0=0.0),
    "NAdam": lambda: torch.optim.NAdam(p),
    "RAdam": lambda: torch.optim.RAdam(p),
    "Adagrad": lambda: torch.optim.Adagrad(p),
    "Adamax": lambda: torch.optim.Adamax(p),
    "Adadelta": lambda: torch.optim.Adadelta(p),
    "Rprop": lambda: torch.optim.Rprop(p),
    "LBFGS": lambda: torch.optim.LBFGS(p),
    "SparseAdam": lambda: torch.optim.SparseAdam(p),
    "Adafactor": lambda: torch.optim.Adafactor(p),
}
for name, make in CASES.items():
    try:
        reading = read_optimizer(make(), traced, model)
        rules = table(reading.optimizer)
        same = [key for key, ref in REFERENCE.items() if ref == rules]
        print(f"[{name}] READ as {getattr(reading.optimizer, 'name', reading.optimizer)!s:.60} bases {reading.bases} "
              f"same table as {same or 'neither'}")
        if not same:
            for q, r in rules.items():
                print(f"    {q}: {r}")
    except Exception as error:      # noqa: BLE001
        print(f"[{name}] REFUSED {type(error).__name__}: {str(error)[:160]}")
print("REFERENCE", REFERENCE)
