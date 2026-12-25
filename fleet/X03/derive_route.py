"""M3: `derive(graph, optimizer=ADAM)` renders Adam's coefficients under a gradient-sized step's premises."""
import torch

from tensor_engine import ADAM, derive, derive_for, format_stated, parameterize, trace
from tensor_engine.model_zoo.torch_models import MLP

traced = trace(MLP, lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})
a, b = derive_for(traced.graph, ADAM), derive(traced.graph, optimizer=ADAM)
ra, rb = parameterize(a, ADAM), parameterize(b, ADAM)
print("coefficients equal:", all(getattr(ra[n], c) == getattr(rb[n], c) for n in ra
                                 for c in ("multiplier", "init_std", "lr", "eps", "weight_decay")))
print("stated lines:", len(format_stated(a.stated).splitlines()), "vs", len(format_stated(b.stated).splitlines()))
print("contract:", ra["fc2.weight"].contract is not None, "vs", rb["fc2.weight"].contract is not None)
model = MLP(128)
try:
    traced.param_groups(model, rb, {"width": 128}, base_lr=3e-3, base_eps=1e-8, base_betas=(0.9, 0.99),
                        optimizer=ADAM, reference=traced.bases)
    print("param_groups ACCEPTED the derive-route rules")
except Exception as error:
    print("param_groups refused:", type(error).__name__, str(error)[:200])
