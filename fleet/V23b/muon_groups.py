"""Which update EngineOptimizer runs for each ConvNeXt parameter under MUON."""
import sys
import warnings

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from model import ConvNeXt  # noqa: E402
from tensor_engine import CROSS_ENTROPY, MUON, derive_for, parameterize, trace  # noqa: E402

warnings.simplefilter("ignore")
x = torch.randn(2, 3, 32, 32)
traced = trace(ConvNeXt, lambda m: (x,), widths=(4, 8), layouts={"x": "BCHW"}, objective=CROSS_ENTROPY)
rules = parameterize(derive_for(traced.graph, MUON), MUON)
model = ConvNeXt(64)
groups = traced.param_groups(model, rules, {"width": 64}, base_lr=1e-2, base_eps=1e-8, base_betas=(0.9, 0.99),
                             optimizer=MUON, reference={"width": 8})
names = {id(p): n for n, p in model.named_parameters()}
for g in groups:
    keys = {k: v for k, v in g.items() if k != "params"}
    print([names[id(p)] for p in g["params"]], keys)
