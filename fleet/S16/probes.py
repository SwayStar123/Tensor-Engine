"""F200-S16 side probes on the MLP: per-group bases read from a torch optimizer, a downscale, SGD's stock leg."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from emit_diff import MLP, X, by_tensor, close, render, scalars  # noqa: E402
from tensor_engine import ADAM, MSE, SGD, EngineOptimizer, derive_for, parameterize, read_optimizer, trace  # noqa: E402

traced = trace(MLP, lambda m: (X,), (8, 16), {"x": "BF"}, objective=MSE)


def expected(rules, model, ratios, bases):
    out = {}
    for key, _ in model.named_parameters():
        rule = rules[traced.engine_name(key)]
        lr, eps, wd = (bases[k][key] if isinstance(bases.get(k), dict) else bases.get(k)
                       for k in ("base_lr", "base_eps", "base_weight_decay"))
        out[key] = {"lr": render(rule.lr, ratios, lr), "eps": None if eps is None else render(rule.eps, ratios, eps),
                    "weight_decay": 0.0 if wd is None or rule.weight_decay is None else render(rule.weight_decay, ratios, wd)}
    return out


def diff(label, got, want):
    bad = [(k, f, got[k][f], want[k][f]) for k in want for f in want[k] if not close(got[k][f], want[k][f])]
    print(f"{label}: {len(bad)} disagreement(s)", *bad, sep="\n   ")


for width in (32, 128):
    scale, reference = {"width": width}, {"width": 16}
    ratios = {"width": width / 16}
    # 1. AdamW with its own groups (no decay and another lr on biases), read back and rendered per group
    model = MLP(width)
    biases = [p for n, p in model.named_parameters() if n.endswith("bias")]
    weights = [p for n, p in model.named_parameters() if n.endswith("weight")]
    user = torch.optim.AdamW([{"params": weights, "weight_decay": 0.1}, {"params": biases, "weight_decay": 0.0,
                                                                         "lr": 1e-2, "eps": 1e-6}], lr=3e-3)
    reading = read_optimizer(user, traced, model)
    rules = parameterize(derive_for(traced.graph, reading.optimizer), reading.optimizer)
    groups = traced.param_groups(model, rules, scale, reference=reference, stock=True, **reading.bases)
    per = {n: {"base_lr": 1e-2 if n.endswith("bias") else 3e-3, "base_eps": 1e-6 if n.endswith("bias") else 1e-8,
               "base_weight_decay": 0.0 if n.endswith("bias") else 0.1} for n, _ in model.named_parameters()}
    bases = {k: {n: v[k] for n, v in per.items()} for k in ("base_lr", "base_eps", "base_weight_decay")}
    diff(f"read_optimizer groups w={width}", by_tensor(torch.optim.AdamW(groups), model), expected(rules, model, ratios, bases))
    # 2. the same descriptor through EngineOptimizer
    groups = traced.param_groups(model, rules, scale, reference=reference, optimizer=reading.optimizer, **reading.bases)
    diff(f"read_optimizer engine w={width}", scalars(EngineOptimizer(groups).param_groups), expected(rules, model, ratios, bases))
    # 3. SGD: stock (torch.optim.SGD with momentum) against EngineOptimizer
    rules = parameterize(derive_for(traced.graph, SGD), SGD)
    model = MLP(width)
    flat = {"base_lr": 0.1, "base_eps": None, "base_weight_decay": None}
    try:
        stock = traced.param_groups(model, rules, scale, 0.1, reference=reference, base_betas=(0.9, 0.99), stock=True)
        diff(f"sgd stock w={width}", by_tensor(torch.optim.SGD(stock), model), expected(rules, model, ratios, flat))
        print("   momentum", {g["name"]: g["momentum"] for g in stock})
    except Exception as error:
        print(f"sgd stock w={width} refused: {type(error).__name__}: {str(error)[:300]}")
    engine = traced.param_groups(model, rules, scale, 0.1, reference=reference, base_betas=(0.9, 0.99), optimizer=SGD)
    diff(f"sgd engine w={width}", scalars(EngineOptimizer(engine).param_groups), expected(rules, model, ratios, flat))

# 4. a downscale: the target below the reference (base constants tuned at 128, used at 32)
rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
model = MLP(32)
groups = traced.param_groups(model, rules, {"width": 32}, 3e-3, 1e-8, ADAM, 0.01, reference={"width": 128},
                             base_betas=(0.9, 0.99))
diff("downscale 128 -> 32", scalars(groups), expected(rules, model, {"width": 0.25}, {
    "base_lr": 3e-3, "base_eps": 1e-8, "base_weight_decay": 0.01}))

# 5. the base init std each parameter's rule scales: the seed-0 sample std against the module's own law's std
import math  # noqa: E402
law = {"fc1.weight": 1 / math.sqrt(3 * 8), "fc1.bias": 1 / math.sqrt(3 * 8), "fc2.weight": 1 / math.sqrt(3 * 8),
       "fc2.bias": 1 / math.sqrt(3 * 8), "head.weight": 1 / math.sqrt(3 * 8)}       # nn.Linear at the base width 8
for name, (kind, value) in traced.base_init.items():
    print(f"base init {name}: read {value:.4f} ({kind}), nn.Linear's law {law[name]:.4f}, off {value / law[name] - 1:+.1%}")
