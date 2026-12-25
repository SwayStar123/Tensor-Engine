"""F200-T33: `joint_router` on the shipped path (needs torch and the compiled core): per-seed slopes over the width of
rms(ds), rms(dp) and F = N rms(dp) / rms(ds), for the logits' weight's own step and for the whole step.

    PYTHONPATH=. python fleet/T33/shipped_path.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import experiments.softmax_change_audit as audit
from tensor_engine import ADAM, EngineOptimizer
from tensor_engine.torch_model import GraphModel, Shape
from tests.joint_router import JOINT_BASE, SETTINGS, joint_router
from tests.slope_null import Mean, log_slope


def main() -> None:
    graph, seq, batch = joint_router(), SETTINGS["seq"], SETTINGS["batch"]
    d, rules = audit._trial(graph, ADAM, "width", **SETTINGS)
    for own in (True, False):
        rows = {r: [] for r in audit.RATIOS}
        for ratio in audit.RATIOS:
            shape = Shape(JOINT_BASE, audit._rates("width", ratio), {})
            for seed in range(audit.SEEDS):
                torch.manual_seed(seed)
                model = GraphModel(graph, d, rules, shape)
                groups = audit._measuring_param_groups(model, audit.BASE_LR, audit.BASE_EPS / seq, optimizer=ADAM,
                                                       base_betas=audit.DEFAULT_BETAS)
                inputs = audit._inputs(graph, shape, batch, seq)
                targets = torch.randint(0, audit._classes(graph, shape), (batch, seq))
                logits, before = model(None, record=True, inputs=inputs)
                audit.mean_loss(graph, logits, targets, batch, shape.ratios).backward()
                if own:
                    audit._own_step(groups, "W_logits")
                else:
                    EngineOptimizer(groups).step()
                with torch.no_grad():
                    _, after = model(None, record=True, inputs=inputs)
                ds, dp = ((after[n][0] - before[n][0].detach()).double().square().mean().sqrt().item()
                          for n in ("W_logits", "p"))
                rows[ratio].append((ds, dp, before["p"][0].shape[-1] * dp / ds))
        if own:
            print({n: (tuple(p.shape), round(p.std().item(), 4)) for n, p in model.named_parameters()})
        for k, name in enumerate(("ds", "dp", "F")):
            m = Mean.of([log_slope(audit.RATIOS, [rows[r][s][k] for r in audit.RATIOS]) for s in range(audit.SEEDS)])
            print(f"{'own step' if own else 'whole step'} {name}: {m.value:+.3f} +- {m.se:.3f}")


if __name__ == "__main__":
    main()
