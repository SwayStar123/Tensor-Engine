"""F200-X09b task 2: the update EngineOptimizer runs per parameter of V23a's Mamba LM under MUON (and ADAM's lr / eps).
Setup refuses this target ("the builds trace differently at mamba_conv1d": the probes hold the depthwise conv as a
module call, the target's fold as a function call, whether the model calls nn.Conv1d or F.conv1d), so the groups are
read with `Traced.check_forward` bypassed: they are what the engine would hand out, not a setup it accepted.
Run: python fleet/X09b/mamba_groups.py"""
import sys
import warnings

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/v23")
from mamba import LM  # noqa: E402
from tensor_engine.frontend import Traced  # noqa: E402
from tensor_engine import ADAM, CROSS_ENTROPY, MUON, EngineOptimizer, derive_for, factor_branches, parameterize, trace  # noqa: E402

warnings.simplefilter("ignore")
torch.manual_seed(0)
tokens = torch.randint(0, 32, (4, 9))
traced = trace(LM, lambda model: (tokens[:, :-1],), widths=(16, 32), layouts={"ids": "BT"}, objective=CROSS_ENTROPY)
for name, descriptor in (("MUON", MUON), ("ADAM", ADAM)):
    derivation = derive_for(traced.graph, descriptor)
    rules = parameterize(derivation, descriptor)
    for width in (64, 128):
        model, scale = LM(width), {"width": width}
        print(f"===== {name} width {width}")
        try:
            traced.param_groups(model, rules, scale, base_lr=1e-2, base_eps=1e-8, base_betas=(0.9, 0.99),
                                optimizer=descriptor, reference={"width": 64})
        except Exception as error:
            print("shipped setup refused:", type(error).__name__, str(error)[:160])
        checked, Traced.check_forward = Traced.check_forward, lambda *args, **kwargs: None
        traced.apply_multipliers(model, rules, scale, factors=derivation.factors, branches=factor_branches(derivation))
        traced.init_(model, rules, scale)
        groups = traced.param_groups(model, rules, scale, base_lr=1e-2, base_eps=1e-8, base_betas=(0.9, 0.99),
                                     optimizer=descriptor, reference={"width": 64})
        Traced.check_forward = checked
        names = {id(p): n for n, p in model.named_parameters()}
        for group in groups:
            shown = {k: (type(v).__name__ if k == "transform" else v) for k, v in group.items()
                     if k not in ("params", "contract", "verification", "name", "optimizer", "betas", "weight_decay")}
            print(*(f"{names[id(p)]} {tuple(p.shape)}" for p in group["params"]), shown)
        optimizer = EngineOptimizer(groups)
        if name == "MUON":       # one step: is A_log's update one n x 4 orthogonal matrix, per-row, or elementwise?
            before = model.mamba.A_log.detach().clone()
            torch.nn.functional.cross_entropy(model(tokens[:, :-1]).flatten(0, 1), tokens[:, 1:].flatten()).backward()
            grad = model.mamba.A_log.grad.clone()
            optimizer.step()
            step = (model.mamba.A_log.detach() - before) / -optimizer.param_groups[[
                names[id(g["params"][0])] for g in optimizer.param_groups].index("mamba.A_log")]["lr"]
            print("A_log step / lr: |entries| min, max", step.abs().min().item(), step.abs().max().item(),
                  "| singular values min, max", torch.linalg.svdvals(step).min().item(),
                  torch.linalg.svdvals(step).max().item(), "| equals sign(grad):", torch.allclose(step, grad.sign(), atol=1e-3),
                  "| row norms min, max", step.norm(dim=1).min().item(), step.norm(dim=1).max().item())
