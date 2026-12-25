"""F200-X09b task 3a: V23a's A_log / dt_proj.bias update slopes (RMS entry change over width) under three eps
settings: torch's fixed 1e-8 (V23a's), the engine's eps law (base 1e-8 at the reference width 64) and base 1e-30.
The engine's init, groups and EngineOptimizer, with `Traced.check_forward` bypassed (setup refuses this target, see
mamba_groups.py); MUON runs these tensors elementwise (Adam), as V23a's "adam0" mode did, and ADAM is run beside it.
Run: python fleet/X09b/mamba_eps.py <seed> (writes out/mamba_eps_seed<seed>.json)"""
import json
import sys
import warnings

import torch
import torch.nn.functional as F

sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/v23")
from mamba import LM  # noqa: E402
from tensor_engine.frontend import Traced  # noqa: E402
from tensor_engine import ADAM, CROSS_ENTROPY, MUON, EngineOptimizer, derive_for, factor_branches, parameterize, trace  # noqa: E402

WIDTHS, STEPS, REFERENCE = (64, 128, 256, 512), (1, 10, 50), {"width": 64}
WATCHED = ("mamba.A_log", "mamba.dt_proj.bias", "mamba.conv1d.bias", "mamba.D")
EPS = {"fixed 1e-8": 1e-8, "engine law": 1e-8, "base 1e-30": 1e-30}


def main(seed):
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    torch.manual_seed(0)
    tokens = torch.randint(0, 32, (4, 9))
    traced = trace(LM, lambda model: (tokens[:, :-1],), widths=(16, 32), layouts={"ids": "BT"}, objective=CROSS_ENTROPY)
    Traced.check_forward = lambda *args, **kwargs: None
    ids = torch.randint(0, 32, (8, 9), generator=torch.Generator().manual_seed(1000 + seed))
    results = {}
    for name, descriptor in (("MUON", MUON), ("ADAM", ADAM)):
        derivation = derive_for(traced.graph, descriptor)
        rules = parameterize(derivation, descriptor)
        for mode, base_eps in EPS.items():
            for width in WIDTHS:
                torch.manual_seed(seed)
                model, scale = LM(width), {"width": width}
                traced.apply_multipliers(model, rules, scale, factors=derivation.factors, branches=factor_branches(derivation))
                traced.init_(model, rules, scale)
                groups = traced.param_groups(model, rules, scale, base_lr=1e-2, base_eps=base_eps, base_betas=(0.9, 0.999),
                                             optimizer=descriptor, reference=REFERENCE)
                if mode == "fixed 1e-8":
                    for group in groups:
                        group["eps"] = 1e-8
                optimizer = EngineOptimizer(groups)
                start = {n: model.get_parameter(n).detach().clone() for n in WATCHED}
                out = {}
                for step in range(1, max(STEPS) + 1):
                    optimizer.zero_grad()
                    loss = F.cross_entropy(model(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten())
                    loss.backward()
                    if step == 1:
                        out["grad"] = {n: model.get_parameter(n).grad.square().mean().sqrt().item() for n in WATCHED}
                        out["eps"] = {g["name"]: g["eps"] for g in groups if g["name"] in WATCHED}
                    optimizer.step()
                    if step in STEPS:
                        out[step] = {n: (model.get_parameter(n).detach() - start[n]).square().mean().sqrt().item() for n in WATCHED}
                        out[step]["loss"] = loss.item()
                results[f"{name}|{mode}|{width}"] = out
            print(name, mode, flush=True)
    with open(__file__.rsplit("/", 1)[0] + f"/out/mamba_eps_seed{seed}.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main(int(sys.argv[1]))
