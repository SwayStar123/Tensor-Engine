"""Engine-arm ablations on dense: the engine's parameterization with some of its differences from μP swapped to μP's
value. Swaps: eps (ε 1e-8 everywhere), depth (every rule evaluated at depth ratio 1: no L^-1 on residual-output
init / lr / ε), init_input / init_output / init_hidden (that width class's base std 0.02, μP's, in place of the
module's own init the engine read at trace). Every swap keeps the engine's width exponents."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer_compare"))

from arms import BATCH, DEPTH, EPS, SP_INIT_STD, TOKENS, construct, engine, mup_shapes  # noqa: E402

INIT = ("init_input", "init_output", "init_hidden")
VARIANTS = {"engine": (), "eps": ("eps",), "depth": ("depth",), "init": INIT, "init_depth": ("depth", *INIT),
            "all": ("eps", "depth", *INIT), **{s: (s,) for s in INIT}}


def build(variant, arch, width, seed, base_lr):
    """(model, Adam param groups); variant "engine" reproduces `arms.build("engine", ...)` and "all" `arms.build("mup",
    ...)`, bitwise (`check.py`)."""
    swaps = VARIANTS[variant]
    traced, derivation, rules = engine(arch)
    if derivation.factors:
        raise ValueError("free module factors: not covered by these swaps")
    torch.manual_seed(seed)
    model = construct(arch, width)
    scale = {"width": width, "batch": BATCH, "tokens": TOKENS, "depth": DEPTH}
    if traced.parameter_multipliers(model, rules, traced.ratios(scale)):
        raise ValueError("gauge multipliers: not covered by these swaps")
    ratios = {**traced.ratios(scale), **({"depth": 1.0} if "depth" in swaps else {})}
    shapes = mup_shapes(arch)
    groups = []
    with torch.no_grad():
        for name, p in model.named_parameters():
            rule = rules[traced.engine_name(name)]
            kind, base = traced.base_init[traced.engine_name(name)]
            if kind == "const":
                p.fill_(base)
            else:
                if f"init_{shapes[name]}" in swaps:
                    base = SP_INIT_STD
                p.normal_(0.0, base * rule.init_std.value(ratios))
            eps = EPS if "eps" in swaps else EPS * rule.eps.value(ratios)
            groups.append({"params": [p], "lr": base_lr * rule.lr.value(ratios), "eps": eps})
    return model, groups
