"""Engine-arm ablations on the GDN / KDA hybrids: the engine's parameterization with some of its differences from μP
swapped to μP's value, keeping the engine's width exponents (equal to μP's for every parameter, `coefficients.py`).

Items (each a set of parameters and what is swapped):
- eps_delta / eps_shared: ε 1e-8 (μP's) in place of the engine's ε rule, inside / outside the delta mixers.
- conv: the delta mixers' short-conv taps (q/k/v_conv), base std 0.02 in place of the module's 1/√4.
- delta_proj: every other delta-mixer matrix (wq wk wv wo g_proj b_proj, GDN a_proj, KDA f_down f_up), base std 0.02.
- tok: the embedding, base std 0.02 in place of nn.Embedding's N(0, 1).
- shared_proj: the attention block's and every MLP's matrices and the unembedding, base std 0.02.
The engine has no depth factor on the hybrids (depth is held at trace), so there is no depth item."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer_compare"))

from arms import BATCH, EPS, SP_INIT_STD, TOKENS, construct, engine  # noqa: E402

ITEMS = ("eps_delta", "eps_shared", "conv", "delta_proj", "tok", "shared_proj")
DELTA = ("eps_delta", "conv", "delta_proj")
SHARED = ("eps_shared", "tok", "shared_proj")
VARIANTS = {"engine": (), "eps": ("eps_delta", "eps_shared"), "delta": DELTA, "shared": SHARED,
            "delta_init": ("conv", "delta_proj"), "shared_init": ("tok", "shared_proj"), "all": ITEMS,
            **{i: (i,) for i in ITEMS}}


def item(name):
    """(init item, eps item) of a parameter of the hybrid Llama; init item None for constant-init parameters."""
    delta = name.startswith(("blocks.0.mixer.", "blocks.1.mixer.", "blocks.2.mixer."))
    eps = "eps_delta" if delta else "eps_shared"
    if name.endswith("_conv"):
        return "conv", eps
    if delta:
        return "delta_proj", eps
    return ("tok" if name == "tok.weight" else "shared_proj"), eps


def build(variant, arch, width, seed, base_lr):
    """(model, Adam param groups); "engine" reproduces `arms.build("engine", ...)` and "all" `arms.build("mup", ...)`
    bitwise on the hybrids (`check.py`)."""
    if arch == "dense":
        raise ValueError("hybrids only: dense has a depth factor these swaps do not cover")
    swaps = VARIANTS[variant]
    traced, derivation, rules = engine(arch)
    if derivation.factors:
        raise ValueError("free module factors: not covered by these swaps")
    torch.manual_seed(seed)
    model = construct(arch, width)
    ratios = traced.ratios({"width": width, "batch": BATCH, "tokens": TOKENS})
    if traced.parameter_multipliers(model, rules, ratios):
        raise ValueError("gauge multipliers: not covered by these swaps")
    groups = []
    with torch.no_grad():
        for name, p in model.named_parameters():
            rule = rules[traced.engine_name(name)]
            kind, base = traced.base_init[traced.engine_name(name)]
            init_item, eps_item = item(name)
            if kind == "const":
                p.fill_(base)
            else:
                p.normal_(0.0, (SP_INIT_STD if init_item in swaps else base) * rule.init_std.value(ratios))
            eps = EPS if eps_item in swaps else EPS * rule.eps.value(ratios)
            groups.append({"params": [p], "lr": base_lr * rule.lr.value(ratios), "eps": eps})
    return model, groups
