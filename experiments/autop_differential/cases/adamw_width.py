"""`mlp_width_opts`' MLP under AdamW with a per-leaf decoupled weight decay, in two forms.

"torch_form": p <- p - lr (u + wd p), what the engine's `weight_decay` column feeds (`torch.optim.AdamW` on the stock
path, `EngineOptimizer`'s p *= 1 - lr wd before the step otherwise). "independent_form": AutoP's usual
p <- p - lr u - wd p, where the engine's column converts as wd_independent = lr * wd_torch, so exponents add.
"""
from .mlp_width_opts import LEAVES, assumptions, autop_runs, traced_mlp, with_fixed

AUTOP_RUNS = autop_runs({f"{form}_form": ("adam", "relu", form) for form in ("torch", "independent")})


def engine_tables():
    from tensor_engine import ADAM, derive_for, parameterize

    from ..engine_side import guarded, table

    def derive():
        rules = parameterize(derive_for(traced_mlp("relu").graph, ADAM), ADAM)
        entry = table(rules, "width", LEAVES, ("init_std", "lr", "eps", "multiplier", "weight_decay"))
        entry["_assumes"] = assumptions(rules)
        return entry

    torch_form = guarded(derive)
    independent = dict(torch_form)
    for leaf in LEAVES.values():
        lr, wd = independent.get(f"hp:lr/{leaf}"), independent.get(f"hp:wd/{leaf}")
        if isinstance(lr, float) and isinstance(wd, float):
            independent[f"hp:wd/{leaf}"] = lr + wd
    return with_fixed({"torch_form": torch_form, "independent_form": independent})
