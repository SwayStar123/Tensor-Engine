"""3-layer bias-free MLP over width, mean-squared loss, batch 4, under SGD, Adam, Lion, Muon (and Adam with tanh).

Updates are the ones `torch_optim.EngineOptimizer` runs for the descriptors, betas (0.9, 0.99):
SGD heavy ball m = 0.9 m + g; Adam bias-corrected, eps outside the root; Lion sign(0.9 m + 0.1 g) then
m = 0.99 m + 0.01 g, no bias correction; Muon Nesterov 0.95, five quintic Newton-Schulz steps of M / (||M||_F + eps)
on every matrix, the (n, 8) input layer and the (1, n) readout included, no shape factor. Muon's eps is a
hyperparameter leaf here. Each run is solved twice: with a forward multiplier per parameter exposed (engine gauge: 1),
where AutoP's gauge may sit elsewhere on the exact symmetries (ReLU's homogeneity), and with them held at 1
(`_fixed_mult`). Convention: AutoP judges at training's steady state, the engine by its step rules.
"""
from .common import adam, mlp_mse, muon, zeros

D_IN, D_OUT, B, STEPS = 8, 1, 4, 4
LEAVES = {"W0.weight": "W0", "W1.weight": "W1", "w.weight": "w"}
B1, B2, MUON_MU = 0.9, 0.99, 0.95
EPS = {"adam": 1e-8, "muon": 1e-7}


def autop_program(opt, act="relu", decay=None, mults=True):
    """``decay``: None, "torch" (p - lr (u + wd p)) or "independent" (p - lr u - wd p), Adam only. ``mults``: expose
    the forward multipliers as hyperparameters (else they are the constant 1)."""
    def program_at(sizes):
        import jax
        import jax.numpy as jnp
        import numpy as np

        n = sizes["width"]
        keys = jax.random.split(jax.random.PRNGKey(0), 5)
        params = {"W0": jax.random.normal(keys[0], (n, D_IN)), "W1": jax.random.normal(keys[1], (n, n)),
                  "w": jax.random.normal(keys[2], (D_OUT, n))}
        data = {"x": jax.random.normal(keys[3], (B, D_IN)), "y": jax.random.normal(keys[4], (B, D_OUT))}
        hp = {"lr": {k: np.float32(1e-2) for k in params}}
        if mults:
            hp["mult"] = {k: np.float32(1.0) for k in params}
        if opt in EPS:
            hp["eps"] = {k: np.float32(EPS[opt]) for k in params}
        if decay:
            hp["wd"] = {k: np.float32(0.1 if decay == "torch" else 1e-3) for k in params}
        sigma = {"relu": jax.nn.relu, "tanh": jnp.tanh}[act]

        def fn(params, data, hp):
            def loss(p):
                q = {k: hp["mult"][k] * p[k] for k in p} if mults else p
                return mlp_mse(q, data["x"], data["y"], sigma, "w")

            def step(state, t):
                p, m, v = state
                g = jax.grad(loss)(p)
                if opt == "sgd":
                    m = {k: B1 * m[k] + g[k] for k in p}
                    u = m
                elif opt == "lion":
                    u = {k: jnp.sign(B1 * m[k] + (1 - B1) * g[k]) for k in p}
                    m = {k: B2 * m[k] + (1 - B2) * g[k] for k in p}
                elif opt == "muon":
                    pairs = {k: muon(g[k], m[k], MUON_MU, hp["eps"][k]) for k in p}
                    u, m = {k: pairs[k][0] for k in p}, {k: pairs[k][1] for k in p}
                else:
                    u, m, v = adam(g, m, v, t, hp["eps"], B1, B2)
                new = {k: p[k] - hp["lr"][k] * u[k] for k in p}
                if decay == "torch":
                    new = {k: new[k] - hp["lr"][k] * hp["wd"][k] * p[k] for k in p}
                elif decay == "independent":
                    new = {k: new[k] - hp["wd"][k] * p[k] for k in p}
                return (new, m, v), None

            start = (params, zeros(params), zeros(params))
            (trained, _, _), _ = jax.lax.scan(step, start, jnp.arange(STEPS))
            return loss(trained)

        return fn, (params, data, hp)

    return program_at


RUNS = {"sgd": ("sgd", "relu"), "adam": ("adam", "relu"), "lion": ("lion", "relu"), "muon": ("muon", "relu"),
        "adam_tanh": ("adam", "tanh")}
FIXED = "_fixed_mult"


def autop_runs(specs):
    """Each spec with its multipliers exposed, and again (suffix `FIXED`) with them held at 1."""
    return {name + suffix: {"program": autop_program(*spec, mults=not suffix),
                            "kwargs": {"base": {"width": 64}, "symbol": "width"}}
            for name, spec in specs.items() for suffix in ("", FIXED)}


def with_fixed(tables):
    """Each engine table, and its `FIXED` twin without the multiplier keys."""
    return tables | {name + FIXED: {k: v for k, v in entry.items() if not k.startswith("hp:mult/")}
                     for name, entry in tables.items()}


AUTOP_RUNS = autop_runs(RUNS)


def traced_mlp(act, readout="w", batch=B):
    """The torch twin of `mlp_mse`'s forward, traced over its width; `readout` names the last layer."""
    import torch
    from torch import nn

    from tensor_engine import MSE, trace

    sigma = {"relu": torch.relu, "tanh": torch.tanh}[act]

    class MLP(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.W0 = nn.Linear(D_IN, width, bias=False)
            self.W1 = nn.Linear(width, width, bias=False)
            self.add_module(readout, nn.Linear(width, D_OUT, bias=False))

        def forward(self, x):
            return getattr(self, readout)(sigma(self.W1(sigma(self.W0(x)))))

    x = torch.randn(batch, D_IN)
    return trace(MLP, lambda m: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)


def derived(act, optimizer, fields):
    """(derivation, rules, table over `fields` with the stated assumptions on eps, rank, memory and decay)."""
    from tensor_engine import derive_for, parameterize

    from ..engine_side import table

    derivation = derive_for(traced_mlp(act).graph, optimizer)
    rules = parameterize(derivation, optimizer)
    entry = table(rules, "width", LEAVES, fields)
    keys = ("eps", "onset", "rank", "spectrum", "Newton", "P_eff", "memory", "decay")
    names = (s.name for p in LEAVES for s in rules[p].assumes)
    entry["_assumes"] = ", ".join(dict.fromkeys(n for n in names if any(k in n for k in keys)))
    return derivation, rules, entry


def engine_tables():
    from tensor_engine import ADAM, LION, MUON, SGD

    from ..engine_side import guarded

    descriptors = {"sgd": SGD, "adam": ADAM, "lion": LION, "muon": MUON}
    out = {}
    for name, (opt, act) in RUNS.items():
        def derive():
            optimizer = descriptors[opt]
            derivation, _, entry = derived(act, optimizer, ("init_std", "lr", "eps", "multiplier"))
            if opt == "muon":
                ranks = {leaf: optimizer._for(derivation.params[p].param, derivation.params[p].geometry).rank
                         for p, leaf in LEAVES.items()}
                entry["_rank"] = "; ".join(f"{leaf}: {rank}" for leaf, rank in ranks.items())
            return entry

        out[name] = guarded(derive)
    return with_fixed(out)
