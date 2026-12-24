"""3-layer bias-free MLP over width, mean-squared loss, batch 4, under SGD, Adam, Lion, Muon (and Adam with tanh).

Updates are the ones `torch_optim.EngineOptimizer` runs for the descriptors, betas (0.9, 0.99):
SGD heavy ball m = 0.9 m + g; Adam bias-corrected, eps outside the root; Lion sign(0.9 m + 0.1 g) then
m = 0.99 m + 0.01 g, no bias correction; Muon Nesterov 0.95, five quintic Newton-Schulz steps of M / (||M||_F + eps)
on every matrix, the (n, 8) input layer and the (1, n) readout included, no shape factor. Muon's eps is a
hyperparameter leaf here. Each run is solved twice: with a forward multiplier per parameter exposed (engine gauge: 1),
where AutoP's gauge may sit elsewhere on the exact symmetries (ReLU's homogeneity), and with them held at 1
(`_fixed_mult`). Convention: AutoP judges at training's steady state, the engine by its step rules.
"""
D_IN, D_OUT, B, STEPS = 8, 1, 4, 4
LEAVES = {"W0.weight": "W0", "W1.weight": "W1", "w.weight": "w"}
B1, B2, MUON_MU = 0.9, 0.99, 0.95
NS = (3.4445, -4.7750, 2.0315)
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

        def orthogonalise(m, eps):
            tall = m.shape[0] > m.shape[1]
            x = m.T if tall else m
            x = x / (jnp.sqrt(jnp.sum(x ** 2)) + eps)
            a, b, c = NS
            for _ in range(5):
                s = x @ x.T
                x = a * x + (b * s + c * s @ s) @ x
            return x.T if tall else x

        def fn(params, data, hp):
            def loss(p):
                q = {k: hp["mult"][k] * p[k] for k in p} if mults else p
                h = sigma(data["x"] @ q["W0"].T)
                h = sigma(h @ q["W1"].T)
                return jnp.mean((h @ q["w"].T - data["y"]) ** 2)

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
                    m = {k: MUON_MU * m[k] + g[k] for k in p}
                    u = {k: orthogonalise(g[k] + MUON_MU * m[k], hp["eps"][k]) for k in p}
                else:
                    m = {k: B1 * m[k] + (1 - B1) * g[k] for k in p}
                    v = {k: B2 * v[k] + (1 - B2) * g[k] ** 2 for k in p}
                    c1, c2 = 1 - B1 ** (t + 1), 1 - B2 ** (t + 1)
                    u = {k: (m[k] / c1) / (jnp.sqrt(v[k] / c2) + hp["eps"][k]) for k in p}
                new = {k: p[k] - hp["lr"][k] * u[k] for k in p}
                if decay == "torch":
                    new = {k: new[k] - hp["lr"][k] * hp["wd"][k] * p[k] for k in p}
                elif decay == "independent":
                    new = {k: new[k] - hp["wd"][k] * p[k] for k in p}
                return (new, m, v), None

            zeros = {k: jnp.zeros_like(x) for k, x in params.items()}
            (trained, _, _), _ = jax.lax.scan(step, (params, zeros, zeros), jnp.arange(STEPS))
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


def mlp(act):
    """The torch twin of the JAX program's forward, at width ``width``."""
    import torch
    from torch import nn

    sigma = {"relu": torch.relu, "tanh": torch.tanh}[act]

    class MLP(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.W0 = nn.Linear(D_IN, width, bias=False)
            self.W1 = nn.Linear(width, width, bias=False)
            self.w = nn.Linear(width, D_OUT, bias=False)

        def forward(self, x):
            return self.w(sigma(self.W1(sigma(self.W0(x)))))

    return MLP


def traced_mlp(act):
    import torch

    from tensor_engine import MSE, trace

    x = torch.randn(B, D_IN)
    return trace(mlp(act), lambda m: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)


def assumptions(rules):
    """The engine's stated assumptions on eps, rank, coherence, memory and decay, over the leaves."""
    keys = ("eps", "onset", "rank", "spectrum", "Newton", "P_eff", "memory", "decay")
    names = (s.name for p in LEAVES for s in rules[p].assumes)
    return ", ".join(dict.fromkeys(n for n in names if any(k in n for k in keys)))


def engine_tables():
    from tensor_engine import ADAM, LION, MUON, SGD, derive_for, parameterize

    from ..engine_side import guarded, table

    descriptors = {"sgd": SGD, "adam": ADAM, "lion": LION, "muon": MUON}
    out = {}
    for name, (opt, act) in RUNS.items():
        def derive():
            optimizer = descriptors[opt]
            derivation = derive_for(traced_mlp(act).graph, optimizer)
            rules = parameterize(derivation, optimizer)
            entry = table(rules, "width", LEAVES, ("init_std", "lr", "eps", "multiplier"))
            entry["_assumes"] = assumptions(rules)
            if opt == "muon":
                ranks = {leaf: optimizer._for(derivation.params[p].param, derivation.params[p].geometry).rank
                         for p, leaf in LEAVES.items()}
                entry["_rank"] = "; ".join(f"{leaf}: {rank}" for leaf, rank in ranks.items())
            return entry

        out[name] = guarded(derive)
    return with_fixed(out)
