"""Depth: a pre-norm residual MLP `h + gamma * W2 relu(W1 N(h))` (2-layer branch) or `h + gamma * W2 relu(N(h))`
(1-layer), N = RMSNorm (eps 1e-6, a safeguard), linear in and out, mean-squared loss, SGD or Adam(0.9, 0.95).

`*_mult` runs carry the branch multiplier gamma (an hp; the engine's `multiplier(x, "res")` marker); the others fix it
at one, so both systems put the depth scaling in the weights. `*_gain` runs give the norms a learned gain.
AutoP stacks the block leaves along a scanned depth axis (one lr/eps per stacked leaf); the engine has one block per
depth unit, all blocks' rules alike. Conventions that stay different: AutoP judges at the training steady state and
reads float data with a nonzero mean.

`depthmup_*` runs check a paper's alpha = 1/2 table, not an engine output (the engine cannot be asked for alpha = 1/2):
Adam from CompleteP's Table 1 (`docs/papers/completep.md`: pre-LN and hidden LR `m_L^(alpha-1)`, residual-block eps
`m_L^-alpha`, embedding and unembedding depth-free); SGD from Bordelon et al. (`docs/papers/depthwise.md` [L:1950]:
`eta ~ L^(2 alpha - 1)`, here for every leaf).
"""
D_IN, N, B, DEPTH = 8, 32, 4, 4
PATHS = {"Win.weight": "Win", "blocks.0.norm.weight": "g", "blocks.0.up.weight": "W1", "blocks.0.down.weight": "W2",
         "norm.weight": "gf", "wout.weight": "wout"}


def autop_program(opt, branch=2, mult=False, gain=False):
    def program_at(sizes):
        import jax
        import jax.numpy as jnp
        import numpy as np
        from autop.cases.mlp import opt_hp, train

        depth = sizes["depth"]
        shapes = {"Win": (N, D_IN), **({"g": (depth, N)} if gain else {}),
                  **({"W1": (depth, N, N)} if branch == 2 else {}), "W2": (depth, N, N),
                  **({"gf": (N,)} if gain else {}), "wout": (1, N)}
        keys = dict(zip([*shapes, "x", "y"], jax.random.split(jax.random.PRNGKey(0), len(shapes) + 2)))
        params = {k: jnp.ones(s) if k in ("g", "gf") else jax.random.normal(keys[k], s) for k, s in shapes.items()}
        data = {"x": jax.random.normal(keys["x"], (B, D_IN)), "y": jax.random.normal(keys["y"], (B, 1))}
        hp = opt_hp(params, opt)
        if mult:
            hp["mult"] = np.float32(1.0)

        def fn(params, data, hp):
            def norm(h):
                return h / jnp.sqrt(jnp.mean(h ** 2, -1, keepdims=True) + 1e-6)

            def block(h, w):
                z = norm(h) * w["g"] if gain else norm(h)
                if branch == 2:
                    z = z @ w["W1"].T
                return h + (hp["mult"] if mult else 1.0) * (jax.nn.relu(z) @ w["W2"].T), None

            def loss(p):
                h = data["x"] @ p["Win"].T
                h, _ = jax.lax.scan(block, h, {k: p[k] for k in ("g", "W1", "W2") if k in p})
                h = norm(h) * p["gf"] if gain else norm(h)
                return jnp.mean((h @ p["wout"].T - data["y"]) ** 2)

            return loss(train(loss, params, opt, hp))

        return fn, (params, data, hp)

    return program_at


def _net(branch, mult, gain):
    import torch
    from torch import nn

    from tensor_engine.frontend import multiplier

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.RMSNorm(N, eps=1e-6, elementwise_affine=gain)
            self.up = nn.Linear(N, N, bias=False) if branch == 2 else None
            self.down = nn.Linear(N, N, bias=False)

        def forward(self, x):
            z = self.norm(x)
            if self.up is not None:
                z = self.up(z)
            out = self.down(torch.relu(z))
            return x + (multiplier(out, "res") if mult else out)

    class Net(nn.Module):
        def __init__(self, depth):
            super().__init__()
            self.Win = nn.Linear(D_IN, N, bias=False)
            self.blocks = nn.ModuleList(Block() for _ in range(depth))
            self.norm = nn.RMSNorm(N, eps=1e-6, elementwise_affine=gain)
            self.wout = nn.Linear(N, 1, bias=False)

        def forward(self, x):
            x = self.Win(x)
            for block in self.blocks:
                x = block(x)
            return self.wout(self.norm(x))

    return Net


def engine_table(opt, branch=2, mult=False, gain=False):
    import torch

    from tensor_engine import ADAM, MSE, SGD, Assumptions, derive_for, parameterize, trace

    from ..engine_side import exponent, table

    x = torch.randn(B, D_IN)
    traced = trace(_net(branch, mult, gain), lambda m: (x,), None, {"x": "BF"}, axes={"depth": (1, 2)}, objective=MSE)
    optimizer = {"sgd": SGD, "adam": ADAM}[opt]
    derivation = derive_for(traced.graph, optimizer)
    rules = parameterize(derivation, optimizer)
    fields = ("init_std", "lr") + (("eps",) if opt == "adam" else ())
    out = table(rules, "depth", {p: leaf for p, leaf in PATHS.items() if p in rules}, fields)
    blocks = [name for name in rules if name.startswith("blocks.")]
    differ = sorted(name for name in blocks if any(
        str(getattr(rules[name], f)) != str(getattr(rules["blocks.0." + name.split(".", 2)[2]], f)) for f in fields))
    out["_blocks"] = f"{len(blocks)} block parameters; rules differing from blocks.0's: {differ or 'none'}"
    if mult:
        out["hp:mult"] = exponent(derivation.factors["res"], "depth")
        lazy = derive_for(traced.graph, optimizer, Assumptions(desiderata=()), init_independent_of=("depth",))
        out["_tradeoff (desiderata=(), init_independent_of=depth)"] = "; ".join(map(str, lazy.undetermined())) or "none"
    out["_undetermined (default derivation)"] = "; ".join(map(str, derivation.undetermined())) or "none"
    out["_unmet"] = str(derivation.unmet() or "none")
    return out


def depthmup_table(opt, mult):
    """alpha = 1/2 from the papers, in AutoP's two gauges (without gamma, W2 carries it: init x gamma, Adam's lr
    x gamma, SGD's x gamma^2, W2's eps unchanged)."""
    a = 0.5
    adam = opt == "adam"
    hidden = a - 1 if adam else 2 * a - 1
    out = {f"init:{k}": 0.0 for k in ("Win", "W1", "W2", "wout")}
    out |= {"hp:lr/Win": 0.0, "hp:lr/wout": 0.0, "hp:lr/W1": hidden, "hp:lr/W2": hidden}
    if adam:
        out |= {"hp:eps/Win": 0.0, "hp:eps/wout": 0.0, "hp:eps/W1": -a, "hp:eps/W2": -a}
    if mult:
        out["hp:mult"] = -a
    else:
        out["init:W2"] = -a
        out["hp:lr/W2"] -= a if adam else 2 * a
        if adam:
            out["hp:eps/W2"] += a       # gradient of the absorbed W2 carries gamma no longer
    out["_column"] = "paper"
    out["_source"] = "paper table (docs/papers/completep.md Table 1 / depthwise.md [L:1950]), not an engine output"
    return out


_ARCHS = {"mlp2": {}, "mlp2_mult": {"mult": True}, "mlp2_gain": {"gain": True},
          "mlp2_gain_mult": {"gain": True, "mult": True}, "mlp1": {"branch": 1},
          "mlp1_mult": {"branch": 1, "mult": True}}
_RUNS = {f"{arch}_{opt}": (opt, kwargs) for arch, kwargs in _ARCHS.items() for opt in ("sgd", "adam")}
_PAPER = {f"depthmup_{gauge}_{opt}": (opt, gauge == "mult") for gauge in ("mult", "absorbed")
          for opt in ("sgd", "adam")}
_BASE = {"base": {"depth": DEPTH}, "symbol": "depth"}

AUTOP_RUNS = {name: {"program": autop_program(opt, **kwargs), "kwargs": _BASE} for name, (opt, kwargs) in _RUNS.items()}
AUTOP_RUNS |= {name: {"program": autop_program(opt, mult=mult), "kwargs": _BASE}
               for name, (opt, mult) in _PAPER.items()}


def engine_tables():
    from ..engine_side import guarded

    out = {name: guarded(lambda: engine_table(opt, **kwargs)) for name, (opt, kwargs) in _RUNS.items()}
    return out | {name: depthmup_table(opt, mult) for name, (opt, mult) in _PAPER.items()}
