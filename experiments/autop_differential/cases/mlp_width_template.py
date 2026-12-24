"""Template pair: a 3-layer ReLU MLP over width, mean-squared loss, under SGD and Adam (betas fixed, eps per leaf)."""
D_IN, D_OUT, B, STEPS = 8, 1, 4, 4
LEAVES = {"W0.weight": "W0", "W1.weight": "W1", "w.weight": "w"}


def autop_program(opt):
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
        if opt == "adam":
            hp["eps"] = {k: np.float32(1e-8) for k in params}

        def fn(params, data, hp):
            def loss(p):
                h = jax.nn.relu(data["x"] @ p["W0"].T)
                h = jax.nn.relu(h @ p["W1"].T)
                return jnp.mean((h @ p["w"].T - data["y"]) ** 2)

            def step(state, t):
                p, m, v = state
                g = jax.grad(loss)(p)
                if opt == "sgd":
                    return ({k: p[k] - hp["lr"][k] * g[k] for k in p}, m, v), None
                m = {k: 0.9 * m[k] + 0.1 * g[k] for k in p}
                v = {k: 0.99 * v[k] + 0.01 * g[k] ** 2 for k in p}
                c1, c2 = 1 - 0.9 ** (t + 1), 1 - 0.99 ** (t + 1)
                u = {k: (m[k] / c1) / (jnp.sqrt(v[k] / c2) + hp["eps"][k]) for k in p}
                return ({k: p[k] - hp["lr"][k] * u[k] for k in p}, m, v), None

            zeros = {k: jnp.zeros_like(x) for k, x in params.items()}
            (trained, _, _), _ = jax.lax.scan(step, (params, zeros, zeros), jnp.arange(STEPS))
            return loss(trained)

        return fn, (params, data, hp)

    return program_at


AUTOP_RUNS = {opt: {"program": autop_program(opt), "kwargs": {"base": {"width": 64}, "symbol": "width"}}
              for opt in ("sgd", "adam")}


def engine_tables():
    import torch
    from torch import nn

    from tensor_engine import ADAM, MSE, SGD, derive_for, parameterize, trace

    from ..engine_side import table

    class MLP(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.W0 = nn.Linear(D_IN, width, bias=False)
            self.W1 = nn.Linear(width, width, bias=False)
            self.w = nn.Linear(width, D_OUT, bias=False)

        def forward(self, x):
            return self.w(torch.relu(self.W1(torch.relu(self.W0(x)))))

    x = torch.randn(B, D_IN)
    traced = trace(MLP, lambda m: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
    out = {}
    for name, opt in (("sgd", SGD), ("adam", ADAM)):
        rules = parameterize(derive_for(traced.graph, opt), opt)
        fields = ("init_std", "lr", "multiplier") + (("eps",) if name == "adam" else ())
        out[name] = table(rules, "width", LEAVES, fields)
    return out
