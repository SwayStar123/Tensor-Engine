"""Pair: a residual mixture of E expert MLPs (AutoP's experiments/moe_experts/moe.py) over the experts E, at fixed
width.

h = relu(x W0^T), probs = softmax(h R^T), expert e: relu(h W1_e^T) W2_e^T, out = (h + mix) wout, mean squared loss over
B = 8. Soft: mix = sum_e probs_e y_e. Top-k (k = 2, fixed): softmax over the two selected logits, which the engine
writes as `route(probs, y, 2)` (the selected probabilities renormalised). Fresh batch per step, 4 steps, SGD or
bias-corrected Adam (torch's: eps on sqrt(v_hat)); betas are literals. Init std is the program's; both sides read
only exponents.
Conventions: AutoP judges the trained steady state, the engine its own first-step and maximal-update rules. Under SGD
AutoP's moe.py adds momentum; plain SGD here (the same rows).
"""
D_IN, N, B, K, STEPS = 8, 16, 8, 2, 4
LEAVES = {"W0.weight": "W0", "R.weight": "R", "W1e": "W1e", "W2e": "W2e", "wout.weight": "wout"}


def autop_program(routing, opt):
    def program_at(sizes):
        import jax
        import jax.numpy as jnp
        import numpy as np

        experts = sizes["experts"]
        keys = jax.random.split(jax.random.PRNGKey(0), 7)
        shapes = {"W0": (N, D_IN), "R": (experts, N), "W1e": (experts, 2 * N, N), "W2e": (experts, N, 2 * N),
                  "wout": (N,)}
        stds = {"W0": D_IN ** -0.5, "R": N ** -0.5, "W1e": N ** -0.5, "W2e": (2 * N) ** -0.5, "wout": N ** -0.5}
        params = {k: stds[k] * jax.random.normal(key, shapes[k]) for k, key in zip(shapes, keys)}
        data = {"x": jax.random.normal(keys[5], (STEPS, B, D_IN)), "y": jax.random.normal(keys[6], (STEPS, B))}
        hp = {"lr": {k: np.float32(1e-2) for k in params}}
        if opt == "adam":
            hp["eps"] = {k: np.float32(1e-8) for k in params}

        def fn(params, data, hp):
            def loss(p, x, y):
                h = jax.nn.relu(x @ p["W0"].T)
                logits = h @ p["R"].T
                u = jax.nn.relu(jnp.einsum("bd,efd->bef", h, p["W1e"]))
                values = jnp.einsum("bef,edf->bed", u, p["W2e"])
                if routing == "soft":
                    mix = jnp.einsum("be,bed->bd", jax.nn.softmax(logits, axis=-1), values)
                else:
                    top, index = jax.lax.top_k(logits, K)
                    chosen = jnp.take_along_axis(values, index[..., None], axis=1)
                    mix = jnp.einsum("bk,bkd->bd", jax.nn.softmax(top, axis=-1), chosen)
                return jnp.mean(((h + mix) @ p["wout"] - y) ** 2)

            def step(state, batch):
                p, m, v, t = state
                g = jax.grad(loss)(p, *batch)
                if opt == "sgd":
                    return ({k: p[k] - hp["lr"][k] * g[k] for k in p}, m, v, t + 1), None
                m = {k: 0.9 * m[k] + 0.1 * g[k] for k in p}
                v = {k: 0.99 * v[k] + 0.01 * g[k] ** 2 for k in p}
                c1, c2 = 1 - 0.9 ** (t + 1), 1 - 0.99 ** (t + 1)
                u = {k: (m[k] / c1) / (jnp.sqrt(v[k] / c2) + hp["eps"][k]) for k in p}
                return ({k: p[k] - hp["lr"][k] * u[k] for k in p}, m, v, t + 1), None

            zeros = {k: jnp.zeros_like(x) for k, x in params.items()}
            (trained, *_), _ = jax.lax.scan(step, (params, zeros, zeros, 0), (data["x"], data["y"]))
            return loss(trained, data["x"][0], data["y"][0])

        return fn, (params, data, hp)

    return program_at


AUTOP_RUNS = {f"{routing}_{opt}": {"program": autop_program(routing, opt),
                                   "kwargs": {"base": {"experts": 4}, "symbol": "experts"}}
              for routing in ("soft", "topk") for opt in ("sgd", "adam")}


def engine_tables():
    import torch
    from torch import nn

    from tensor_engine import ADAM, MSE, SGD, derive_for, parameterize, trace
    from ..engine_side import guarded, table

    global grouped_linear, route      # torch.fx records them as ops only where the forward finds them as globals
    from tensor_engine.primitives.grouped import grouped_linear
    from tensor_engine.primitives.route import route

    class MoE(nn.Module):
        def __init__(self, experts, routing):
            super().__init__()
            self.routing = routing
            self.W0 = nn.Linear(D_IN, N, bias=False)
            self.R = nn.Linear(N, experts, bias=False)
            self.W1e = nn.Parameter(torch.randn(experts, 2 * N, N) / N ** 0.5)
            self.W2e = nn.Parameter(torch.randn(experts, N, 2 * N) / (2 * N) ** 0.5)
            self.wout = nn.Linear(N, 1, bias=False)

        def forward(self, x):
            h = torch.relu(self.W0(x))
            probs = torch.softmax(self.R(h), -1)
            values = grouped_linear(torch.relu(grouped_linear(h, self.W1e)), self.W2e, batched=True)
            mix = (probs.unsqueeze(-1) * values).sum(-2) if self.routing == "soft" else route(probs, values, K)
            return self.wout(h + mix)

    x = torch.randn(B, D_IN)

    def one(routing, opt, fields):
        traced = trace(lambda experts: MoE(experts, routing), lambda m: (x,), None, {"x": "BF"},
                       axes={"experts": (4, 8)}, objective=MSE)
        derivation = derive_for(traced.graph, opt)
        out = table(parameterize(derivation, opt), "experts", LEAVES, fields)
        out["_stated"] = ", ".join(s.name for s in derivation.stated
                                   if any(w in s.name for w in ("rout", "expert", "spread", "key-count", "exposure")))
        out["_issues"] = f"issues={derivation.issues} lazy={derivation.lazy()}"
        return out

    out = {}
    for routing in ("soft", "topk"):
        out[f"{routing}_sgd"] = guarded(lambda: one(routing, SGD, ("init_std", "lr", "multiplier")))
        out[f"{routing}_adam"] = guarded(lambda: one(routing, ADAM, ("init_std", "lr", "multiplier", "eps")))
    return out
