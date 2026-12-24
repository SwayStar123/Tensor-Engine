"""Pair: AutoP's autop/examples/lora.py over width: h = relu(x W0^T), relu(h W1^T + alpha (h A^T) B^T), h wout, mean
squared loss, B = 4, rank 2; W0, W1 frozen; A, W0, W1, wout N(0, 1), B zero; A, B, wout trained by Adam (torch's form).

`adam` runs the example's own program; `sgd` is the same program under plain SGD (betas literals). alpha = 1 is a
literal of the engine's forward: the engine has no alpha hyperparameter (`_alpha` records its refusal of one), so
hp:alpha is reported as 0, the fixed literal. `adam_pretrained` / `sgd_pretrained`: the engine's `pretrained=` base
(trained previously with the same optimizer) against the same AutoP program, whose base is a fresh N(0, 1) draw.
Conventions: AutoP's gauge is its program as written (no multipliers); the engine's is the multiplier-free muP gauge.
"""
D_IN, RANK, B, STEPS = 8, 2, 4, 4
LEAVES = {"W0.weight": "W0", "W1.weight": "W1", "A.weight": "A", "B.weight": "B", "wout.weight": "wout"}


def example_program(sizes):
    from autop.examples.lora import program_at

    return program_at(sizes)


def sgd_program(sizes):
    """`autop.examples.lora.program_at` with its optimizer changed to plain SGD."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from autop.cases.mlp import opt_hp, opt_update
    from autop.examples.lora import TRAINED, program_at

    _, (params, data, _) = program_at(sizes)
    hp = {**opt_hp({k: params[k] for k in TRAINED}, "sgd"), "alpha": np.float32(1.0)}

    def fn(params, data, hp):
        frozen = {k: v for k, v in params.items() if k not in TRAINED}

        def loss(q):
            p = {**frozen, **q}
            h = jax.nn.relu(data["x"] @ p["W0"].T)
            h = jax.nn.relu(h @ p["W1"].T + hp["alpha"] * (h @ p["A"].T) @ p["B"].T)
            return jnp.mean((h @ p["wout"] - data["y"]) ** 2)

        def step(q, t):
            return opt_update("sgd", q, jax.grad(loss)(q), {}, hp, t)[0], None

        q, _ = jax.lax.scan(jax.jit(step), {k: params[k] for k in TRAINED}, jnp.arange(STEPS))
        return loss(q)

    return fn, (params, data, hp)


_KWARGS = {"base": {"width": 16}, "symbol": "width"}
AUTOP_RUNS = {name: {"program": program, "kwargs": _KWARGS}
              for name, program in (("adam", example_program), ("sgd", sgd_program),
                                    ("adam_pretrained", example_program), ("sgd_pretrained", sgd_program))}


def engine_tables():
    import torch
    from torch import nn

    from tensor_engine import ADAM, MSE, SGD, derive_for, parameterize, trace

    from ..engine_side import guarded, table

    class LoRA(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.W0 = nn.Linear(D_IN, width, bias=False)
            self.W1 = nn.Linear(width, width, bias=False)
            self.A = nn.Linear(width, RANK, bias=False)
            self.B = nn.Linear(RANK, width, bias=False)
            self.wout = nn.Linear(width, 1, bias=False)
            nn.init.zeros_(self.B.weight)
            self.W0.requires_grad_(False)
            self.W1.requires_grad_(False)

        def forward(self, x):
            h = torch.relu(self.W0(x))
            h = torch.relu(self.W1(h) + self.B(self.A(h)))
            return self.wout(h)

    x = torch.randn(B, D_IN)

    def traced_at(pretrained=None, free=None):
        return trace(LoRA, lambda m: (x,), widths=(16, 32), layouts={"x": "BF"}, objective=MSE,
                     pretrained=pretrained, free=free)

    def one(opt, pretrained):
        derivation = derive_for(traced_at(opt if pretrained else None).graph, opt)
        fields = ("init_std", "lr", "multiplier") + (("eps",) if opt is ADAM else ())
        out = table(parameterize(derivation, opt), "width", LEAVES, fields)
        out["hp:alpha"] = 0.0
        out["_issues"] = f"issues={derivation.issues} lazy={derivation.lazy()}"
        out["_alpha"] = str(guarded(lambda: traced_at(free={"B": ("width",)}) and {"refused": "accepted"})["refused"])
        return out

    return {name + suffix: guarded(lambda: one(opt, bool(suffix)))
            for name, opt in (("adam", ADAM), ("sgd", SGD)) for suffix in ("", "_pretrained")}
