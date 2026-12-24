"""Batch size at a fixed data budget: B halves while the steps T double. A 3-layer ReLU MLP (width 16, fresh batch per
step, mean squared loss on a held-out batch at the end) under SGD, heavy-ball SGD, Adam, Lion, Muon and AdamW, with one
shared hyperparameter of each kind, momentum rates written as r = 1 - beta.

Sign: AutoP solves in b = 1/B, so every exponent in both columns is in b; the exponent in B is its NEGATION. The
engine's batch exponents are negated to match.

Conventions: updates are written as the engine executes them (bias-corrected Adam; heavy ball m <- beta m + g,
undamped; Lion's argument b1 m + (1 - b1) g with its second rate advancing m; Muon's Nesterov sum, quintic
Newton-Schulz on G / (||G|| + eps), no shape scaling; torch-AdamW decay p <- p - lr (u + wd p), `adamw_indep` the same
step with the decay rate lam = lr wd independent). The engine reads `TrainingScale.noise_dominated` (the user asserts
both ends are noise-dominated) with the duration exponent at its matched horizon; data are independent of the budget, so
its token exponents do not enter. AutoP judges the traced loop at its steady state and reads float targets as having a
nonzero mean. AutoP's two `pow` misses for Adam come from the bias correction as written here (same exponents and
meets=True without it, and on AutoP's own optax Adam).
"""
from fractions import Fraction

D_IN, WIDTH, B_EVAL = 8, 16, 4
BASE, SCALED = {"B": 8, "T": 4}, {"B": 4, "T": 8}
NS = (3.4445, -4.7750, 2.0315)      # tensor_engine.newton_schulz's quintic, five steps
HP = {"sgd": ("lr",), "sgdm": ("lr", "r1"), "adam": ("lr", "r1", "r2", "eps"), "lion": ("lr", "r1", "r2"),
      "muon": ("lr", "r1", "eps"), "adamw": ("lr", "r1", "r2", "eps", "wd"),
      "adamw_indep": ("lr", "r1", "r2", "eps", "wd")}
VALUES = {"lr": 1e-2, "r1": 0.1, "r2": 0.05, "eps": 1e-8, "wd": 0.1}


def autop_program(opt):
    def program_at(sizes):
        import jax
        import jax.numpy as jnp
        import numpy as np

        B, T = sizes["B"], sizes["T"]
        keys = jax.random.split(jax.random.PRNGKey(0), 3)
        params = {"W0": jax.random.normal(keys[0], (WIDTH, D_IN)), "W1": jax.random.normal(keys[1], (WIDTH, WIDTH)),
                  "wout": jax.random.normal(keys[2], (1, WIDTH))}
        rng = np.random.default_rng(1)
        data = {"x": rng.standard_normal((T, B, D_IN)).astype(np.float32),
                "y": rng.standard_normal((T, B, 1)).astype(np.float32),
                "xe": rng.standard_normal((B_EVAL, D_IN)).astype(np.float32),
                "ye": rng.standard_normal((B_EVAL, 1)).astype(np.float32)}
        hp = {k: np.float32(VALUES[k]) for k in HP[opt]}

        def orthogonalise(g, eps):
            x = g / (jnp.sqrt(jnp.sum(g ** 2)) + eps)
            tall = x.shape[0] > x.shape[1]
            x = x.T if tall else x
            a, b, c = NS
            for _ in range(5):
                s = x @ x.T
                x = a * x + (b * s + c * s @ s) @ x
            return x.T if tall else x

        def fn(params, data, hp):
            def loss(p, x, y):
                h = jax.nn.relu(x @ p["W0"].T)
                h = jax.nn.relu(h @ p["W1"].T)
                return jnp.mean((h @ p["wout"].T - y) ** 2)

            def step(carry, xy):
                p, m, v, t = carry
                g = jax.grad(loss)(p, *xy)
                new, nm, nv = {}, dict(m), dict(v)
                for k in p:
                    if opt == "sgd":
                        u = g[k]
                    elif opt == "sgdm":
                        nm[k] = (1 - hp["r1"]) * m[k] + g[k]
                        u = nm[k]
                    elif opt == "lion":
                        u = jnp.sign(m[k] + hp["r1"] * (g[k] - m[k]))
                        nm[k] = m[k] + hp["r2"] * (g[k] - m[k])
                    elif opt == "muon":
                        nm[k] = (1 - hp["r1"]) * m[k] + g[k]
                        u = orthogonalise(g[k] + (1 - hp["r1"]) * nm[k], hp["eps"])
                    else:
                        nm[k] = m[k] + hp["r1"] * (g[k] - m[k])
                        nv[k] = v[k] + hp["r2"] * (g[k] ** 2 - v[k])
                        c1, c2 = 1 - (1 - hp["r1"]) ** (t + 1), 1 - (1 - hp["r2"]) ** (t + 1)
                        u = (nm[k] / c1) / (jnp.sqrt(nv[k] / c2) + hp["eps"])
                    new[k] = p[k] - hp["lr"] * u
                    if opt == "adamw":
                        new[k] = new[k] - hp["lr"] * hp["wd"] * p[k]
                    elif opt == "adamw_indep":
                        new[k] = new[k] - hp["wd"] * p[k]
                return (new, nm, nv, t + 1.0), None

            zeros = {k: jnp.zeros_like(x) for k, x in params.items()}
            (p, _, _, _), _ = jax.lax.scan(step, (params, zeros, dict(zeros), jnp.float32(0.0)), (data["x"], data["y"]))
            return loss(p, data["xe"], data["ye"])

        return fn, (params, data, hp)

    return program_at


def run(opt):
    return {"program": autop_program(opt), "kwargs": {"base": BASE, "symbol": "b", "scaled": SCALED}}


# engine run -> the AutoP program it is compared with
PROGRAM = {"sgd": "sgd", "sgd_default_mismatch": "sgd", "sgdm": "sgdm", "adam": "adam", "lion": "lion",
           "lion_slow": "lion", "muon": "muon", "muon_slow": "muon", "adamw": "adamw", "adamw_indep": "adamw_indep"}
_FIXED = "memory-class convention: the shipped {} descriptor holds its momentum fixed on the run (`{}_slow`: slow)"
NOTES = {"sgd_default_mismatch": ("_mismatch", "descriptor mismatch: the engine's shipped SGD is heavy ball with slow "
                                  "memory, AutoP's program is plain SGD"),
         "lion": ("_memory", _FIXED.format("LION", "lion")), "muon": ("_memory", _FIXED.format("MUON", "muon"))}
AUTOP_RUNS = {name: run(opt) for name, opt in PROGRAM.items()}


def engine_tables():
    import torch
    from torch import nn

    from tensor_engine import ADAM, LION, MSE, MUON, SGD, Chain, Elementwise, Orthogonal, TrainingScale, derive_for
    from tensor_engine import parameterize, trace
    from tensor_engine.calculus import Identity, MemoryClass
    from tensor_engine.sde import parameter_schedules

    from ..engine_side import exponent, guarded

    class MLP(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.W0 = nn.Linear(D_IN, width, bias=False)
            self.W1 = nn.Linear(width, width, bias=False)
            self.wout = nn.Linear(width, 1, bias=False)

        def forward(self, x):
            return self.wout(torch.relu(self.W1(torch.relu(self.W0(x)))))

    x = torch.randn(BASE["B"], D_IN)
    traced = trace(MLP, lambda m: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
    optimizers = {
        "sgd": Chain(Identity(memory_class=MemoryClass.FIXED), "sgd"),      # no momentum: nothing to hold on the run
        "sgd_default_mismatch": SGD,      # the shipped descriptor, slow memory, read against the plain step
        "sgdm": SGD, "adam": ADAM, "lion": LION,
        "lion_slow": Chain(Elementwise(damped=False, memory_class=MemoryClass.SLOW), "lion"),
        "muon": MUON, "muon_slow": Chain(Orthogonal(memory_class=MemoryClass.SLOW), "muon"),
        "adamw": ADAM, "adamw_indep": ADAM}
    fields = {"lr": "lr", "eps": "eps", "r1": "one_minus_beta1", "r2": "one_minus_beta2", "wd": "weight_decay"}

    def shared(values):
        distinct = set(values)
        return distinct.pop() if len(distinct) == 1 else f"leaves differ: {values}"

    def negate(value):
        return -value + 0.0 if isinstance(value, float) else value

    def derive(name):
        optimizer = optimizers[name]
        d = derive_for(traced.graph, optimizer)

        def rules_at(gamma):
            return parameterize(d, optimizer, training=TrainingScale.noise_dominated(duration_exponent=gamma))

        unasserted = rules_at(None)
        lr = unasserted["W1.weight"].lr
        gamma = getattr(lr, "matched_horizon", None)
        rules = rules_at(Fraction(0) if gamma is None else gamma)

        def column(rules, key):
            if key == "wd" and name == "adamw_indep":
                return shared([negate(exponent(r.lr + r.weight_decay, "batch")) for r in rules.values()])
            return shared([negate(exponent(getattr(r, fields[key]), "batch")) for r in rules.values()])

        out = {f"init:{p.split('.')[0]}": negate(exponent(r.init_std, "batch")) for p, r in rules.items()}
        out.update({f"hp:{key}": column(rules, key) for key in HP[PROGRAM[name]]})
        out["_sign"] = "both columns are exponents in b = 1/B; the B exponent is the negation"
        out["_duration"] = f"gamma_D unasserted: lr = {lr}; table rendered at gamma_D = {gamma}"
        if gamma is not None:
            other = rules_at(Fraction(0))
            out["_gamma_check"] = "batch exponents at gamma_D = 0 " + ("equal" if all(
                column(other, key) == out[f"hp:{key}"] for key in HP[PROGRAM[name]]) else "DIFFER")
        schedule = parameter_schedules(d, optimizer,
                                       TrainingScale.noise_dominated(duration_exponent=gamma))["W1.weight"]
        out["_assumes"] = ", ".join(a.name for a in schedule.assumes) or "none"
        if name in NOTES:
            key, note = NOTES[name]
            out[key] = note
        return out

    return {name: guarded(lambda name=name: derive(name)) for name in optimizers}
