"""One pre-norm block (RMSNorm without gain, eps 1e-6; causal attention; exact GELU MLP at 4x width), token embedding,
final RMSNorm, untied readout, next-token cross-entropy meaned over batch and positions, under Adam (torch's: eps
outside the sqrt, bias correction, betas 0.9 / 0.99) with a learning rate and an eps per parameter.

Runs (width at 2 heads unless said): `literal` divides the logits by 1/sqrt(d_head) as written; `scaled` also
multiplies them by hp mult/attn; `unscaled` multiplies by mult/attn alone; `heads` grows the head count at d_head 16;
`qknorm` RMS-normalizes q and k per head (`qknorm_literal` without the multiplier);
`rope` rotates them; `fused` computes q, k and v with one weight.

`mult/attn` is the engine's `multiplier(scores, "attn")` marker, a factor it derives on top of the traced constant (a
constant moved by `Derivation.numeric_scales` would be reported as text).
Conventions that differ: AutoP judges at the training loop's steady state, the engine sizes eps at the smallest
gradient of its run. Every draw is N(0, 1); base constants are not compared.
"""
import math
import textwrap

V, S, B, STEPS = 16, 4, 4, 4
LEAVES = ("emb", "Wq", "Wk", "Wv", "Wo", "W1", "W2", "Wout")
FUSED = ("emb", "Wqkv", "Wo", "W1", "W2", "Wout")

# name -> (symbol, logit mode, extra keyword arguments of the block)
RUNS = {
    "literal": ("width", "literal", {}),
    "scaled": ("width", "scaled", {}),
    "unscaled": ("width", "unscaled", {}),
    "heads": ("heads", "scaled", {}),
    "qknorm": ("width", "scaled", {"qknorm": True}),
    "qknorm_literal": ("width", "literal", {"qknorm": True}),
    "rope": ("width", "scaled", {"rope": True}),
    "fused_literal": ("width", "literal", {"fused": True}),
    "fused": ("width", "scaled", {"fused": True}),
}


def shape_of(symbol, sizes):
    """(width, heads) at one size: 2 heads over the width, or heads of dimension 16."""
    return (sizes["width"], 2) if symbol == "width" else (16 * sizes["heads"], sizes["heads"])


def autop_program(symbol, mode, qknorm=False, rope=False, fused=False):
    def program_at(sizes):
        import jax
        import jax.numpy as jnp
        import numpy as np

        d, h = shape_of(symbol, sizes)
        dh = d // h
        names = FUSED if fused else LEAVES
        shapes = {"emb": (V, d), "Wq": (d, d), "Wk": (d, d), "Wv": (d, d), "Wqkv": (3 * d, d), "Wo": (d, d),
                  "W1": (4 * d, d), "W2": (d, 4 * d), "Wout": (V, d)}
        keys = jax.random.split(jax.random.PRNGKey(0), len(names))
        params = {k: jax.random.normal(key, shapes[k]) for k, key in zip(names, keys)}
        rng = np.random.default_rng(1)
        data = {"tok": rng.integers(0, V, (B, S)).astype(np.int32), "tgt": rng.integers(0, V, (B, S)).astype(np.int32)}
        hp = {"lr": {k: np.float32(1e-2) for k in names}, "eps": {k: np.float32(1e-8) for k in names}}
        if mode != "literal":
            hp["mult"] = {"attn": np.float32(1.0)}
        mask = np.tril(np.ones((S, S), bool))

        def fn(params, data, hp):
            def norm(x):
                return x / jnp.sqrt(jnp.mean(x ** 2, -1, keepdims=True) + 1e-6)

            def rotate(x):
                freqs = 10000.0 ** (-jnp.arange(0, dh, 2).astype(jnp.float32) / dh)
                angles = jnp.arange(S).astype(jnp.float32)[:, None] * freqs[None, :]
                c, s = jnp.cos(angles)[None, :, None, :], jnp.sin(angles)[None, :, None, :]
                a, b = x[..., : dh // 2], x[..., dh // 2:]
                return jnp.concatenate([a * c - b * s, b * c + a * s], -1)

            def loss(p):
                x = p["emb"][data["tok"]]
                z = norm(x)
                if fused:
                    q, k, v = jnp.split(z @ p["Wqkv"].T, 3, axis=-1)
                else:
                    q, k, v = z @ p["Wq"].T, z @ p["Wk"].T, z @ p["Wv"].T
                q, k, v = (t.reshape(B, S, h, dh) for t in (q, k, v))
                if qknorm:
                    q, k = norm(q), norm(k)
                if rope:
                    q, k = rotate(q), rotate(k)
                scores = jnp.einsum("bshd,bthd->bhst", q, k)
                if mode != "unscaled":
                    scores = scores * np.float32(1 / np.sqrt(dh))
                if mode != "literal":
                    scores = scores * hp["mult"]["attn"]
                weights = jax.nn.softmax(jnp.where(mask, scores, -1e9), axis=-1)
                x = x + jnp.einsum("bhst,bthd->bshd", weights, v).reshape(B, S, d) @ p["Wo"].T
                x = x + jax.nn.gelu(norm(x) @ p["W1"].T, approximate=False) @ p["W2"].T
                logp = jax.nn.log_softmax(norm(x) @ p["Wout"].T, -1)
                return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][..., None], -1))

            def step(state, t):
                p, m, v = state
                g = jax.grad(loss)(p)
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


AUTOP_RUNS = {
    name: {"program": autop_program(symbol, mode, **extra),
           "kwargs": {"base": {symbol: 64 if symbol == "width" else 4}, "symbol": symbol}}
    for name, (symbol, mode, extra) in RUNS.items()}


def engine_model(symbol, mode, qknorm=False, rope=False, fused=False):
    """The builder `trace` calls with the width (2 heads) or the head count (head dim 16)."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    from tensor_engine.frontend import multiplier

    class Block(nn.Module):
        def __init__(self, size):
            super().__init__()
            d, self.heads = shape_of(symbol, {symbol: size})
            dh = d // self.heads
            self.emb = nn.Embedding(V, d)
            self.norm1, self.norm2, self.norm3 = (nn.RMSNorm(d, eps=1e-6, elementwise_affine=False) for _ in range(3))
            if fused:
                self.qkv = nn.Linear(d, 3 * d, bias=False)
            else:
                self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))
            self.o = nn.Linear(d, d, bias=False)
            self.up, self.down = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)
            self.out = nn.Linear(d, V, bias=False)
            self.scale = 1.0 if mode == "unscaled" else 1 / math.sqrt(dh)
            self.register_buffer("blind", ~torch.ones(S, S, dtype=torch.bool).tril())
            if qknorm:
                self.q_norm, self.k_norm = (nn.RMSNorm(dh, eps=1e-6, elementwise_affine=False) for _ in range(2))
            if rope:
                self.register_buffer("freqs", 10000.0 ** (-torch.arange(0, dh, 2).float() / dh))

        def forward(self, tok):
            x = self.emb(tok)
            z = self.norm1(x)
            batch, seq, d = z.shape
            parts = self.qkv(z).chunk(3, dim=-1) if fused else (self.q(z), self.k(z), self.v(z))
            q, k, v = (part.reshape(batch, seq, self.heads, d // self.heads) for part in parts)
            if qknorm:
                q, k = self.q_norm(q), self.k_norm(k)
            q, k, v = (part.transpose(1, 2) for part in (q, k, v))
            if rope:
                angles = torch.outer(torch.arange(seq) * 1.0, self.freqs)
                angles = torch.cat((angles, angles), dim=-1)
                cos, sin = angles.cos(), angles.sin()
                q, k = (part * cos + torch.cat((-part[..., part.shape[-1] // 2:], part[..., :part.shape[-1] // 2]),
                                               dim=-1) * sin for part in (q, k))
            scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
            if mode != "literal":
                scores = multiplier(scores, "attn")
            weights = F.softmax(scores.masked_fill(self.blind, float("-inf")), dim=-1)
            x = x + self.o(torch.matmul(weights, v).transpose(1, 2).reshape(batch, seq, d))
            x = x + self.down(F.gelu(self.up(self.norm2(x))))
            return self.out(self.norm3(x))

    return Block


def engine_table(symbol, mode, qknorm=False, rope=False, fused=False):
    import torch

    from tensor_engine import ADAM, CROSS_ENTROPY, derive_for, parameterize, trace

    from ..engine_side import exponent, table

    tok = torch.randint(0, V, (B, S), generator=torch.Generator().manual_seed(0))
    build = engine_model(symbol, mode, qknorm, rope, fused)
    # RoPE: traced head dims 16 and 32
    sizes = (32, 64) if rope else (16, 32)
    traced = trace(lambda **at: build(at[symbol]), lambda m: (tok,), widths=None, layouts={"tok": "BT"},
                   axes={symbol: sizes if symbol == "width" else (2, 4)}, objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    names = {"emb": "emb.weight", "Wq": "q.weight", "Wk": "k.weight", "Wv": "v.weight", "Wqkv": "qkv.weight",
             "Wo": "o.weight", "W1": "up.weight", "W2": "down.weight", "Wout": "out.weight"}
    leaves = {names[leaf]: leaf for leaf in (FUSED if fused else LEAVES)}
    out = table(rules, symbol, leaves, ("init_std", "lr", "eps"))
    moved = {key: exponent(value, symbol) for key, value in derivation.numeric_scales.items()}
    if mode != "literal":
        out["hp:mult/attn"] = str(moved) if moved else exponent(derivation.factors["attn"], symbol)
    multipliers = {p: exponent(rules[p].multiplier, symbol) for p in leaves}
    out["_multipliers"] = (f"parameter multipliers {({p: e for p, e in multipliers.items() if e} or 'all 1')}; "
                           f"numeric_scales {moved or 'none'}; factors {dict(derivation.factors) or 'none'}")
    out["_stated"] = ", ".join(sorted({s.family or s.name for s in derivation.stated}))
    if derivation.issues:
        out["_issues"] = textwrap.shorten(str(derivation.issues), 900, placeholder=" ...")
    return out


def engine_tables():
    from ..engine_side import guarded

    return {name: guarded(lambda: engine_table(symbol, mode, **extra)) for name, (symbol, mode, extra) in RUNS.items()}
