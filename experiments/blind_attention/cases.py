"""The attention cases of the blind check, as engine graphs: x (dense, d_model) -> q, k, v -> scores -> softmax ->
attend -> merge -> W_o -> squared error. No engine code is changed; `rendered` reads the shipped model's constants."""
from __future__ import annotations

from fractions import Fraction

from tensor_engine import Graph, Mono, derive_for, parameterize
from tensor_engine.objectives import MSE
from tensor_engine.torch_model import GraphModel, Shape, _measuring_param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS
from tensor_engine.validate import _ratios_of

ONE = Mono()
CLASSES = 8


def graph(case: str) -> Graph:
    """sep: separate W_q, W_k, W_v, derived score scale, head_dim grows. fused: one W_qkv sliced in three.
    scaled: scores times head_dim^-1/2 (declared). unscaled: scores times 1 (declared). qknorm: RMS-normed q and k
    (no gain), derived scale. gqa: heads grow at fixed head_dim, keys and values on heads / 2 kv heads repeated.
    heads: heads grow at fixed head_dim, no grouping. rope: rotary q and k, derived scale. causal: sep under a causal
    mask (every other case: each query sees every key). headsnorm: heads with RMS-normed q and k."""
    g = Graph()
    d, m = g.dim("d_model", width=1), g.dim("classes")
    if case in ("gqa", "heads", "headsnorm"):
        heads, hd = g.dim("heads", width=1), g.dim("head_dim")
    else:
        heads, hd = g.dim("heads"), g.dim("head_dim", width=1)
    x = g.input("x", d, encoding="dense")
    if case == "fused":
        three = g.dim("three")
        qkv = g.linear(x, (three, heads, hd), "W_qkv")
        q, k, v = (g.slice(qkv, (heads, hd), c, select={0: (Fraction(i, 3), Fraction(i + 1, 3))})
                   for i, c in enumerate("qkv"))
    elif case == "gqa":
        kv = g.dim("kv", width=1)
        q = g.linear(x, (heads, hd), "W_q")
        k, v = (g.expand(g.linear(x, (kv, hd), f"W_{c}"), (heads, hd), f"{c}_rep", new=()) for c in "kv")
    else:
        q, k, v = (g.linear(x, (heads, hd), f"W_{c}") for c in "qkv")
    if case in ("qknorm", "headsnorm"):
        q, k = (g.norm(t, f"{c}_norm", gain=False, over=(hd,)) for t, c in ((q, "q"), (k, "k")))
    if case == "rope":
        q, k = (g.rope(t, f"{c}_rope", hd) for t, c in ((q, "q"), (k, "k")))
    if case == "scaled":
        scores = g.contract(q, k, over=hd, name="scores", scale=Mono.of(width=Fraction(-1, 2)))
    elif case == "unscaled":
        scores = g.contract(q, k, over=hd, name="scores", scale=ONE)
    else:
        scores = g.contract(q, k, over=hd, name="scores", scale=None, free_axes=("width",))
    o = g.reshape(g.attend(g.softmax(scores, "probs", mask="causal" if case == "causal" else "none"), v, "attn"), (d,), "merge")
    g.loss(g.linear(o, m, "W_o"), MSE)
    return g


def base(case: str, width: int) -> dict:
    """The shape at d_model = ``width``: 4 heads (head_dim grows) or head_dim 8 (heads grow; gqa: 2 q heads per kv)."""
    if case in ("gqa", "heads", "headsnorm"):
        out = {"d_model": width, "classes": CLASSES, "heads": width // 8, "head_dim": 8}
        return {**out, "kv": width // 16} if case == "gqa" else out
    out = {"d_model": width, "classes": CLASSES, "heads": 4, "head_dim": width // 4}
    return {**out, "three": 3} if case == "fused" else out


def rendered(case: str, optimizer, width: int, base_width: int):
    """The engine's derivation, rules and executed model at ``width`` (base constants at ``base_width``)."""
    g = graph(case)
    d = derive_for(g, optimizer, init_independent_of=("depth",))
    rules = parameterize(d, optimizer)
    model = GraphModel(g, d, rules, Shape(base(case, base_width), _ratios_of({"width": width // base_width}), {})).double()
    groups = {gr["name"]: gr["lr"] for gr in _measuring_param_groups(model, 1.0, DEFAULT_EPS, optimizer=optimizer,
                                                                     base_betas=DEFAULT_BETAS)}
    return g, d, rules, model, groups
