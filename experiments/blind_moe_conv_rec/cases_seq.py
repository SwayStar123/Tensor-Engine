"""Sequence cases the engine gives first-step constants for: a short depthwise convolution over positions
(`shortconv`) and block pooling with uniform weights (`pool` at zero logits: average pooling of r positions).

Each case: the engine graph (public builders), the plain-torch forward on effective weights, and the weight shapes."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from tensor_engine import CROSS_ENTROPY, Graph, Mono
from tensor_engine.graph import DENSE


def sequence_graph() -> Graph:
    return Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1), uses=Mono.of(seq=1))


# ----- shortconv: x -> W_in -> depthwise K-tap causal conv -> relu -> head, a loss per position -------------------
def shortconv_graph(act: str | None = "relu") -> Graph:
    g = sequence_graph()
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), g.dim("d", width=1), "W_in")
    h = g.shortconv(h, g.dim("taps"), "conv")
    if act:
        h = g.act(h, act, "a")
    g.loss(g.linear(h, g.dim("out"), "head"), CROSS_ENTROPY)
    return g


def shortconv_shapes(sizes) -> dict[str, tuple]:
    return {"W_in": (sizes["d"], sizes["in"]), "conv": (sizes["d"], sizes["taps"]), "head": (sizes["out"], sizes["d"])}


def shortconv_forward(w, x, act: str | None = "relu"):
    """x (B, T, in) -> logits (B, T, out): y_t[c] = sum_j conv[c, j] h_{t-j}[c], zero before the first position."""
    h = x @ w["W_in"].T
    taps = w["conv"].shape[1]
    y = sum(F.pad(h, (0, 0, j, 0))[:, :h.shape[1]] * w["conv"][:, j] for j in range(taps))
    if act:
        y = torch.relu(y)
    return y @ w["head"].T


# ----- average pooling of r positions: x -> W_in -> (W_v values, zero logits) -> block mean -> relu -> head -------
def pool_graph(act: str | None = "relu") -> Graph:
    g = sequence_graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "W_in")
    y = g.pool(g.linear(h, d, "W_v"), g.linear(h, d, "W_z", zero_init=True), g.dim("block"), "pooled")
    if act:
        y = g.act(y, act, "a")
    g.loss(g.linear(y, g.dim("out"), "head"), CROSS_ENTROPY)
    return g


def pool_shapes(sizes) -> dict[str, tuple]:
    d = sizes["d"]
    return {"W_in": (d, sizes["in"]), "W_v": (d, d), "W_z": (d, d), "pooled_bias": (sizes["block"], d),
            "head": (sizes["out"], d)}


def pool_forward(w, x, act: str | None = "relu"):
    """x (B, T, in) -> logits (B, T / r, out): per channel a softmax over each block of r positions of the logits
    W_z h + bias, weighting the values W_v h (uniform at the zero init: the block mean)."""
    h = x @ w["W_in"].T
    r = w["pooled_bias"].shape[0]
    blocks = h.shape[1] // r
    v = (h @ w["W_v"].T).unflatten(1, (blocks, r))
    z = (h @ w["W_z"].T).unflatten(1, (blocks, r)) + w["pooled_bias"]
    y = (torch.softmax(z, 2) * v).sum(2)
    if act:
        y = torch.relu(y)
    return y @ w["head"].T
