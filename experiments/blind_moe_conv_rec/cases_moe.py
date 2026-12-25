"""Mixture-of-experts cases: MLP experts (`grouped`) under soft routing (a softmax over all experts) or normalised
top-k routing of sigmoid scores (`route`), the expert count its own scaling axis.

Each: the engine graph (public builders) and the plain-torch forward on effective weights, recording the graph's
tensors by name."""
from __future__ import annotations

import torch

from tensor_engine import CROSS_ENTROPY, Graph
from tensor_engine.graph import DENSE

TOP = 2


def moe_graph(kind: str, experts: int) -> Graph:
    """x -> h = W_in x -> experts v_e = down_e relu(up_e h), gate over h -> routed -> head."""
    g = Graph()
    d, ff = g.dim("d", width=1), g.dim("ff", width=1)
    members = g.dim("experts", base_size=experts, experts=1)
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "W_in")
    values = g.grouped(g.act(g.grouped(h, members, ff, "up"), "relu", "hidden"), members, d, "down")
    if kind == "soft":
        scores = g.feature_softmax(g.linear(h, members, "gate"), members, "scores")
        routed = g.route(scores, values, members, members, "routed", normalize=False)
    else:
        scores = g.act(g.linear(h, members, "gate"), "sigmoid", "scores")
        routed = g.route(scores, values, members, g.dim("topk", base_size=TOP), "routed", normalize=True)
    g.loss(g.linear(routed, g.dim("out"), "head"), CROSS_ENTROPY)
    return g


def moe_shapes(sizes) -> dict[str, tuple]:
    d, ff, members = sizes["d"], sizes["ff"], sizes["experts"]
    return {"W_in": (d, sizes["in"]), "up": (members, ff, d), "down": (members, d, ff), "gate": (members, d),
            "head": (sizes["out"], d)}


def moe_forward(w, x, kind: str):
    """x (B, 1, in) -> (logits (B, 1, out), tensors). Top-k: the TOP largest sigmoid scores per token, weights
    renormalised over the selected (the selection itself passes no gradient)."""
    t = {}
    t["W_in"] = x @ w["W_in"].T                                                   # (B, 1, d)
    t["up"] = torch.einsum("efd,bpd->bpef", w["up"], t["W_in"])
    t["hidden"] = torch.relu(t["up"])
    t["down"] = torch.einsum("edf,bpef->bped", w["down"], t["hidden"])
    t["gate"] = t["W_in"] @ w["gate"].T                                           # (B, 1, E)
    if kind == "soft":
        t["scores"] = torch.softmax(t["gate"], -1)
        weights = t["scores"]
    else:
        t["scores"] = torch.sigmoid(t["gate"])
        chosen = t["scores"].detach().topk(TOP, -1).indices
        mask = torch.zeros_like(t["scores"]).scatter(-1, chosen, 1.0)
        weights = t["scores"] * mask / (t["scores"] * mask).sum(-1, keepdim=True)
    t["routed"] = (weights.unsqueeze(-1) * t["down"]).sum(-2)
    t["head"] = t["routed"] @ w["head"].T
    return t["head"], t
