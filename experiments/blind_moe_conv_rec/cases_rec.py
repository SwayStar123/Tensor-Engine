"""Recurrence cases: the matrix-state linear recurrence S_t = S_{t-1} + k_t v_t^T, o_t = S_t^T q_t (causal linear
attention: `delta_rule` without erasure, decay or write gate) and the delta rule proper
S_t = (I - k_t k_t^T) S_{t-1} + k_t v_t^T on l2-normalised keys and queries."""
from __future__ import annotations

import torch

from tensor_engine import CROSS_ENTROPY, Graph, Mono
from tensor_engine.graph import DENSE


def recurrence_graph(erase: bool) -> Graph:
    """x -> h = W_in x -> q, k, v per head (q, k l2-normalised under erasure) -> the scan -> merged heads -> head.
    The erasing scan is built at a fixed sequence (the engine refuses its memory growing with a sequence axis)."""
    g = Graph() if erase else Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1), uses=Mono.of(seq=1))
    d, heads, dk, dv = g.dim("d", width=1), g.dim("heads"), g.dim("dk", width=1), g.dim("dv", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "W_in")
    q, k, v = (g.linear(h, (heads, dim), name) for name, dim in (("W_q", dk), ("W_k", dk), ("W_v", dv)))
    if erase:
        q = g.norm(q, "q", gain=False, over=(dk,), kind="l2")
        k = g.norm(k, "k", gain=False, over=(dk,), kind="l2")
    o = g.delta_rule(q, k, v, None, None, "o", erase=erase)
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "head"), CROSS_ENTROPY)
    return g


def recurrence_shapes(sizes) -> dict[str, tuple]:
    d, heads = sizes["d"], sizes["heads"]
    return {"W_in": (d, sizes["in"]), "W_q": (heads, sizes["dk"], d), "W_k": (heads, sizes["dk"], d),
            "W_v": (heads, sizes["dv"], d), "head": (sizes["out"], sizes["hv"])}


def recurrence_forward(w, x, erase: bool):
    """x (B, T, in) -> (logits (B, T, out), tensors). Without erasure the unrolled read
    o_t = sum_{s<=t} (q_t . k_s) v_s; with it the state recurrence, step by step."""
    t = {}
    t["W_in"] = x @ w["W_in"].T
    for name in ("W_q", "W_k", "W_v"):
        t[name] = torch.einsum("hkd,btd->bthk", w[name], t["W_in"])
    q, k, v = t["W_q"], t["W_k"], t["W_v"]
    if erase:
        t["q"], t["k"] = q, k = [z / z.norm(dim=-1, keepdim=True) for z in (q, k)]
        state = torch.zeros(x.shape[0], k.shape[2], k.shape[3], v.shape[3])
        outs = []
        for s in range(x.shape[1]):
            ks, vs = k[:, s], v[:, s]
            state = state - ks.unsqueeze(-1) * torch.einsum("bhk,bhkv->bhv", ks, state).unsqueeze(-2)
            state = state + ks.unsqueeze(-1) * vs.unsqueeze(-2)
            outs.append(torch.einsum("bhk,bhkv->bhv", q[:, s], state))
        t["o"] = torch.stack(outs, 1)
    else:
        scores = torch.einsum("bthk,bshk->bhts", q, k).tril()
        t["o"] = torch.einsum("bhts,bshv->bthv", scores, v)
    t["merge"] = t["o"].flatten(2)
    t["head"] = t["merge"] @ w["head"].T
    return t["head"], t
