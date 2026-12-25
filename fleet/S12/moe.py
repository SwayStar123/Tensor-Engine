"""Shared MoE graph for the F200-S12 repros, built on the public `tensor_engine.Graph` only."""
import warnings
from tensor_engine import CROSS_ENTROPY, Graph, Mono

warnings.simplefilter("ignore")


def moe(router="sigmoid", N=4, k=2, k_axes=None, n_axes=None, normalize=True, eps=0.0, shared=True,
        selection_bias=False, top_mono=None, router_zero=False, tie_expert_to_shared=False, layers=1):
    """Embedding -> norm -> router (linear, activation) and SwiGLU experts -> top-k route (+ shared expert) -> unembed.
    k / N: reference sizes; k_axes / n_axes: how they grow; top_mono: a Mono top (reference k = ``k``)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    ff = g.dim("ff", width=1)
    experts = g.dim("experts", base_size=N, **({"experts": 1} if n_axes is None else n_axes))
    topk = None if top_mono is not None else g.dim("topk", base_size=k, **(k_axes or {}))
    h = g.linear(g.input("tokens", vocab), d, "embed")
    for layer in range(layers):
        s = str(layer or "")
        x = g.norm(h, f"ln{s}")
        logits = g.linear(x, experts, f"W_router{s}", zero_init=router_zero)
        scores = (g.feature_softmax(logits, experts, f"scores{s}") if router == "softmax"
                  else logits if router is None else g.act(logits, router, f"scores{s}"))
        gate = g.act(g.grouped(x, experts, ff, f"W_gate{s}"), "silu", f"gate{s}")
        up = g.grouped(x, experts, ff, f"W_up{s}")
        y = g.grouped(g.mul(gate, up, f"glu{s}"), experts, d, f"W_down{s}")
        kw = dict(top_base_size=k) if top_mono is not None else {}
        routed = g.route(scores, y, experts, top_mono if top_mono is not None else topk, f"routed{s}",
                         normalize=normalize, eps=eps, selection_bias=selection_bias, **kw)
        if shared:
            sff = g.dim(f"shared_ff{s}", width=1)
            sh = g.linear(g.act(g.linear(x, sff, f"W_shared_up{s}"), "silu", f"shared_h{s}"), d, f"W_shared_down{s}")
            routed = g.add(routed, sh, f"moe{s}")
        h = g.add(h, routed, f"res{s}")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def stated(d):
    return sorted(s.name for s in d.stated)
