"""Small reference architectures used across tests."""
from tensor_engine import Graph


def mlp(depth: int = 2, act: str = "relu", biases: bool = True) -> Graph:
    """Input (fixed) -> `depth` hidden layers (width) -> output (fixed)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.input("x", d_in)
    for i in range(depth):
        name = "W_in" if i == 0 else f"W_h{i}"
        h = g.linear(h, n, name)
        if biases:
            h = g.bias(h, "b_in" if i == 0 else f"b_h{i}")
        h = g.act(h, act, name=f"h{i}")
    y = g.linear(h, d_out, "W_out")
    if biases:
        y = g.bias(y, "b_out")
    g.loss(y)
    return g


def transformer(n_layers: int = 2, scale_heads: bool = False, qk_norm: bool = False, glu: bool = False) -> Graph:
    """Pre-norm decoder block stack. Width grows either head_dim (default) or the number of heads.

    Attention's logit scale is a free multiplier: the engine derives it.
    """
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads = g.dim("heads", width=1) if scale_heads else g.dim("heads")
    head_dim = g.dim("head_dim") if scale_heads else g.dim("head_dim", width=1)
    d_ff = g.dim("d_ff", width=1)

    h = g.linear(g.input("tokens", vocab), d, "embed")   # one-hot tokens
    for l in range(n_layers):
        a = g.norm(h, f"ln_attn{l}")
        q = g.linear(a, (heads, head_dim), f"W_q{l}")
        k = g.linear(a, (heads, head_dim), f"W_k{l}")
        v = g.linear(a, (heads, head_dim), f"W_v{l}")
        if qk_norm:   # per-head norm, gain shared across heads
            q = g.norm(q, f"q_norm{l}", over=(head_dim,), gain_dims=(head_dim,))
            k = g.norm(k, f"k_norm{l}", over=(head_dim,), gain_dims=(head_dim,))
        scores = g.contract(q, k, over=head_dim, name=f"scores{l}", scale=None)   # scale derived
        o = g.attend(g.softmax(scores, f"probs{l}"), v, f"attn{l}")
        o = g.linear(g.reshape(o, (d,), f"merge{l}"), d, f"W_o{l}")
        h = g.add(h, o, f"res_attn{l}")

        m = g.norm(h, f"ln_mlp{l}")
        u = g.act(g.linear(m, d_ff, f"W_up{l}"), "silu" if glu else "gelu", name=f"act{l}")
        if glu:
            u = g.mul(u, g.linear(m, d_ff, f"W_gate{l}"), f"glu{l}")
        h = g.add(h, g.linear(u, d, f"W_down{l}"), f"res_mlp{l}")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g
