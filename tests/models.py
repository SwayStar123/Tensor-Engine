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


def deep_transformer(branch_scale=None, qk_norm: bool = True, scale_heads: bool = True, biases: bool = False,
                     tied: bool = False) -> Graph:
    """Width- and depth-scaled pre-norm transformer: one representative layer repeated L times.

    ``branch_scale=None`` lets the engine derive the residual branch multiplier;
    pass e.g. ``Mono.of(depth="-1/2")`` to impose alpha = 1/2. ``tied`` shares the embedding
    matrix with the output head (used transposed, with an engine-derived multiplier).
    """
    from tensor_engine import Mono
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads = g.dim("heads", width=1) if scale_heads else g.dim("heads")
    head_dim = g.dim("head_dim") if scale_heads else g.dim("head_dim", width=1)
    d_ff = g.dim("d_ff", width=1)

    def lin(x, out, name):
        y = g.linear(x, out, name)
        return g.bias(y, "b_" + name[2:] if name.startswith("W_") else name + "_b") if biases else y

    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    a = g.norm(h, "ln_attn")
    q, k, v = (lin(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    if qk_norm:
        q = g.norm(q, "q_norm", over=(head_dim,), gain_dims=(head_dim,))
        k = g.norm(k, "k_norm", over=(head_dim,), gain_dims=(head_dim,))
    # Attention's scale normalises a per-head dot product: free in width, not in depth.
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.attend(g.softmax(scores, "probs"), v, "attn")
    h = g.residual(h, lin(g.reshape(o, (d,), "merge"), d, "W_o"), "res_attn", scale=branch_scale)
    m = g.norm(h, "ln_mlp")
    u = g.act(lin(m, d_ff, "W_up"), "gelu", name="act")
    h = g.residual(h, lin(u, d, "W_down"), "res_mlp", scale=branch_scale)
    if tied:
        g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed", shared="embed", scale=None, free_axes=("width",)))
    else:
        g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


def attention_block(output: str = "plain", unit: bool = False) -> Graph:
    """One pre-norm attention block over a growing number of positions (seq axis).

    output: "plain" (attention output straight into W_o), "scaled" (times a free multiplier
    allowed to depend on sequence length), or "norm" (RMSNorm on the attention output).
    unit: require the tensor entering W_o to be exactly unit scale at init (unit scaling).
    """
    from tensor_engine import Mono
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    if output == "scaled":
        o = g.scale(o, name="attn_scale", free_axes=("seq",))
    elif output == "norm":
        o = g.norm(o, "attn_norm", gain=False)
    if unit:
        g.require_unit(o)
    h = g.add(h, g.linear(o, d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g
