"""Graphs probing weight reuse and degenerate first steps, for the Tensor Programs limit checks
(`tensor_engine.tp`, `tensor_engine.provenance`, experiments/tp_*.py).

"""
from tensor_engine.objectives import CROSS_ENTROPY
from fractions import Fraction

from tensor_engine import Chain, Graph, Mono
from tensor_engine.calculus import Kronecker


def mlp_zero_readout() -> Graph:
    """muP's zero-init readout: the hidden layers get no gradient at the first step."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu", name="h0")
    h = g.act(g.linear(h, n, "W_h1"), "relu", name="h1")
    g.loss(g.linear(h, d_out, "W_out", zero_init=True), CROSS_ENTROPY)
    return g


def dense_tanh_mlp(hidden_bias: bool = False) -> Graph:
    """A dense input through odd activations: every matrix reads a derived diffuse law (`capture.Law`). ``hidden_bias``:
    a bias (a growing vector) on the second hidden layer's input to tanh."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in, encoding="dense"), n, "W_in"), "tanh", name="h0")
    h = g.linear(h, n, "W_h1")
    h = g.act(g.bias(h, "b_h1") if hidden_bias else h, "tanh", name="h1")
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    return g


def mlp_looped() -> Graph:
    """One hidden matrix applied twice (weight reuse across depth, as in looped / universal nets)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu", name="h0")
    h = g.act(g.linear(h, n, "W_h"), "relu", name="h1")
    h = g.act(g.linear(h, n, "W_h2", shared="W_h"), "relu", name="h2")
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    return g


def mlp_autoencoder_tied() -> Graph:
    """A weight and its transpose in sequence (tied encoder/decoder): W^T W x is coherent at init."""
    g = Graph()
    d_in, n, m, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("code", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h0")
    z = g.act(g.linear(h, m, "W_enc"), "tanh", name="code_act")
    h2 = g.linear(z, n, "W_dec", shared="W_enc")
    g.loss(g.linear(g.act(h2, "tanh", name="h2"), d_out, "W_out"), CROSS_ENTROPY)
    return g


def mlp_autoencoder_tied_back() -> Graph:
    """`mlp_autoencoder_tied` read back through W_in's transpose: W_in's own rows reach that use through the Z-dot
    site W_dec."""
    g = Graph()
    d_in, n, m, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("code", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h0")
    z = g.act(g.linear(h, m, "W_enc"), "tanh", name="code_act")
    h2 = g.act(g.linear(z, n, "W_dec", shared="W_enc"), "tanh", name="h2")
    y = g.act(g.linear(h2, d_in, "W_back", shared="W_in"), "tanh", name="y2")
    g.loss(g.linear(y, d_out, "W_out"), CROSS_ENTROPY)
    return g


def attention_graph(shared_qk: bool = False, zero_out: bool = False, scale_heads: bool = True,
                    cross: bool = False) -> Graph:
    """A pre-norm transformer layer (residual adds, depth fixed) with options:
    ``shared_qk``: keys use the query projection (Reformer's shared-QK attention);
    ``zero_out``: zero-initialised attention output projection;
    ``cross``: keys and values come from a second, independent input, the position index embedded by its
    own matrix (cross-attention)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads = g.dim("heads", width=1) if scale_heads else g.dim("heads")
    head_dim = g.dim("head_dim") if scale_heads else g.dim("head_dim", width=1)
    d_ff = g.dim("d_ff", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln_attn")
    src = a
    if cross:
        positions = g.input("positions", g.dim("ctx"), encoding="position_index")
        src = g.norm(g.linear(positions, d, "embed_src"), "ln_src")
    q = g.linear(a, (heads, head_dim), "W_q")
    k = g.linear(src, (heads, head_dim), "W_k", shared="W_q" if shared_qk else None)
    v = g.linear(src, (heads, head_dim), "W_v")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.attend(g.softmax(scores, "probs"), v, "attn")
    h = g.add(h, g.linear(g.reshape(o, (d,), "merge"), d, "W_o", zero_init=zero_out), "res_attn")
    m = g.norm(h, "ln_mlp")
    h = g.add(h, g.linear(g.act(g.linear(m, d_ff, "W_up"), "gelu", name="act"), d, "W_down"), "res_mlp")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def mlp_unequal_sides() -> Graph:
    """A tanh MLP through two growing dims: W_up writes two (fan-out r^2) from one, W_down reads them back."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    a, b = g.dim("a", width=1), g.dim("b", width=1)
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h0")
    h = g.act(g.linear(h, (a, b), "W_up"), "tanh", name="h1")
    h = g.act(g.linear(h, n, "W_down"), "tanh", name="h2")
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    return g


def attention_growing_heads_and_dim() -> Graph:
    """Attention whose heads and head dim both grow: each head's score is a moment over the growing head dim with LLN
    limit zero, its CLT fluctuation a growing output (one per head); W_o's fan-in grows like width^2."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim", width=1)
    a = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    q, k, v = (g.linear(a, (heads, head_dim), name) for name in ("W_q", "W_k", "W_v"))
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.attend(g.softmax(scores, "probs"), v, "attn")
    g.loss(g.linear(g.norm(g.linear(o, d, "W_o"), "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def executor_features(mask: str = "none") -> Graph:
    """An attention block exercising what the executor declares rather than infers: a stream repeated
    along its own depth axis (depth_outer), a position-index input, a softmax ``mask`` and a randomly
    initialised bias (on the values)."""
    g = Graph()
    vocab, d, ctx = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ctx")
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    x = g.add(g.linear(g.input("tokens", vocab), d, "embed"),
              g.linear(g.input("positions", ctx, encoding="position_index"), d, "pos_embed"), "embed+pos")
    h = g.stream(x, "stream", depth=Mono.of(depth_outer=1))
    a = g.norm(h, "ln_attn")
    q, k = g.linear(a, (heads, head_dim), "W_q"), g.linear(a, (heads, head_dim), "W_k")
    v = g.bias(g.linear(a, (heads, head_dim), "W_v"), "b_v", zero_init=False)
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.attend(g.softmax(scores, "probs", mask=mask), v, "attn")
    h = g.residual(h, g.linear(g.reshape(o, (d,), "merge"), d, "W_o"), "res_attn")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def unit(build, tensor: str):
    """Unit scaling: require ``tensor`` to be exactly unit scale at init (a binding init constraint)."""
    def make() -> Graph:
        g = build()
        g.require_unit(g.tensors[tensor])
        return g
    return make


def tied_through_projection() -> Graph:
    """A tied head reading its embedding only through a square projection and a nonlinearity (no residual path):
    Z^{W e} is independent of e's coordinates in the limit, so the head's init contraction is CLT, not coherent."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    e = g.linear(g.input("tokens", vocab), d, "embed")
    h = g.act(g.linear(e, d, "W_proj"), "gelu", name="h")
    g.loss(g.linear(h, vocab, "unembed", shared="embed", scale=None, free_axes=("width",)), CROSS_ENTROPY)
    return g


def lora_block(rank_dim: str = "rank") -> Graph:
    """LoRA on one frozen base matrix: a frozen input matrix, a frozen square base W plus a zero-init adapter B A of
    fixed rank, a frozen readout. A's fan-out is the rank (fixed), so A x is a fixed-dimension CLT output."""
    g = Graph()
    d_in, hidden, rank, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim(rank_dim), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), hidden, "W_in"), "relu", name="h")
    adapter = g.linear(g.linear(h, rank, "A"), hidden, "B", zero_init=True)
    y = g.act(g.add(g.linear(h, hidden, "W"), adapter, "sum"), "relu", name="y")
    g.loss(g.linear(y, d_out, "W_out"), CROSS_ENTROPY)
    g.freeze("W_in", "W", "W_out")
    return g


def lora_stack(pretrained=None) -> Graph:
    """A residual stack (one representative block) of tanh(W_up + B_up A_up) -> W_down + B_down A_down between a frozen
    embedding and a frozen unembedding, the base frozen as ``pretrained`` (`Graph.freeze`): the later blocks' A read
    a stream the earlier adapters changed."""
    g = Graph()
    vocab, d, rank = g.dim("vocab"), g.dim("d_model", width=1), g.dim("rank")

    def adapted(x, name):
        a = g.linear(x, rank, name + "_A")
        return g.add(g.linear(x, d, name), g.linear(a, d, name + "_B", zero_init=True), name + "_sum")

    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    u = g.act(adapted(g.norm(h, "ln", gain=False), "W_up"), "tanh", name="u")
    h = g.residual(h, adapted(u, "W_down"), "res", scale=Mono.of(depth=-1))
    g.loss(g.linear(g.norm(h, "ln_f", gain=False), vocab, "unembed"), CROSS_ENTROPY)
    g.freeze("embed", "W_up", "W_down", "unembed", pretrained=pretrained)
    return g


def grouped_heads() -> Graph:
    """Per-head matrices with the heads growing with the width and a fixed head size (Kimi's per-head projections): a
    broadcast stack (every head reads the stream), an elementwise gate, a batched stack (each head its own block), the
    heads merged into the stream: the members are fixed-size matrices and the stack's group grows."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim, merged = g.dim("heads", width=1), g.dim("head_dim"), g.dim("merged", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    q = g.act(g.grouped(g.norm(h, "ln"), heads, head_dim, "W_q"), "silu", "q_act")
    o = g.reshape(g.grouped(q, heads, head_dim, "W_block"), (merged,), "merge")
    h = g.add(h, g.linear(o, d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def lerp_offset() -> Graph:
    """An hourglass-style skip: a learned per-channel interpolation between the stream and a tanh branch of it, then a fixed
    offset (AdaNorm's ``1 + scale``)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    u = g.act(g.linear(g.norm(h, "ln"), d, "W"), "tanh", "u")
    y = g.offset(g.lerp(h, u, "skip", "fac", dims=(d,)), "shifted", value=0.5)
    g.loss(g.linear(g.norm(y, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def shared_kv_attention() -> Graph:
    """Multi-query attention with width in the number of query heads: one fixed-size key and value shared by every head
    (`expand` into a growing axis of copies), so the gradient of the shared key / value sums over the growing heads."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln_attn")
    q = g.linear(a, (heads, head_dim), "W_q")
    k = g.expand(g.linear(a, head_dim, "W_k"), (heads, head_dim), "k_shared", new=(0,))
    v = g.expand(g.linear(a, head_dim, "W_v"), (heads, head_dim), "v_shared", new=(0,))
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.attend(g.softmax(scores, "probs"), v, "attn")
    h = g.add(h, g.linear(g.reshape(o, (d,), "merge"), d, "W_o"), "res_attn")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def diluted_tied_head(block_scale: Mono | None = None) -> Graph:
    """Gemma's shape: a tied embedding scaled by sqrt(d) beside a block's output (times ``block_scale``), through a
    gainless final norm into its tied head with no free multiplier: the head's input carries the embedding's own rows
    at a fraction of its scale."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed", scale=Mono.of(width=Fraction(1, 2)))
    y = g.linear(g.act(g.linear(g.norm(h, "ln", gain=False), d, "W"), "relu", name="a"), d, "W2",
                 **({} if block_scale is None else {"scale": block_scale}))
    g.loss(g.linear(g.norm(g.add(h, y, "s"), "ln_f", gain=False), vocab, "head", shared="embed"), CROSS_ENTROPY)
    return g


def tied_depth_writes(prefix: str = "", writes: int = 1, final_norm: bool = True, tied: bool = True,
                      in_block: tuple[bool, ...] | bool = False) -> Graph:
    """An independent stream U x and ``writes`` residual writes of a tied embedding's token row per block, repeated over
    L blocks, read by the tied head (through a final norm). A write's rows are looked up before the stream, so every
    block writes the same rows, or, ``in_block`` (per write, or for all), inside each block, so each block writes its
    own copy (a write looked up before the stream comes first: it declares the parameter). ``prefix`` renames every
    tensor and parameter."""
    inside = in_block if isinstance(in_block, tuple) else (in_block,) * writes
    g = Graph()
    vocab, d, feat = g.dim("vocab"), g.dim("d", width=1), g.dim("feat")
    tokens = g.input(prefix + "tokens", vocab)

    def lookup(i):
        return g.linear(tokens, d, f"{prefix}embed{i or ''}", shared=prefix + "embed" if i else None)

    rows = [None if inside[i] else lookup(i) for i in range(writes)]
    s = g.stream(g.linear(g.input(prefix + "x", feat), d, prefix + "U"), prefix + "st", depth=Mono.of(depth=1))
    for i in range(writes):
        s = g.residual(s, lookup(i) if inside[i] else rows[i], f"{prefix}r{i}", scale=Mono())
    x = g.norm(s, prefix + "ln_f", gain=False) if final_norm else s
    head = {"shared": prefix + "embed", "scale": None} if tied else {}
    g.loss(g.linear(x, vocab, prefix + "head", **head), CROSS_ENTROPY)
    return g


# Shampoo2 with its root refreshed every step: matched memory (`Kronecker.matched_memory`)
SHAMPOO2_EVERY_STEP = Chain(Kronecker(Fraction(1, 2), Fraction(1, 2), every=1), "shampoo2 every step")
