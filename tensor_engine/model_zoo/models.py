"""Small reference architectures used across tests."""
from fractions import Fraction

from tensor_engine import Graph, Mono
from tensor_engine.buffers import AlibiSlopes
from tensor_engine.exponents import ONE
from tensor_engine.graph import DENSE, POSITION_INDEX


def mlp(depth: int = 2, act: str = "relu", biases: bool = True, zero_bias: bool = True) -> Graph:
    """Input (fixed) -> `depth` hidden layers (width) -> output (fixed). ``zero_bias=False``: biases may
    start at their maximal (unit) scale, as TP5's Table 3 lists them."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.input("x", d_in)
    for i in range(depth):
        name = "W_in" if i == 0 else f"W_h{i}"
        h = g.linear(h, n, name)
        if biases:
            h = g.bias(h, "b_in" if i == 0 else f"b_h{i}", zero_init=zero_bias)
        h = g.act(h, act, name=f"h{i}")
    y = g.linear(h, d_out, "W_out")
    if biases:
        y = g.bias(y, "b_out", zero_init=zero_bias)
    g.loss(y)
    return g


def mlp_with_positions() -> Graph:
    """A ReLU MLP whose weights' gradients sum over a ``positions`` axis: Adam's coherence couples width and positions
    (its hidden lr min(n^-1/2, sqrt(P)/n))."""
    g = Graph(positions=Mono.of(positions=1))
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu")
    h = g.act(g.linear(h, n, "W_h"), "relu")
    g.loss(g.linear(h, d_out, "W_out"))
    return g


def transformer(n_layers: int = 2, scale_heads: bool = False, qk_norm: bool = False, glu: bool = False,
                ff_axis: bool = False) -> Graph:
    """Pre-norm decoder block stack. Width grows either head_dim (default) or the number of heads. ``ff_axis``: d_ff
    grows on its own axis ``ffn``, so the MLP's projections are crossed fans (`solve._crossed_fans`).

    Attention's logit scale is a free multiplier: the engine derives it.
    """
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads = g.dim("heads", width=1) if scale_heads else g.dim("heads")
    head_dim = g.dim("head_dim") if scale_heads else g.dim("head_dim", width=1)
    d_ff = g.dim("d_ff", ffn=1) if ff_axis else g.dim("d_ff", width=1)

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
                     tied: bool = False, positions=None, stream: str = "prenorm",
                     logit_scale: bool = False, pos_embed: bool = False, modern: bool = False,
                     kv_groups: bool = False, tied_depth: bool = False, final_norm: bool = True) -> Graph:
    """Width- and depth-scaled pre-norm transformer: one representative layer repeated L times.

    ``branch_scale=None`` lets the engine derive the residual branch multiplier;
    pass e.g. ``Mono.of(depth="-1/2")`` to impose alpha = 1/2. ``tied`` shares the embedding
    matrix with the output head (used transposed, with an engine-derived multiplier).
    ``positions``: see `Graph`, e.g. ``Mono.of(positions=1)``.
    ``stream="normalized"``: nGPT's stream instead of pre-norm residuals: the stream stays at unit
    RMS, blocks read it directly, their outputs are normalised, and each block moves the stream by a
    learned per-channel step, h <- Norm(h + a (block(h) - h)); no final norm.
    ``logit_scale``: a learned per-vocab scale on the logits (nGPT's s_z).
    ``pos_embed``: a learned absolute position embedding added to the token embedding.
    ``modern``: RoPE on q and k (after QK-norm) and a SwiGLU MLP, as in Llama / Qwen3 / OLMo2
    (RMSNorm and no biases are the defaults).
    ``kv_groups``: grouped-query attention: K and V are projected to a fixed number of kv heads and repeated to the
    query heads (``Graph.expand``, as `repeat_interleave` in tensor_engine/model_zoo/torch_models.py `LlamaBlock`). With ``scale_heads``
    (the default) the repetition factor grows with width (GQA-muP's growing-repetition case, tests/references.py).
    ``tied_depth``: every block weight is shared by all L layers (`Graph.tie_depth`: a looped / universal transformer).
    ``final_norm=False``: the head reads the pre-norm stream directly (no ``ln_f``).
    """
    from tensor_engine import Mono
    g = Graph(positions=positions or Mono())
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads = g.dim("heads", width=1) if scale_heads else g.dim("heads")
    head_dim = g.dim("head_dim") if scale_heads else g.dim("head_dim", width=1)
    d_ff = g.dim("d_ff", width=1)

    def lin(x, out, name):
        y = g.linear(x, out, name)
        return g.bias(y, "b_" + name[2:] if name.startswith("W_") else name + "_b") if biases else y

    normalized = stream == "normalized"
    x = g.linear(g.input("tokens", vocab), d, "embed")
    if pos_embed:
        positions = g.input("positions", g.dim("ctx"), encoding=POSITION_INDEX)
        x = g.add(x, g.linear(positions, d, "pos_embed"), "embed+pos")
    h = g.stream(g.norm(x, "embed_norm", gain=False) if normalized else x, "stream", depth=Mono.of(depth=1))
    a = h if normalized else g.norm(h, "ln_attn")
    q = lin(a, (heads, head_dim), "W_q")
    if kv_groups:
        kv_heads = g.dim("kv_heads")
        k = g.expand(lin(a, (kv_heads, head_dim), "W_k"), (heads, head_dim), "k_rep", new=())
        v = g.expand(lin(a, (kv_heads, head_dim), "W_v"), (heads, head_dim), "v_rep", new=())
    else:
        k, v = (lin(a, (heads, head_dim), f"W_{c}") for c in "kv")
    if qk_norm:
        q = g.norm(q, "q_norm", over=(head_dim,), gain_dims=(head_dim,))
        k = g.norm(k, "k_norm", over=(head_dim,), gain_dims=(head_dim,))
    if modern:
        q, k = g.rope(q, "q_rope", over=head_dim), g.rope(k, "k_rope", over=head_dim)
    # Attention's scale normalises a per-head dot product: free in width, not in depth.
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.attend(g.softmax(scores, "probs"), v, "attn")
    def branch_out(y, name):
        return g.norm(y, name + "_norm", gain=False) if normalized else y

    def add(h, y, name):
        return g.residual(h, branch_out(y, name), name, scale=branch_scale,
                          normalized=("step_" + name[4:]) if normalized else None)

    h = add(h, lin(g.reshape(o, (d,), "merge"), d, "W_o"), "res_attn")
    m = h if normalized else g.norm(h, "ln_mlp")
    if modern:
        u = g.mul(g.act(lin(m, d_ff, "W_gate"), "silu", name="gate"), lin(m, d_ff, "W_up"), "act")
    else:
        u = g.act(lin(m, d_ff, "W_up"), "gelu", name="act")
    h = add(h, lin(u, d, "W_down"), "res_mlp")
    final = g.norm(h, "ln_f") if final_norm and not normalized else h
    if tied:
        g.loss(g.linear(final, vocab, "unembed", shared="embed", scale=None, free_axes=("width",)))
    else:
        logits = g.linear(final, vocab, "unembed")
        g.loss(g.gain(logits, "logit_scale", dims=(vocab,)) if logit_scale else logits)
    if tied_depth:
        from tensor_engine import roles
        g.tie_depth(*{op.param.name for b in roles.blocks(g).values() for op in b.ops if op.param is not None})
    return g


def completep_transformer(branch_scale=None) -> Graph:
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    d_ff = g.dim("d_ff", width=1)

    def lin(x, out, name):
        y = g.linear(x, out, name)
        return g.bias(y, "b_" + name[2:] if name.startswith("W_") else name + "_b", zero_init=False)

    def layer_norm(x, name):
        return g.bias(g.norm(x, name, kind="layer"), f"b_{name}", zero_init=False)

    def add(h, y, name):
        return g.residual(h, y, name, scale=branch_scale)

    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    a = layer_norm(h, "ln_attn")
    q, k, v = (lin(a, (heads, head_dim), f"W_{name}") for name in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=Mono.of(width=-1))
    scores = g.offset(scores, "scores_alibi", buffer="alibi", family=AlibiSlopes(("tokens", 1)), physical_rank=4)
    o = g.attend(g.softmax(scores, "probs"), v, "attn")
    h = add(h, lin(g.reshape(o, (d,), "merge"), d, "W_o"), "res_attn")
    m = layer_norm(h, "ln_mlp")
    u = g.act(lin(m, d_ff, "W_up"), "relu", name="act")
    h = add(h, lin(g.mul(u, u, "act_squared"), d, "W_down"), "res_mlp")
    g.loss(g.linear(layer_norm(h, "ln_f"), vocab, "unembed"))
    return g


def attention_block(output: str = "plain", unit: bool = False, grow: str = "heads", seq=None,
                    own_values: bool = False, vocab=None) -> Graph:
    """One pre-norm attention block over a growing number of positions (``seq``, default the seq axis).

    output: "plain" (attention output straight into W_o), "scaled" (times a free multiplier
    allowed to depend on sequence length), or "norm" (RMSNorm on the attention output).
    unit: require the tensor entering W_o to be exactly unit scale at init (unit scaling).
    grow: which head dim grows with width, "heads" (fixed head_dim) or "head_dim" (fixed number of heads).
    own_values: the values map tokens of their own (an input independent of the queries' and keys').
    vocab: the vocabulary's growth (default fixed).
    """
    from tensor_engine import Mono
    g = Graph(seq=Mono.of(seq=1) if seq is None else seq)
    vocab, d = g.dim("vocab", **dict((vocab or Mono()).powers)), g.dim("d_model", width=1)
    if grow == "heads":
        heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    else:
        heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q, k = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qk")
    values = g.norm(g.linear(g.input("value_tokens", vocab), d, "value_embed"), "value_ln") if own_values else a
    v = g.linear(values, (heads, head_dim), "W_v")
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


def hdit_graph(outer_scale=None, mid_scale=None) -> Graph:
    """HDiT's hourglass with depth: encoder and decoder stacks (depth axis ``depth_outer``) at
    width w, a middle stack (``depth_mid``) at width 2w, token merge/split between them, a lerp
    skip, AdaRMSNorm conditioning from a mapping network, cosine-similarity attention with a
    learned per-head scale, GEGLU feed-forwards. Residual branch multipliers are derived unless
    given, each free only along its own stack's depth axis.
    """
    from tensor_engine import Mono
    g = Graph()
    patch, head_dim = g.dim("patch_pixels"), g.dim("head_dim")
    d_map = g.dim("d_map", width=1)
    w = {0: g.dim("w0", width=1), 1: g.dim("w1", width=1)}
    folded = g.dim("w0x4", width=1)                       # 2x2 tokens of width w folded together
    heads = {0: g.dim("heads0", width=1), 1: g.dim("heads1", width=1)}
    ff = {0: g.dim("ff0", width=1), 1: g.dim("ff1", width=1)}

    cond = g.norm(g.linear(g.input("fourier", d_map, encoding=DENSE), d_map, "time_in"), "map_in")
    a, gate = g.linear(g.norm(cond, "map.norm"), d_map, "map.up"), g.linear(g.norm(cond, "map.norm2"), d_map, "map.gate")
    cond = g.norm(g.add(cond, g.linear(g.mul(a, g.act(gate, "gelu"), "map.geglu"), d_map, "map.down"), "map.res"), "map_out")

    def ada_norm(x, level, name):
        scale = g.offset(g.linear(cond, w[level], f"{name}.linear"), f"{name}.one_plus")
        return g.mul(g.norm(x, f"{name}.rms", gain=False), scale, f"{name}.out")

    def layer(h, level, name, branch_scale, axis):
        a = ada_norm(h, level, f"{name}.attn_norm")
        q, k, v = (g.linear(a, (heads[level], head_dim), f"{name}.w{c}") for c in "qkv")
        q = g.gain(g.norm(q, f"{name}.q_l2", gain=False, over=(head_dim,), kind="l2"), f"{name}.q_scaled",
                   (heads[level],), param_name=f"{name}.scale")
        k = g.gain(g.norm(k, f"{name}.k_l2", gain=False, over=(head_dim,), kind="l2"), f"{name}.k_scaled",
                   (heads[level],), param_name=f"{name}.scale")
        scores = g.contract(q, k, over=head_dim, name=f"{name}.scores")
        o = g.attend(g.softmax(scores, f"{name}.probs", mask="none"), v, f"{name}.attn")     # image tokens: no mask
        o = g.linear(g.reshape(o, (w[level],), f"{name}.merge_heads"), w[level], f"{name}.out_proj")
        h = g.residual(h, o, f"{name}.res_attn", scale=branch_scale, free_axes=(axis,))
        m = ada_norm(h, level, f"{name}.ff_norm")
        u = g.mul(g.linear(m, ff[level], f"{name}.up"), g.act(g.linear(m, ff[level], f"{name}.gate"), "gelu"), f"{name}.geglu")
        return g.residual(h, g.linear(u, w[level], f"{name}.down"), f"{name}.res_ff", scale=branch_scale, free_axes=(axis,))

    x = g.linear(g.input("patches", patch, encoding=DENSE), w[0], "patch_in")
    enc = layer(g.stream(x, "enc", depth=Mono.of(depth_outer=1)), 0, "enc", outer_scale, "depth_outer")
    merged = g.linear(g.slice(enc, (folded,), "fold"), w[1], "merge")
    mid = layer(g.stream(merged, "mid", depth=Mono.of(depth_mid=1)), 1, "mid", mid_scale, "depth_mid")
    up = g.slice(g.linear(mid, folded, "split"), (w[0],), "unfold")
    dec = g.stream(g.lerp(enc, up, "skip", "fac"), "dec", depth=Mono.of(depth_outer=1))
    dec = layer(dec, 0, "dec", outer_scale, "depth_outer")
    g.loss(g.linear(g.norm(dec, "out_norm"), patch, "patch_out"))
    return g


def slow_stream(start=-5):
    """A residual stream whose block narrows it (fan-out width^1/2), normalises and widens back, with a hand-written
    parameterization (returns the graph and its scales): from the embedding's step width^start each stream sweep raises
    the stream's change by width^1/8 until the norm caps it, so evaluate needs 8 (-start) sweeps (40 for start = -5,
    more than its 20). Used by the rule-model tests (formal/TensorEngine/Rules/ExamplesMore.lean, `SlowStream`)."""
    from fractions import Fraction
    from tensor_engine import Mono
    from tensor_engine.rules import ParamScales
    g = Graph()
    n, mid = g.dim("hidden", width=1), g.dim("mid", width=Fraction(1, 2))
    h = g.stream(g.linear(g.input("x", g.dim("in")), n, "W_e"), "stream", depth=Mono.of(depth=1))
    b = g.linear(g.norm(g.linear(h, mid, "W_a"), "nb", gain=False), n, "W_b")
    g.loss(g.linear(g.residual(h, b, "res", scale=Mono.of(depth=-1)), g.dim("out"), "W_out"))
    tiny = Mono.of(width=-100)
    scales = {"W_e": ParamScales(Mono(), Mono.of(width=start)), "W_a": ParamScales(Mono.of(width="-3/2"), tiny),
              "W_b": ParamScales(Mono.of(width="-3/8"), tiny), "W_out": ParamScales(Mono.of(width=-1), tiny)}
    return g, scales


def cat_norm() -> Graph:
    """Two embeddings concatenated, normalised (no gain) and read out: a norm reading a concatenation."""
    g = Graph()
    n, x = g.dim("hidden", width=1), g.input("x", g.dim("in"))
    cat = g.concat([g.linear(x, n, "W_1"), g.linear(x, n, "W_2")], (g.dim("cat", width=1),), "cat")
    g.loss(g.linear(g.norm(cat, "ln", gain=False), g.dim("out"), "W_out"))
    return g


def parallel_block() -> Graph:
    """A parallel attention + gated-MLP block without a pre-norm (both read the token embedding, both added to it):
    RoPE on q and k, one kv head repeated to the query heads (multi-query attention), a causal window keymask, a
    SwiGLU MLP with a LayerScale gain. No pre-norm: a norm carries no law, so the `mul` after it would be UNKNOWN in
    the init composition (formal/TensorEngine/AbsInt/WitnessParallel.lean). No witness reaches the keymask: contract on
    distinct q, k is open, and keymask → softmax does not compose (ragged visible rows)."""
    g = Graph()
    vocab, d, d_ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("d_ff", width=1)
    heads, kv_heads, head_dim = g.dim("heads", width=1), g.dim("kv_heads"), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    q = g.rope(g.linear(h, (heads, head_dim), "W_q"), "q_rope", over=head_dim)
    k = g.expand(g.rope(g.linear(h, (kv_heads, head_dim), "W_k"), "k_rope", over=head_dim), (heads, head_dim), "k_rep",
                 new=())
    v = g.expand(g.linear(h, (kv_heads, head_dim), "W_v"), (heads, head_dim), "v_rep", new=())
    u = g.mul(g.act(g.linear(h, d_ff, "W_gate"), "silu", name="gate"), g.linear(h, d_ff, "W_up"), "glu")
    mlp = g.gain(g.linear(u, d, "W_down"), "layer_scale", dims=(d,))
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    probs = g.softmax(g.keymask(scores, "window", "window", count=4), "probs", mask="none")
    o = g.linear(g.reshape(g.attend(probs, v, "attn"), (d,), "merge"), d, "W_o")
    g.loss(g.linear(g.norm(g.add(g.add(h, o, "res_attn"), mlp, "res_mlp"), "ln_f"), vocab, "unembed"))
    return g


def dropout_mlp(depth: int = 2, p: float = 0.1, ratio=ONE, per: str = "coordinate", dropout: bool = True) -> Graph:
    """A bias-free relu MLP with dropout after each hidden activation (``dropout=False``: the same graph without the
    dropout ops). ``ratio``: how the mask's noise ratio scales (default: a constant rate; None: derived), see `Graph.dropout`."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.input("x", d_in, encoding=DENSE)
    for i in range(depth):
        h = g.act(g.linear(h, n, "W_in" if i == 0 else f"W_h{i}"), "relu", name=f"h{i}")
        if dropout:
            h = g.dropout(h, p, name=f"drop{i}", ratio=ratio, per=per)
    g.loss(g.linear(h, d_out, "W_out"))
    return g


def dropout_stack(alpha, p: float = 0.1, ratio=ONE, per: str = "coordinate", dropout: bool = True,
                  dense: bool = False) -> Graph:
    """A residual stack of relu MLP blocks with depth multiplier L^-alpha on the branch, dropout on the branch output
    before it is added (``dropout=False``: the same graph without it). Token input over a vocabulary (``dense``: a
    dense input embedded by a linear layer instead)."""
    from tensor_engine import Mono
    g = Graph()
    vocab, d, f = g.dim("vocab"), g.dim("d", width=1), g.dim("ff", width=1)
    x = g.input("x", g.dim("in"), encoding=DENSE) if dense else g.input("tokens", vocab)
    h = g.stream(g.linear(x, d, "embed"), "stream", depth=Mono.of(depth=1))
    u = g.act(g.linear(g.norm(h, "ln"), f, "W_up"), "relu", name="u")
    b = g.linear(u, d, "W_down")
    if dropout:
        b = g.dropout(b, p, name="drop", ratio=ratio, per=per)
    h = g.residual(h, b, "res", scale=Mono.of(depth=-alpha))
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


def lookup_mlp(vocab_grows: bool = True, positions: bool = False, tied: bool = False) -> Graph:
    """Column lookups whose one-hot dim may grow with width: token ids (one-hot over ``vocab``) -> ``embed`` -> a relu
    layer -> readout. ``positions``: also a position-index table (zero-init, its dim ``ctx`` growing) added to the
    embedding. ``tied``: the readout reuses the embedding matrix transposed (a dense use of the lookup matrix)."""
    g = Graph()
    vocab = g.dim("vocab", width=1) if vocab_grows else g.dim("vocab")
    n, out = g.dim("hidden", width=1), g.dim("out")
    x = g.linear(g.input("tokens", vocab), n, "embed")
    if positions:
        table = g.linear(g.input("position", g.dim("ctx", width=1), encoding=POSITION_INDEX), n, "pos_embed",
                         zero_init=True)
        x = g.add(x, table, "embed+pos")
    h = g.act(g.linear(x, n, "W_h"), "relu", name="h")
    if tied:
        g.loss(g.linear(h, vocab, "readout", shared="embed", scale=None, free_axes=("width",)))
    else:
        g.loss(g.linear(h, out, "W_out"))
    return g


def prenorm_mlp_stack(branch_scale=None, gain: bool = False, final_gain: bool = False,
                      stream: str = "prenorm") -> Graph:
    """Residual ReLU MLP stack (W_e -> L blocks W_a, relu, W_b -> W_out, no biases) with pre-norm or a learned-step
    normalized stream. ``branch_scale``: the residual multiplier (None: derived; ``Mono.of(depth="-1/2")`` imposes
    alpha = 1/2). Used by the TrainedDeep rule-level theorems (formal/TensorEngine/Rules/PreNormStack.lean,
    tests/test_claims_trained_deep.py).
    """
    from tensor_engine import Mono
    g = Graph()
    d_in, d, d_ff, d_out = g.dim("in"), g.dim("d_model", width=1), g.dim("d_ff", width=1), g.dim("out")
    if stream not in {"prenorm", "normalized"}:
        raise ValueError(f"unknown stream {stream!r}")
    normalized = stream == "normalized"
    if normalized and (gain or final_gain):
        raise ValueError("normalized stream does not support gain or final_gain")
    embedded = g.linear(g.input("x", d_in, encoding=DENSE), d, "W_e")
    h = g.stream(g.norm(embedded, "embed_norm", gain=False) if normalized else embedded,
                 "stream", depth=Mono.of(depth=1))
    block_input = h if normalized else g.norm(h, "ln", gain=gain)
    b = g.linear(g.act(g.linear(block_input, d_ff, "W_a"), "relu", name="act"), d, "W_b")
    if normalized:
        b = g.norm(b, "branch_norm", gain=False)
    h = g.residual(h, b, "res", scale=branch_scale, normalized="step" if normalized else None)
    final = h if normalized else g.norm(h, "ln_f", gain=final_gain)
    g.loss(g.linear(final, d_out, "W_out"))
    return g


def two_heads(detach: bool = False) -> Graph:
    """A hidden layer feeding two contractions to the output: W_main and W_side (n -> fixed out), the side one reading
    the hidden state through a stop-gradient if ``detach``."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu", name="h0")
    h = g.act(g.linear(h, n, "W_h"), "relu", name="h1")
    side_in = g.stop_gradient(h, "h1_detached") if detach else h
    g.loss(g.add(g.linear(h, d_out, "W_main"), g.linear(side_in, d_out, "W_side"), "logits"))
    return g


def tied_roundtrip(tied: bool = True) -> Graph:
    """One matrix W (n -> a fixed code size) used in both orientations: forward on a stop-gradient copy (use C), and
    transposed (use B) on a code that trained layers move. The input of C is W^T applied to a trained change, so W acts on
    it coherently, though no gradient reaches that input through a use of W in C's own orientation (it is detached).
    ``tied=False``: B is its own weight (the control: the input of C is not built through W's transpose)."""
    g = Graph()
    d_in, n, code = g.dim("in"), g.dim("hidden", width=1), g.dim("code")
    x = g.input("x", d_in)
    h = g.act(g.linear(x, n, "V0"), "relu", name="h0")
    g.freeze("V0")                                               # h never changes: nothing is built through W on it
    z1 = g.linear(h, code, "W")                                  # creates W (n -> code): a contraction
    c = g.linear(x, code, "V1")
    a = g.linear(c, n, "Wt", shared="W" if tied else None)       # W^T c: the opposite orientation
    z2 = g.linear(g.stop_gradient(a, "a_detached"), code, "Wf", shared="W")   # W on a detached W^T c
    z3 = g.linear(a, code, "R")                                  # trains V1 (a's change flows to the loss)
    g.loss(g.add(g.add(z1, z2, "s12"), z3, "logits"))
    return g


def prenorm_tanh_stack(alpha) -> Graph:
    """A pre-norm residual stack with a tanh MLP block: a dense-free input -> U -> stream -> [RMS norm (no gain) -> tanh ->
    W] added to the stream with the imposed multiplier L^-alpha over L = depth blocks -> v (fixed output)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.stream(g.linear(g.input("x", d_in), n, "U"), "stream", depth=Mono.of(depth=1))
    b = g.linear(g.act(g.norm(h, "ln", gain=False), "tanh", name="a"), n, "W")
    g.loss(g.linear(g.residual(h, b, "res", scale=Mono.of(depth=-Fraction(alpha))), d_out, "v"))
    return g


def gpt(n_layers: int = 2) -> Graph:
    """The nanoGPT block of `tensor_engine.model_zoo.torch_models.GPT` in the engine's own graph language (executable by `GraphModel`; the
    traced graph's fused c_attn is sliced, which the executor does not run): a learned token embedding and position table
    (lookups), LayerNorm as a gain norm plus a bias, q / k / v / output projections with biases, scores with a derived
    scale (1/sqrt(head_dim) at the base shape, as sdpa's default), a gelu MLP, a bias-free head. Width grows the number of
    heads at a fixed head size, d_model and d_ff."""
    g = Graph()
    vocab, ctx = g.dim("vocab"), g.dim("ctx")
    d, heads, head_dim, d_ff = g.dim("d_model", width=1), g.dim("heads", width=1), g.dim("head_dim"), g.dim("d_ff", width=1)
    x = g.add(g.linear(g.input("tokens", vocab), d, "wte"),
              g.linear(g.input("positions", ctx, encoding=POSITION_INDEX), d, "wpe"), "embed")
    for i in range(n_layers):
        a = g.bias(g.norm(x, f"ln1_{i}"), f"ln1_b{i}")
        q, k, v = (g.bias(g.linear(a, (heads, head_dim), f"W_{c}{i}"), f"b_{c}{i}") for c in "qkv")
        scores = g.contract(q, k, over=head_dim, name=f"scores{i}", scale=None, free_axes=("width",))
        o = g.attend(g.softmax(scores, f"probs{i}"), v, f"attn{i}")
        x = g.add(x, g.bias(g.linear(g.reshape(o, (d,), f"merge{i}"), d, f"W_o{i}"), f"b_o{i}"), f"res_attn{i}")
        m = g.bias(g.norm(x, f"ln2_{i}"), f"ln2_b{i}")
        u = g.act(g.bias(g.linear(m, d_ff, f"W_up{i}"), f"b_up{i}"), "gelu", name=f"act{i}")
        x = g.add(x, g.bias(g.linear(u, d, f"W_down{i}"), f"b_down{i}"), f"res_mlp{i}")
    g.loss(g.linear(g.bias(g.norm(x, "ln_f"), "ln_f_b"), vocab, "head"))
    return g


def dropout_attention(p: float = 0.1, per: str = "coordinate", dropout: bool = True, seq: bool = True) -> Graph:
    """A pre-norm attention layer with dropout on the attention probabilities (the mask on the softmax output, per
    (query, key, head); ``dropout=False``: none). ``seq``: the number of keys grows (the sequence-length axis)."""
    from tensor_engine import Mono
    g = Graph(seq=Mono.of(seq=1) if seq else Mono())
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), name) for name in ("W_q", "W_k", "W_v"))
    probs = g.softmax(g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",)), "probs")
    if dropout:
        probs = g.dropout(probs, p, name="probs_drop", per=per)
    o = g.attend(probs, v, "attn")
    h = g.add(h, g.linear(g.reshape(o, (d,), "merge"), d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


def copy_sum(trainable: bool = True, grow_slot: bool = False) -> Graph:
    """A shared value read by r copies (``expand`` into ``heads``, which grows with width), each copy meeting its own block of
    one weight W_c (the copies' dim is among its in dims: independent per copy) before the copies are merged and read out.
    The gradient of the shared value sums the r copies' gradients. With everything after the copies frozen
    (``trainable=False``) no weight downstream is ever updated and nothing common is built: the sum stays a CLT one; with
    them trainable, training builds a common part. ``grow_slot``: the shared value's own dim grows too (V's entries then
    vary along it, but not along the copies)."""
    g = Graph()
    d_in, slot, heads = g.dim("in"), g.dim("slot", width=int(grow_slot)), g.dim("heads", width=1)
    n, d_out = g.dim("hidden", width=1), g.dim("out")
    v = g.linear(g.input("x", d_in), slot, "V")
    vr = g.expand(v, (heads, slot), "v_rep", new=(0,))
    z = g.act(g.linear(vr, n, "W_c"), "relu", name="z")
    g.loss(g.linear(z, d_out, "W_out"))
    if not trainable:
        g.freeze("W_c", "W_out")
    return g


def multi_stream(blocks: int = 3, mixing: str = "sinkhorn", eps: float = 1e-6, iters: int = 20,
                 streams: int | None = None) -> Graph:
    """The mHC stack of `primitives.hyper_residual.conformance_graph` from generic primitives, unrolled: the embedding
    copied into n streams (``expand``), per block per-stream read, write and Sinkhorn mixing gates (linear, bias,
    sigmoid / ``sinkhorn``), the read a weighted sum (``mix``) into a norm and an MLP, the streams mixed by a weighted
    sum with target dims (X'_k = sum_j B_jk X_j) plus the write C_k b (``mul`` of two ``expand``s); the streams collapsed
    by a weighted sum and read out. ``mixing="sigmoid"``: an unconstrained per-entry mixing gate (hyper-connections);
    ``eps``, ``iters``: the Sinkhorn's; ``streams``: n's exact extent (as a trace records it)."""
    g = Graph()
    vocab, d, n, d_ff = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=streams), g.dim("d_ff", width=1)
    X = g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,))
    for l in range(blocks):
        xh = g.norm(X, f"xh{l}", gain=False)

        def gate(dims, name):
            return g.bias(g.linear(xh, dims, f"W_{name}{l}"), f"S_{name}{l}")

        A = g.act(gate((n,), "pre"), "sigmoid", name=f"A{l}")
        C = g.act(gate((n,), "post"), "sigmoid", name=f"C{l}")
        B = (g.sinkhorn(gate((n, n), "res"), n, n, f"B{l}", iters=iters, eps=eps) if mixing == "sinkhorn"
             else g.act(gate((n, n), "res"), "sigmoid", name=f"B{l}"))
        h = g.norm(g.mix(A, X, n, f"read{l}"), f"ln{l}")
        b = g.linear(g.act(g.linear(h, d_ff, f"W_up{l}"), "relu", name=f"act{l}"), d, f"W_down{l}")
        write = g.mul(g.expand(C, (n, d), f"Cx{l}", new=(1,)), g.expand(b, (n, d), f"bx{l}", new=(0,)), f"write{l}")
        X = g.add(g.mix(B, X, n, f"mixed{l}"), write, f"X{l + 1}")
    xf = g.norm(X, "xf", gain=False)
    pre = g.act(g.bias(g.linear(xf, (n,), "W_head_pre"), "S_head_pre"), "sigmoid", name="head_pre")
    g.loss(g.linear(g.norm(g.mix(pre, X, n, "collapse"), "ln_f"), vocab, "head"))
    return g


def gated_residual(broadcast: bool = False) -> Graph:
    """A single-stream gated residual stack, x + g(x) f(x): the gate per feature (sigmoid of a linear map) or, with
    ``broadcast``, one scalar per position broadcast over the features (``expand``)."""
    g = Graph()
    vocab, d, d_ff, one = g.dim("vocab"), g.dim("d", width=1), g.dim("d_ff", width=1), g.dim("one", base_size=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    x = g.norm(h, "ln")
    f = g.linear(g.act(g.linear(x, d_ff, "W_up"), "relu", name="act"), d, "W_down")
    gate = g.act(g.linear(x, one if broadcast else d, "W_gate"), "sigmoid", name="gate")
    if broadcast:
        gate = g.expand(g.reshape(gate, (), "scalar"), (d,), "gate_d", new=(0,))
    h = g.residual(h, g.mul(gate, f, "gated"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"))
    return g


def hourglass() -> Graph:
    """Two widths on their own axes: ``merge`` reads out the outer level into the inner one (fan-in outer, fan-out
    inner), ``split`` the reverse, with a skip around the inner level, as HDiT's token merge / split."""
    g = Graph()
    outer, inner, d_in, d_out = g.dim("a", outer=1), g.dim("b", inner=1), g.dim("in"), g.dim("out")
    h = g.act(g.linear(g.act(g.linear(g.input("x", d_in), outer, "W_in"), "tanh"), outer, "W_a"), "tanh")
    m = g.act(g.linear(g.act(g.linear(h, inner, "merge"), "tanh"), inner, "W_b"), "tanh")
    g.loss(g.linear(g.act(g.add(g.linear(m, outer, "split"), h, "skip"), "tanh"), d_out, "W_out"))
    return g


def projected_heads(fused: bool = False) -> Graph:
    """A pre-norm block whose query projection reads a trained projection's output: stored as a stack of per-head
    matrices (`grouped` over ``heads``, fixed ``head_dim``) or ``fused`` into one matrix. Under an elementwise optimizer
    both are one function at one init law, so their rules agree. Axis: width (d_model, heads)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim, merged = g.dim("heads", width=1), g.dim("head_dim"), g.dim("merged", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    z = g.linear(g.norm(h, "ln"), d, "W_v")
    if fused:
        q = g.act(g.linear(z, merged, "W_q"), "silu", "q")
    else:
        q = g.reshape(g.act(g.grouped(z, heads, head_dim, "W_q"), "silu", "q"), (merged,), "merge")
    h = g.add(h, g.linear(q, d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


def private_members(zero_init: bool = False) -> Graph:
    """A pre-norm block of fixed ``members``, each reading its own input: a broadcast group V (fan-out f, width) then a
    batched group W into a fixed c per member (a contraction along width whose input change only its own rows built;
    ``zero_init``: W starts at zero)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    members, f, c = g.dim("members", base_size=4), g.dim("f", width=1), g.dim("c", base_size=8)
    merged = g.dim("merged", base_size=32)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    u = g.act(g.grouped(g.norm(h, "ln"), members, f, "V"), "silu", "u")
    o = g.reshape(g.grouped(u, members, c, "W", zero_init=zero_init), (merged,), "merge")
    g.loss(g.linear(g.norm(g.add(h, g.linear(o, d, "W_o"), "res"), "ln_f"), vocab, "unembed"))
    return g


def readout_into_stack(final_norm: bool = False, zero_writes: bool = True, frozen: bool = False,
                       norm: bool = True) -> Graph:
    """A residual stack (axis ``depth``, width ``inner``) whose stream starts at a readout of the ``outer`` level: the
    start's init is outer^-1/2 along ``outer``, its first-step change Theta(1) unless ``frozen``. ``final_norm``: the
    stack is read through a norm (else by a readout back to the outer width); ``zero_writes``: its writer starts at 0;
    ``norm``: the block reads the stream through a norm (else directly)."""
    g = Graph()
    outer, inner, ff = g.dim("a", outer=1), g.dim("b", inner=1), g.dim("f", inner=1)
    d_in, d_out = g.dim("in"), g.dim("out")
    h = g.act(g.linear(g.act(g.linear(g.input("x", d_in), outer, "W_in"), "tanh"), outer, "W_a"), "tanh")
    m = g.stream(g.linear(h, inner, "merge"), "mid", depth=Mono.of(depth=1))
    u = g.act(g.linear(g.norm(m, "mid.norm", gain=False) if norm else m, ff, "mid.up"), "gelu")
    write = g.linear(u, inner, "mid.down", zero_init=zero_writes)
    m = g.residual(m, write, "mid.res", scale=None, free_axes=("depth",))
    read = g.norm(m, "final", gain=False) if final_norm else g.act(g.linear(m, outer, "split"), "tanh")
    g.loss(g.linear(read, d_out, "W_out"))
    if frozen:
        g.freeze("W_in", "W_a", "merge")
    return g


def two_stage_stack() -> Graph:
    """Two pre-norm residual stages of independent widths and depths (Swin-like): stage ``a`` (width ``outer``, depth
    ``depth_a``) is merged into stage ``b`` (width ``inner``, depth ``depth_b``) by a projection whose fans grow on
    different axes; stage b's stream starts at that projection and its blocks' writers start at zero."""
    g = Graph()
    outer, inner = g.dim("a", outer=1), g.dim("b", inner=1)
    ff_a, ff_b, d_in, d_out = g.dim("fa", outer=1), g.dim("fb", inner=1), g.dim("in"), g.dim("out")
    h = g.stream(g.linear(g.input("x", d_in), outer, "embed"), "a", depth=Mono.of(depth_a=1))
    u = g.act(g.linear(g.norm(h, "a.norm", gain=False), ff_a, "a.up"), "gelu")
    h = g.residual(h, g.linear(u, outer, "a.down"), "a.res", scale=None, free_axes=("depth_a",))
    m = g.stream(g.linear(g.norm(h, "a.final", gain=False), inner, "merge"), "b", depth=Mono.of(depth_b=1))
    u = g.act(g.linear(g.norm(m, "b.norm", gain=False), ff_b, "b.up"), "gelu")
    m = g.residual(m, g.linear(u, inner, "b.down", zero_init=True), "b.res", scale=None, free_axes=("depth_b",))
    g.loss(g.linear(g.norm(m, "b.final", gain=False), d_out, "head"))
    return g


def topk_moe(growing_experts: bool, names=None, growing_topk: bool = False, normalize: bool = False, top: int = 1):
    """The same top-k MoE with independently fixed or growing expert and active counts (both ``top`` at the reference);
    the sigmoid gates weight the selected experts as they are (MSSP's, `docs/papers/moe_mss.md`) or renormalised over
    them (``normalize``, Complete-μE's)."""
    names = names or {name: name for name in ("embed", "gate", "expert_up", "expert_down", "head")}
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    experts = g.dim("experts", base_size=top, width=1) if growing_experts else g.dim("experts", base_size=top)
    ff = g.dim("ff", width=1)
    topk = g.dim("topk", base_size=top, width=1) if growing_topk else g.dim("topk", base_size=top)
    h = g.linear(g.input("tokens", vocab), d, names["embed"])
    x = g.norm(h, "ln")
    scores = g.act(g.linear(x, experts, names["gate"]), "sigmoid", "scores")
    hidden = g.act(g.grouped(x, experts, ff, names["expert_up"]), "relu", "expert_hidden")
    values = g.grouped(hidden, experts, d, names["expert_down"])
    routed = g.route(scores, values, experts, topk, "routed", normalize=normalize)
    h = g.add(h, routed, "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, names["head"]))
    return g


def prenorm_attention_block() -> Graph:
    """A pre-norm attention block on a dense input; weight gradients sum over batch x positions (uses = P_eff = seq)."""
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1), uses=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.input("x", d, encoding=DENSE)
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    o = g.gain(g.bias(g.linear(o, d, "W_o"), "b_o"), "gate", (d,))
    h = g.lerp(h, g.add(h, o, "res"), "mix", "mix_w", (d,))
    g.loss(g.linear(g.norm(h, "ln_f", kind="layer"), vocab, "unembed"))
    return g
