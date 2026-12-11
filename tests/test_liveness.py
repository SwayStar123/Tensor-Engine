"""Index-level liveness (`liveness`) against autograd, on every executed axis and every parameter entry.

At a generic point (every parameter and input standard normal, a random linear functional of a random subset of the
roots' entries) an entry is predicted demanded iff its gradient is nonzero, and a parameter entry predicted live iff
its gradient is. Predicted-dead entries must have an exactly zero gradient, except entries the loss is invariant to
(a cancellation: within float64's rounding, `rounding`). Where an op selects by value (relu's active
set, a max's winner, a top-k), one point only bounds the prediction; the union of the nonzero gradients over several
points must then equal it."""
import copy
import itertools
import math
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, derive, derive_for, parameterize
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.assumptions import Assumptions
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph
from tensor_engine.liveness import Cut, executed, liveness
from tensor_engine.model_zoo import models
from tensor_engine.onset import invariant_params
from tensor_engine.primitives import KINDS, conformance_cases, of
from tensor_engine.primitives.base import ALL
from tensor_engine.primitives.offset import Offset
from tensor_engine.validate import conformance

pytestmark = pytest.mark.usefixtures("one_thread")

BATCH, SEQ = 2, 5


def built(graph, seed: int, sizes=None, seq: int = SEQ, batch: int = BATCH, depth: int = 2):
    """The executed model at its engine init (and that init, and a batch of inputs to take shapes from)."""
    torch.manual_seed(seed)
    model, inputs = executed(graph, sizes, depth=depth, batch=batch, seq=seq)
    model.eval()            # dropout's mask is random, not structural: its rule reads every entry as kept
    return model, {k: p.detach().clone() for k, p in model.params.items()}, inputs


def at_point(model, init, inputs, seed: int):
    """Move ``model`` to the generic point of ``seed`` and draw its inputs: each parameter drawn around its init's mean
    at its init's spread (0.5 for a constant init: off any special point), halved, so no softmax saturates to an exact
    0 / 1 in float64 (a rounding zero, not a structural one)."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for key, p in model.params.items():
            base = init[key]
            spread = base.std().item() * 2 ** 0.5 if base.numel() > 1 and base.std() > 0 else 0.5
            p.copy_((base.mean() + spread * torch.randn(p.shape, generator=gen, dtype=p.dtype)) * 0.5)
    return {name: torch.randn(x.shape, generator=gen, dtype=x.dtype) for name, x in inputs.items()}


def generic_model(graph, seed: int, **kwargs):
    model, init, inputs = built(graph, seed, **kwargs)
    return model, at_point(model, init, inputs, seed)


def random_roots(model, inputs, seed: int, seen=None):
    """Each loss / returned tensor demanded at a random nonempty subset of its finite entries."""
    model.tape = []
    with torch.no_grad():
        model(None, inputs=inputs)
    tape, model.tape = model.tape, None
    if seen is not None:
        seen.update(op.kind for op, *_ in tape)
    gen = torch.Generator().manual_seed(seed)
    roots = {}
    for t in {t for t in (*model.graph.loss_inputs, *model.graph.return_inputs) if t.producer is not None}:
        out = [out for op, _, _, out in tape if op.output is t][-1]
        finite = torch.isfinite(out)
        mask = (torch.rand(out.shape, generator=gen) < 0.5) & finite
        mask.view(-1)[torch.multinomial(finite.view(-1).double(), 1, generator=gen)] = True
        roots[t.name] = mask
    return roots


def autograd_support(model, inputs, roots, seed: int):
    """Per (tensor, layer) and per parameter copy: the entries with a nonzero gradient of a random functional of the
    roots' demanded entries, and per parameter copy its largest |gradient|."""
    inputs = {name: x.clone().requires_grad_() for name, x in inputs.items()}
    model.zero_grad(set_to_none=True)
    model.tape = []
    model(None, inputs=inputs)
    tape, model.tape = model.tape, None
    for _, _, _, out in tape:
        if out.requires_grad:
            out.retain_grad()
    gen = torch.Generator().manual_seed(seed)
    loss = 0
    for name, mask in roots.items():
        for out in (out for op, _, _, out in tape if op.output.name == name):      # every instance (each layer's)
            weights = torch.randn(out.shape, generator=gen, dtype=torch.float64).to(out.dtype)
            loss = loss + (out.nan_to_num(neginf=0.0) * weights * mask).sum()   # 0 * -inf of an undemanded masked score
    loss.backward()
    support = {}
    for op, layer, xs, out in tape:
        if not out.requires_grad or any(out is x for x in xs):
            continue                # a constant, or its input itself (identity): no gradient of its own to observe
        nonzero = torch.zeros(out.shape, dtype=torch.bool) if out.grad is None else out.grad != 0
        key = (op.output.name, layer)
        support[key] = nonzero if key not in support else support[key] | nonzero
    grads = {k: torch.zeros_like(p) if p.grad is None else p.grad for k, p in model.params.items() if p.requires_grad}
    return support, grads


MARGIN = 2 ** 10        # a chosen safety factor (not derived) on both bounds below, 2^29 = u32/u64 apart for any value


def cancelled(error32: float) -> float:
    """A bound on the float64 rounding residue of a cancellation, from the float32 error E32 of the same quantity:
    rounding errors scale with the unit roundoff u (first-order error analysis), so float64's are (u64/u32) E32 (the
    derived scale); the bound is that scale times `MARGIN`, a chosen safety factor. A change the quantity is not
    invariant to is bounded below by `MARGIN` E32; the two bounds are u32/u64 = 2^29 apart whatever `MARGIN` is."""
    return MARGIN * torch.finfo(torch.float64).eps / torch.finfo(torch.float32).eps * error32


def rounding(model, single, inputs, roots, seed: int, grads) -> float:
    """`cancelled` at this point, using the largest gradient error on the reusable float32 copy."""
    # at_point changes only parameters and inputs, so the float32 buffers can be reused.
    with torch.no_grad():
        for key, p in single.params.items():
            p.copy_(model.params[key])
    _, rounded = autograd_support(single, {name: x.float() for name, x in inputs.items()}, roots, seed)
    return cancelled(max((rounded[k].double() - g).abs().max().item() for k, g in grads.items()))


def check(graph, seed: int = 0, exact: bool = True, points: int = 96, *, seen=None, **kwargs):
    """Predicted-dead entries have zero gradient; predicted-live ones a nonzero one (``exact``: at one generic point;
    otherwise at some of ``points`` generic points)."""
    model, init, template = built(graph, seed, **kwargs)
    inputs = at_point(model, init, template, seed)
    roots = random_roots(model, inputs, seed, seen)
    live = liveness(model, inputs=inputs, roots=roots)
    support, grads = autograd_support(model, inputs, roots, seed)
    single = copy.deepcopy(model).float() if live.invariant else None
    nonzero = {k: torch.zeros_like(g, dtype=torch.bool) for k, g in grads.items()}
    for other in range(1 if exact else points):
        if other:
            inputs = at_point(model, init, template, seed + 100 * other)
            more, grads = autograd_support(model, inputs, roots, seed + 100 * other)
            support = {k: m | more[k] for k, m in support.items()}
        if single is not None:
            bound = rounding(model, single, inputs, roots, seed + 100 * other, grads)
            for key, cancelled in live.invariant.items():
                assert grads[key][cancelled].abs().max() <= bound, (key, grads[key][cancelled], bound)
        nonzero = {k: m | ((grads[k] != 0) & ~live.invariant.get(k, torch.zeros_like(m))) for k, m in nonzero.items()}
    for key, grad in support.items():
        predicted = live.tensors[key]
        assert torch.equal(predicted, grad), (key, (predicted & ~grad).sum(), (grad & ~predicted).sum())
    for key, grad in nonzero.items():
        predicted = live.params[key]
        assert torch.equal(predicted, grad), (key, (predicted & ~grad).sum(), (grad & ~predicted).sum(),
                                              live.reasons.get(key))
    return live


def kinds(graph, **kwargs) -> set[str]:
    model, inputs = generic_model(graph, 0, **kwargs)
    model.tape = []
    with torch.no_grad():
        model(None, inputs=inputs)
    tape, model.tape = model.tape, None
    return {op.kind for op, *_ in tape}


def dense(g, width="d"):
    """A dense input read out of a linear map: the position features (batch, positions, ``width``)."""
    d = g.dim(width, width=1)
    return g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), d


def positions_graph():
    """Position slices (one stepped, one a feature range) and a concatenation of unequal parts along positions."""
    g = Graph()
    h, d = dense(g)
    half = g.dim("half", width=1)
    stepped = g.slice(h, (d,), "stepped", position_index=(1, slice(0, None, 2)))
    front = g.slice(h, (half,), "front", select={0: (0.0, 0.5)})
    pooled = g.pool(h, g.linear(h, d, "W_z"), g.dim("block"), "pooled")
    both = g.concat([stepped, pooled, g.linear(front, d, "W_back")], (d,), "both", along="positions")
    g.loss(g.linear(both, g.dim("out"), "W_out"))
    return g


def features_graph():
    """A concatenation along features, a feature slice and a first-position readout."""
    g = Graph()
    h, d = dense(g)
    wide, half = g.dim("wide", width=1), g.dim("half", width=1)
    cat = g.concat([g.linear(h, d, "W_a"), g.act(g.linear(h, d, "W_b"), "gelu")], (wide,), "cat")
    back = g.slice(cat, (half,), "back", select={0: (0.5, 1.0)})
    g.loss(g.linear(g.slice(back, (half,), "first", position_index=(1, 0)), g.dim("out"), "W_out"))
    return g


def batch_graph():
    """Two branches concatenated along the batch (a recorded physical axis) and along a spatial axis."""
    g = Graph()
    h, d = dense(g)
    a, b = g.linear(h, d, "W_a"), g.linear(h, d, "W_b")
    stacked = g.concat([a, b], (d,), "stacked", along="positions", physical_axis=0)
    tiles = []
    for name, branch in (("a", a), ("b", b)):
        tile = g.reshape(branch, branch.dims, f"tile_{name}")
        tile.producer.attrs.update(physical_shape=("batch", d, 2, 2), source_batch_axis=0)
        tiles.append(tile)
    side = g.concat(tiles, (d,), "side", along="positions", physical_axis=3)
    tokens = g.reshape(side, (d,), "tokens")
    tokens.producer.attrs.update(physical_shape=("batch", 8, d), source_batch_axis=0)
    out = g.dim("out")
    g.loss(g.linear(stacked, out, "W_s"))
    g.loss(g.linear(tokens, out, "W_t"))
    return g


def grouped_query_graph(sink: bool = False):
    """Grouped-query attention (shared key / value heads expanded to the query heads) with rotary queries and keys,
    over a causal window of two keys (unit-norm queries and keys keep the softmax away from saturation)."""
    g = Graph()
    h, d = dense(g)
    heads, kv, hd = g.dim("heads", width=1), g.dim("kv", width=1), g.dim("head_dim")
    unit = dict(over=(hd,), kind="l2", gain=False)
    q = g.rope(g.norm(g.linear(h, (heads, hd), "W_q"), "q_unit", **unit), "q_rot", hd)
    k = g.expand(g.rope(g.norm(g.linear(h, (kv, hd), "W_k"), "k_unit", **unit), "k_rot", hd), (heads, hd), "k_all",
                 new=())
    v = g.expand(g.linear(h, (kv, hd), "W_v"), (heads, hd), "v_all", new=())
    scores = g.keymask(g.contract(q, k, over=hd, name="scores"), "recent", "window", count=2)
    probs = g.sink_softmax(scores, "probs", mask="none") if sink else g.softmax(scores, "probs", mask="none")
    g.loss(g.linear(g.reshape(g.attend(probs, v, "attended"), (d,), "merge"), g.dim("out"), "W_out"))
    return g


def window_blocks_graph():
    """A joint softmax over a window of raw keys and the compressed keys of complete earlier blocks."""
    g = Graph()
    h, d = dense(g)
    heads, hd, block = g.dim("heads", width=1), g.dim("head_dim"), g.dim("block")
    q, kv = g.linear(h, (heads, hd), "W_q"), g.linear(h, (heads, hd), "W_kv")
    pooled = g.pool(kv, g.linear(h, (heads, hd), "W_z"), block, "pooled", overlap=True, out=(heads, g.dim("half")))
    pooled = g.concat([pooled, pooled], (heads, hd), "pooled_full")
    near = g.keymask(g.contract(q, kv, over=hd, name="near_scores"), "near", "window", count=3)
    far = g.keymask(g.contract(q, pooled, over=hd, name="far_scores"), "far", "blocks", block=block)
    probs = g.softmax(g.concat([near, far], (heads,), "scores", along="positions"), "probs", mask="none")
    values = g.concat([kv, pooled], (heads, hd), "values", along="positions")
    g.loss(g.linear(g.reshape(g.attend(probs, values, "attended"), (d,), "merge"), g.dim("out"), "W_out"))
    return g


def masked_scores_graph():
    """Window- and block-masked scores read directly by the loss (the masked entries are constants)."""
    g = Graph()
    h, d = dense(g)
    hd, block = g.dim("head_dim", width=1), g.dim("block")
    q, k = g.linear(h, hd, "W_q"), g.linear(h, hd, "W_k")
    pooled = g.pool(k, g.linear(h, hd, "W_z"), block, "pooled")
    g.loss(g.keymask(g.contract(q, k, over=hd, name="scores"), "window", "window", count=2))
    g.loss(g.keymask(g.contract(q, pooled, over=hd, name="far_scores"), "blocks", "blocks", block=block))
    return g


def delta_graph(erase: bool, decay: str | None, beta: bool):
    """The scan with or without the erasure, a per-channel or per-head decay and a write strength."""
    g = Graph()
    h, d = dense(g)
    heads, dk, hv = g.dim("heads"), g.dim("dk", width=1), g.dim("hv", width=1)
    q, k, v = (g.linear(h, (heads, dk), f"W_{c}") for c in "qkv")
    decay_dims = {"channel": (heads, dk), "head": (heads,)}.get(decay)
    gates = {"decay": None if decay is None else g.act(g.linear(h, decay_dims, "W_decay"), "sigmoid", "decay"),
             "beta": g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta") if beta else None}
    o = g.delta_rule(q, k, v, gates["decay"], gates["beta"], "o", erase=erase)
    g.loss(g.linear(g.reshape(o, (hv,), "merge"), g.dim("out"), "W_out"))
    return g


def conv_graph(groups: int = 1, padding_mode: str = "zeros", zero_rows: bool = False, rank: int = 2,
               same: tuple[int, int] | None = None):
    """A strided, dilated 2x2 convolution (grouped, or with a non-zero padding mode) of a 3x3 image of channels,
    average-pooled and read out per pixel; ``zero_rows``: the image's first two rows are exact zeros. ``rank`` 1: a
    strided, dilated width-2 convolution of 9 positions, read out per output position. ``same``: (kernel, dilation) of
    a convolution with padding "same" and unit stride (an even kernel pads one side more)."""
    g = Graph()
    h, width = dense(g)
    if zero_rows:
        h = g.concat([g.zero(g.slice(h, h.dims, "top", position_index=(1, slice(0, 6))), "blank"),
                      g.slice(h, h.dims, "bottom", position_index=(1, slice(6, 9)))], h.dims, "rows", along="positions")
    image = g.reshape(h, h.dims, "image")
    kernel, out = g.dim("kernel"), g.dim("channels", width=1)
    taps = same[0] ** rank if same else 2 ** rank
    options = {"kernel_size": (same[0],) * rank, "padding": "same", **({"dilation": (same[1],) * rank}
                                                                      if same[1] != 1 else {})} if same else {
        "kernel_size": (2,) * rank, "padding": (1,) * rank, "stride": (2,) if rank == 1 else (1, 2),
        "dilation": (2,) if rank == 1 else (2, 1), "padding_mode": padding_mode, "pre_padding": (1, 1) * rank}
    shape = (9,) if rank == 1 else (3, 3)
    image.producer.attrs.update(physical_shape=("batch", width, *shape), source_batch_axis=0)
    y = g.conv(image, out, kernel, "conv")
    y.producer.attrs["spatial"] = {**options, "groups": groups}
    y.producer.attrs["parameter_shape"] = [4, 4 // groups, taps]        # (channels, width / groups, kernel) at size 4
    if rank == 1:
        tokens = g.reshape(y, y.dims, "tokens")
        tokens.producer.attrs.update(physical_shape=("batch", 9 if same else 5, out), source_batch_axis=0)
        g.loss(g.linear(tokens, g.dim("classes"), "W_out"))
        return g
    grid_shape = (3, 3) if same else (3, 2)
    grid = g.reshape(y, y.dims, "grid")
    grid.producer.attrs.update(physical_shape=("batch", out, *grid_shape), source_batch_axis=0)
    pooled = g.spatial_pool(grid, "pooled", {"kind": "avg", "kernel_size": 2, "stride": 1},
                            input_sizes=(2, 4, *grid_shape))
    tokens = g.reshape(pooled, pooled.dims, "tokens")
    tokens.producer.attrs.update(physical_shape=("batch", 4 if same else 2, out), source_batch_axis=0)
    g.loss(g.linear(tokens, g.dim("classes"), "W_out"))
    return g


def embedding_graph():
    """A lookup with a padding index and its tied transpose readout."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    e = g.linear(g.input("tokens", vocab), d, "table")
    e.producer.attrs["embedding"] = {"padding_idx": 0}
    g.loss(g.linear(g.act(e, "gelu", name="act"), vocab, "readout", shared="table", scale=None, free_axes=("width",)))
    return g


def scalar_gain_graph():
    """A scalar gain whose changes a linear map carries to a norm as a rescaling of its whole input (dead whole), next
    to a per-feature gain (live) on the same path."""
    g = Graph()
    h, d = dense(g)
    x = g.linear(g.gain(g.gain(h, "scalar", ()), "feature", (d,)), d, "W")
    g.loss(g.linear(g.norm(x, "ln", eps=0.0), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def elementwise_graph():
    """The elementwise ops with and without parameters: gains (one per head), biases, offsets, lerp, products,
    scales, a normalised residual, a layer norm over one head's features, and a zero branch."""
    g = Graph()
    h, d = dense(g)
    heads, hd = g.dim("heads", width=1), g.dim("head_dim")
    x = g.linear(h, (heads, hd), "W_x")
    gated = g.mul(g.gain(x, "gain", (heads,)), g.act(g.linear(h, (heads, hd), "W_gate"), "silu"), "gated")
    shifted = g.offset(g.bias(gated, "bias"), "shifted", value=1.0)
    mixed = g.lerp(shifted, g.norm(x, "ln", over=(hd,), kind="layer"), "lerp", "lerp_w", dims=(hd,))
    flat = g.reshape(g.scale(mixed, None, "scaled"), (d,), "flat")
    stream = g.stream(h, "stream", Mono.of(depth=1))
    stream = g.residual(stream, g.add(flat, g.zero(flat, "nothing"), "branch"), "res", normalized="step")
    g.loss(g.linear(g.dropout(stream, name="drop"), g.dim("out"), "W_out"))
    return g


def same_operands_graph():
    """lerp and a normalised residual of a tensor with itself: the weight multiplies x - x, an exact zero."""
    g = Graph()
    h, d = dense(g)
    stream = g.residual(g.stream(h, "stream", Mono.of(depth=1)), h, "res", normalized="step")
    g.loss(g.linear(g.lerp(stream, stream, "lerp", "lerp_w", dims=(d,)), g.dim("out"), "W_out"))
    return g


def block_loss_graph():
    """A residual stream whose block feeds an auxiliary loss of its own (as a selector's objective): a loss at every
    layer, so every layer's auxiliary head is live."""
    g = Graph()
    h, d = dense(g)
    stream = g.stream(h, "stream", Mono.of(depth=1))
    branch = g.act(g.linear(g.norm(stream, "ln"), d, "W_branch"), "gelu", "branch")
    g.loss(g.linear(branch, g.dim("aux"), "W_aux"))
    g.loss(g.linear(g.residual(stream, g.linear(branch, d, "W_back"), "res"), g.dim("out"), "W_out"))
    return g


def unrouted_graph():
    """Routing over four experts whose last score is the constant zero: that expert's weight is zero whenever it is
    routed (its router logits of either sign, so it sometimes is)."""
    g = Graph()
    h, d = dense(g)
    live, one, experts, top = g.dim("live"), g.dim("one"), g.dim("experts", base_size=4), g.dim("top", base_size=2)
    scores = g.concat([g.linear(h, live, "W_router"),
                       g.zero(g.linear(h, one, "W_dummy"), "silent")], (experts,), "scores")
    values = g.grouped(h, experts, d, "W_experts")
    g.loss(g.linear(g.route(scores, values, experts, top, "routed"), g.dim("out"), "W_out"))
    return g


def fused_attention_graph(bias: bool = True, key_readout: bool = False, parts: int = 3, detached: bool = False):
    """Attention whose queries, keys and values are the first three of ``parts`` equal parts of one fused map (``bias``:
    with a bias; the rest unread), the keys through an identity activation (timm's ``k_norm``); with ``key_readout``
    the loss also reads the keys (``detached``: through a stop-gradient)."""
    g = Graph()
    h, d = dense(g)
    heads, head_dim, out = g.dim("heads", width=1), g.dim("head_dim"), g.dim("out")
    fused = g.linear(h, g.dim("fused", width=1), "W_qkv")
    fused = g.bias(fused, "b_qkv") if bias else fused
    flat = [g.slice(fused, (d,), f"{x}_flat", select={0: (Fraction(i, parts), Fraction(i + 1, parts))})
            for i, x in enumerate("qkv")]
    q, k, v = (g.reshape(t, (heads, head_dim), x) for t, x in zip(flat, "qkv"))
    k = g.act(k, "identity", "k_norm")
    attended = g.attend(g.softmax(g.contract(q, k, over=head_dim, name="scores"), "probs"), v, "attended")
    y = g.linear(g.reshape(attended, (d,), "merge"), out, "W_out")
    keys = g.stop_gradient(flat[1], "k_detached") if detached else flat[1]
    g.loss(g.add(y, g.linear(keys, out, "W_read"), "both") if key_readout else y, CROSS_ENTROPY)
    return g


FUSED = {"fused": 12, "heads": 2, "head_dim": 2}


def case(kind):
    built = conformance_cases()[kind]
    options = dict(built.kwargs)
    return built.graph, {"sizes": options["base"], "seq": options.get("seq", SEQ), "batch": options.get("batch", BATCH)}


INEXACT = {"keymask", "spatial_pool", "route", "unrouted", "feature_softmax",    # a top-k, a max: selections by value
           "stop_gradient", "hyper_residual", "mlp_relu", "dropout", "completep_transformer", "stream_map"}   # relu: its active set
GRAPHS = {      # name -> (graph builder, generic_model kwargs)
    **{f"case_{kind}": case(kind) for kind in conformance_cases()},
    "mlp_gelu": (lambda: models.mlp(act="gelu"), {}),
    "mlp_relu": (models.mlp, {}),
    "transformer": (models.transformer, {"sizes": {"d_model": 16}}),
    "transformer_qk_norm": (lambda: models.transformer(qk_norm=True), {"sizes": {"d_model": 16}}),
    "gpt": (models.gpt, {"sizes": {"ctx": SEQ, "d_model": 16}}),
    "gqa_biases": (lambda: models.deep_transformer(qk_norm=False, biases=True, kv_groups=True),
                   {"sizes": {"d_model": 16}}),
    "completep_transformer": (models.completep_transformer, {"sizes": {"d_model": 16}}),
    "attention_block": (models.attention_block, {"sizes": {"d_model": 16}}),
    "dropout_attention": (models.dropout_attention, {"sizes": {"d_model": 16}}),
    "positions": (positions_graph, {"sizes": {"half": 2, "block": 2}}),
    "features": (features_graph, {"sizes": {"wide": 8, "half": 4}}),
    "batch_concat": (batch_graph, {"seq": 4}),
    "grouped_query": (grouped_query_graph, {"sizes": {"d": 16, "kv": 2}}),
    "grouped_query_sink": (lambda: grouped_query_graph(True), {"sizes": {"d": 16, "kv": 2}}),
    "window_blocks": (window_blocks_graph, {"sizes": {"d": 16, "block": 2, "half": 2}}),
    "masked_scores": (masked_scores_graph, {"sizes": {"block": 2}}),
    "delta_plain": (lambda: delta_graph(False, None, False), {"sizes": {"hv": 16}}),
    "delta_head_decay": (lambda: delta_graph(True, "head", False), {"sizes": {"hv": 16}}),
    "delta_gated": (lambda: delta_graph(False, "channel", True), {"sizes": {"hv": 16}}),
    "conv": (conv_graph, {"seq": 9}),
    "conv_grouped": (lambda: conv_graph(groups=2), {"seq": 9}),
    "conv_reflect": (lambda: conv_graph(padding_mode="reflect"), {"seq": 9}),
    "conv_same": (lambda: conv_graph(same=(3, 1)), {"seq": 9}),
    "conv_same_even_dilated": (lambda: conv_graph(same=(2, 3)), {"seq": 9}),
    "conv1d_same": (lambda: conv_graph(rank=1, same=(3, 1)), {"seq": 9}),
    "conv1d_same_even_dilated": (lambda: conv_graph(rank=1, same=(2, 3)), {"seq": 9}),
    "conv1d": (lambda: conv_graph(rank=1), {"seq": 9}),
    "conv1d_grouped": (lambda: conv_graph(groups=2, rank=1), {"seq": 9}),
    "conv1d_replicate": (lambda: conv_graph(padding_mode="replicate", rank=1), {"seq": 9}),
    "embedding": (embedding_graph, {}),
    "elementwise": (elementwise_graph, {"sizes": {"d": 16}}),
    "scalar_gain": (scalar_gain_graph, {"sizes": {"d": 16}}),
    "same_operands": (same_operands_graph, {}),
    "block_loss": (block_loss_graph, {}),
    "unrouted": (unrouted_graph, {"sizes": {"live": 3, "one": 1, "experts": 4, "top": 2}}),
    "fused_attention": (fused_attention_graph, {"sizes": FUSED}),
    "fused_attention_no_bias": (lambda: fused_attention_graph(bias=False), {"sizes": FUSED}),
    "fused_attention_key_read": (lambda: fused_attention_graph(key_readout=True), {"sizes": FUSED}),
    "fused_attention_key_detached": (lambda: fused_attention_graph(key_readout=True, detached=True), {"sizes": FUSED}),
}


@pytest.fixture(scope="module")
def checked_kinds():
    return {}


@pytest.mark.parametrize("name", sorted(GRAPHS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_demand_matches_autograd(name, seed, checked_kinds):
    build, kwargs = GRAPHS[name]
    seen = set() if seed == 0 else None
    check(build(), seed, name.removeprefix("case_") not in INEXACT, seen=seen, **kwargs)
    if seen is not None:
        checked_kinds[name] = seen


@pytest.mark.parametrize("name", sorted(GRAPHS))
def test_whole_invariant_parameters_are_onsets(name):
    """The parameters whose every copy is dead whole by invariance (entry-level, on the executed tape) are exactly those
    `onset.invariant_params` finds by its whole-tensor sweep of the graph (gpt's key biases)."""
    build, kwargs = GRAPHS[name]
    graph = build()
    model, inputs = generic_model(graph, 0, **kwargs)
    live = liveness(model, inputs=inputs)
    whole: dict[str, bool] = {}
    for key, mask in live.params.items():
        param = key.rsplit("__", 1)[0]
        whole[param] = whole.get(param, True) and not mask.any() and key in live.invariant
    assert {p for p, flag in whole.items() if flag} == invariant_params(graph)


def _completep_scores(monkeypatch, between):
    """completep_transformer with ``between`` (graph, scores) -> scores in place of its ALiBi offset on the scores."""
    monkeypatch.setattr(Graph, "offset", lambda graph, x, *args, **kwargs: between(graph, x))
    graph = models.completep_transformer()
    monkeypatch.undo()
    return graph


def _with_table(table, name="scores_scale"):
    """A fixed multiplier table, laid out as its input is executed."""
    def scale(graph, x):
        y = graph.scale(x, Mono.of(), name)
        y.producer.attrs["table_value"] = table
        return y
    return scale


def _completep_keys(monkeypatch, between):
    """completep_transformer with ``between`` (graph, keys) -> keys applied to the scores' keys operand."""
    contract = Graph.contract
    monkeypatch.setattr(Graph, "contract",
                        lambda graph, q, k, **kwargs: contract(graph, q, between(graph, k), **kwargs))
    graph = models.completep_transformer()
    monkeypatch.undo()
    return graph


def _b_k_lr(graph, optimizer):
    return parameterize(derive_for(graph, optimizer), optimizer)["b_k"].lr


@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=["sgd", "adam", "muon"])
def test_a_key_bias_stays_frozen_through_ops_that_keep_a_key_constant_shift(monkeypatch, optimizer):
    """A fixed offset (ALiBi's table, a scalar) and a scalar scale between the scores and the softmax keep a key bias's
    key-constant shift: b_k is frozen as without them. A table varying along the keys does not: b_k trains."""
    def lr(graph):
        return _b_k_lr(graph, optimizer)

    assert lr(_completep_scores(monkeypatch, lambda graph, x: x)) is None
    assert lr(models.completep_transformer()) is None
    assert lr(_completep_scores(monkeypatch, lambda graph, x: Offset.offset(graph, x, "shifted", value=1.5))) is None
    assert lr(_completep_scores(monkeypatch, lambda graph, x: graph.scale(x, Mono.of(), "scaled"))) is None
    assert lr(_completep_scores(monkeypatch, _with_table([[[[1.0], [2.0], [3.0]]]]))) is not None


@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=["sgd", "adam", "muon"])
def test_a_scale_passes_a_position_shift_only_where_its_table_is_the_same_at_every_position(monkeypatch, optimizer):
    """A scale on the keys (laid out batch, positions, heads, head_dim) between b_k and the scores: by a scalar or a
    table the same at every position, b_k's shift stays the same at every key (frozen); by one varying over positions,
    q . (b_k c_j) varies along the keys and b_k trains."""
    assert _b_k_lr(_completep_keys(monkeypatch, lambda graph, k: graph.scale(k, Mono.of(), "keys_scale")),
                   optimizer) is None
    assert _b_k_lr(_completep_keys(monkeypatch, _with_table([[[[2.0]]]], "keys_scale")), optimizer) is None
    assert _b_k_lr(_completep_keys(monkeypatch, _with_table([[[[1.0]], [[2.0]], [[3.0]]]], "keys_scale")),
                   optimizer) is not None


@pytest.mark.parametrize("name", sorted(GRAPHS))
def test_invariance_rules_are_unions_of_single_kinds(name):
    """`Primitive.derived_invariance`'s contract, which liveness's entry-level pass relies on: on every op of every checked
    graph (each primitive's conformance graph among them), the rule at any set of output kinds is the union of its
    rules at none and at each single kind."""
    for op in GRAPHS[name][0]().ops:
        blank = [frozenset()] * len(op.inputs)
        single = {kind: of(op).derived_invariance(op, frozenset({kind}), blank) for kind in ALL}
        none = of(op).derived_invariance(op, frozenset(), blank)
        for size in range(1, len(ALL) + 1):
            for out in itertools.combinations(sorted(ALL), size):
                union = [frozenset().union(none[slot], *(single[kind][slot] for kind in out))
                         for slot in range(len(none))]
                assert of(op).derived_invariance(op, frozenset(out), blank) == union, (op.output.name, out)


def test_every_kind_checked(checked_kinds):
    """Every primitive's rule runs in some checked graph."""
    seen = set().union(*(checked_kinds[name] if name in checked_kinds else kinds(build(), **kwargs)
                         for name, (build, kwargs) in GRAPHS.items()))
    assert seen == KINDS, sorted(KINDS - seen)


def test_loss_reads_masked_scores():
    """A loss reading every entry of masked scores (the default roots) demands only the visible ones upstream."""
    model, inputs = generic_model(masked_scores_graph(), 0, sizes={"block": 2})
    live = liveness(model, inputs=inputs)
    q, k = torch.arange(SEQ)[:, None], torch.arange(SEQ)[None]
    window = ((k <= q) & (q - k < 2)).expand(BATCH, SEQ, SEQ)
    blocks = (torch.arange(SEQ // 2)[None] < q // 2).expand(BATCH, SEQ, SEQ // 2)
    for name, expected in (("scores", window), ("far_scores", blocks)):
        assert torch.equal(live.tensors[(name, 0)], expected), name


KEY_SLICE = {"b_qkv__0": [False] * 4 + [True] * 4 + [False] * 4}


@pytest.mark.parametrize("bias, key_readout, detached, invariant, local", [
    (True, False, False, KEY_SLICE, {}),
    (False, False, False, {}, {}),
    (True, True, False, {}, {}),
    (True, True, True, KEY_SLICE, KEY_SLICE),
])
def test_fused_key_bias_slice_is_invariant(bias, key_readout, detached, invariant, local):
    """One bias on a fused query / key / value map: its key third shifts every score of a query by one constant, which
    the softmax over keys ignores, so only that slice is dead (entry-level invariance through the slices' index maps);
    silent without the bias, or when the loss also reads the keys. Keys read through a stop-gradient leave its gradient
    zero, but a finite change reaches the loss: dead to small changes only (`local`). Autograd agrees
    (`test_demand_matches_autograd`); the executed finite change, `test_lint`."""
    model, inputs = generic_model(fused_attention_graph(bias, key_readout, detached=detached), 0, sizes=FUSED)
    live = liveness(model, inputs=inputs)
    assert {key: mask.tolist() for key, mask in live.invariant.items()} == invariant
    assert {key: mask.tolist() for key, mask in live.local.items()} == local
    assert all(live.dead_slices(key) == {"fused": [4, 5, 6, 7]} for key in invariant) and not live.dead


@pytest.mark.parametrize("readout, invariant", [(None, {"b_k"}), ("plain", set()), ("detached", set())])
def test_finite_invariance_sees_a_stop_gradient_read(readout, invariant):
    """`onset.invariant_params` under every finite change (`lint`'s fallback where liveness does not run): the loss
    ignores a key bias through the softmax, unless it also reads the keys, through a stop-gradient too."""
    g = Graph()
    h, d = dense(g)
    heads, head_dim, out = g.dim("heads", width=1), g.dim("head_dim"), g.dim("out")
    q, v = (g.linear(h, (heads, head_dim), name) for name in ("W_q", "W_v"))
    k = g.bias(g.linear(h, (heads, head_dim), "W_k"), "b_k")
    attended = g.attend(g.softmax(g.contract(q, k, over=head_dim, name="scores"), "probs"), v, "attended")
    y = g.linear(g.reshape(attended, (d,), "merge"), out, "W_out")
    if readout is not None:
        keys = g.stop_gradient(k, "k_detached") if readout == "detached" else k
        y = g.add(y, g.linear(g.reshape(keys, (d,), "k_flat"), out, "W_read"), "both")
    g.loss(y)
    assert invariant_params(g, finite=True, every=True) == invariant


def test_unrouted_expert_dead():
    """An expert whose score is the constant zero is never weighted: its member of the grouped weight is dead."""
    model, inputs = generic_model(unrouted_graph(), 0, sizes={"live": 3, "one": 1, "experts": 4, "top": 2})
    live = liveness(model, inputs=inputs)
    assert live.dead_slices("W_experts__0") == {"experts": [3]}
    assert "W_dummy__0" in live.dead


@pytest.mark.parametrize("mask", ["causal", "none"])
def test_softmax_shift_is_an_invariance_cut(mask):
    """A score shift the same along the keys is invisible to the causal and the unmasked softmax (its gradient
    cancels, checked; claims.KEY_POSITION_NULL)."""
    graph = Graph()
    features, heads, head_dim = graph.dim("features"), graph.dim("heads", width=1), graph.dim("head_dim")
    hidden = graph.linear(graph.input("x", features, encoding="dense"), (heads, head_dim), "hidden")
    shifted = graph.bias(graph.contract(hidden, hidden, over=head_dim, name="scores"), "score_shift", dims=(heads,))
    graph.loss(graph.softmax(shifted, "probabilities", mask=mask), CROSS_ENTROPY)
    assert check(graph).reasons == {"score_shift__0": (Cut("invariant", "softmax 'probabilities'@0"),)}


def _chain_with_dead_linear(dead: bool):
    g = Graph()
    h, d = dense(g)
    t = g.act(h, "gelu", name="act")
    dead_tensor = g.linear(h, d, "dead") if dead else None
    g.loss(g.linear(t, g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g, dead_tensor


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
def test_conformance_compares_only_the_derived_graph_past_a_dead_op(optimizer):
    """The executed model is the derivation's pruned graph: a dead linear has no row and is not a KeyError."""
    graph, _ = _chain_with_dead_linear(True)
    checks = conformance(graph, optimizer, "d", ratios=(2, 4, 8), base={"d": 16, "in": 8, "out": 8}, batch=2, seq=1,
                         seeds=2)
    names = {c.name for c in checks}
    assert checks and not any("dead" in name for name in names)


def test_conformance_runs_past_a_loss_invariant_gain():
    """A scalar gain before an eps = 0 norm is frozen by the derivation, not measured (its gradient is a rounding zero)."""
    graph = scalar_gain_graph()
    derivation = derive(graph)
    assert "scalar" in derivation.unstepped
    checks = conformance(graph, ADAM, "d", ratios=(2, 4, 8), base={"d": 16, "in": 8, "out": 8}, batch=2, seq=1, seeds=2)
    assert checks and ("param", "scalar") not in {(c.quantity, c.name) for c in checks}


def test_assumptions_naming_dead_tensors_are_dropped_with_them():
    """Every name-carrying field is validated on the user's graph and loses the entries naming pruned items."""
    graph, dead = _chain_with_dead_linear(True)
    reference = derive(_chain_with_dead_linear(False)[0])
    for field in ("init_coherent",):
        d = derive(graph, Assumptions(**{field: ((dead, tuple(d.name for d in dead.producer.inputs[0].dims)),)}))
        assert getattr(d.assumptions, field) == ()
        assert d.scales == reference.scales
    d = derive(graph, Assumptions(depth_tied=(dead.name,), copy_common=(dead.name,), grown_starts=(dead.name,),
                                  update_ranks=(("dead", Mono.of(d=1)),), structures=(("dead", "flat"),)))
    assert not d.assumptions.depth_tied and not d.assumptions.copy_common and not d.assumptions.grown_starts
    assert not dict(d.assumptions.update_ranks) and "dead" not in dict(d.assumptions.structures)


def test_lint_reads_a_gain_through_its_row_view_of_a_matrix_parameter():
    """``h * att[0]`` reads row 0 of a (2, width) parameter through a view (`ParameterMap`): liveness runs the gain on
    that row, and row 1, which no op reads, is dead."""
    from torch import nn

    from tensor_engine import lint
    from tensor_engine.frontend import trace

    class RowGain(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width, self.proj, self.head = width, nn.Linear(width, width, bias=False), nn.Linear(width, 4)
            self.att = nn.Parameter(torch.randn(2, width))

        def forward(self, x):
            return self.head(self.proj(x) * self.att[0])

    traced = trace(RowGain, lambda m: (torch.randn(2, 4, m.width),), (8, 16), {"x": "BTF"})
    (gain,) = [op for op in traced.graph.ops if op.kind == "gain"]
    dead = [f for f in lint(traced) if f.kind == "dead"]
    assert [(f.params, f.reason) for f in dead] == [
        (("att",), f"never reaches the loss (axis 0 [1]): gain '{gain.output.name}'@0 reads only part of its "
                   "parameter")]


def test_a_positive_routers_unselected_member_reads_live():
    """Not derived (`docs/todo.md` O13): with a sigmoid router the constant-zero member is never selected, so its score
    gets no gradient, but positivity is not derived and its score entries read live; no parameter changes (its fixed
    score passes no gradient upstream: `W_dummy` is dead either way)."""
    g = Graph()
    h, d = dense(g)
    live, one, experts, top = g.dim("live"), g.dim("one"), g.dim("experts", base_size=4), g.dim("top", base_size=2)
    scores = g.concat([g.act(g.linear(h, live, "W_router"), "sigmoid"), g.zero(g.linear(h, one, "W_dummy"), "silent")],
                      (experts,), "scores")
    routed = g.route(scores, g.grouped(h, experts, d, "W_experts"), experts, top, "routed")
    g.loss(g.linear(routed, g.dim("out"), "W_out"))
    model, inputs = generic_model(g, 0, sizes={"live": 3, "one": 1, "experts": 4, "top": 2})
    found = liveness(model, inputs=inputs)
    assert found.tensors[("scores", 0)][..., 3].all()
    assert not found.params["W_dummy__0"].any() and found.dead_slices("W_experts__0") == {"experts": [3]}


@pytest.mark.parametrize("name, kwargs", [("topk_moe", {"growing_experts": False}), ("gated_residual", {}),
                                          ("cat_norm", {})])
def test_the_executed_model_takes_the_graphs_exact_extents_and_concat_sums(name, kwargs):
    """A dim with an exact extent executes at it, a concatenation's dim at the sum of its parts' (not every dim at 4):
    `lint` reads these graphs instead of failing `GraphModel`'s shape check."""
    from tensor_engine import lint
    graph = getattr(models, name)(**kwargs)
    model, _ = executed(graph)
    for d in graph.dims.values():
        if d.extent is not None:
            assert model.shape.size(graph, d.name) == d.extent
    for op in graph.ops:
        if op.kind == "concat":
            axis = op.output.dims.index(op.attrs["axis"])
            assert model.shape.size(graph, op.output.dims[axis].name) == sum(
                model.shape.size(graph, x.dims[axis].name) for x in op.inputs) == 8
    lint(graph)


def test_a_concat_reading_a_dim_that_a_later_concat_fixes_sums_its_final_extent():
    g = Graph()
    d, e, n = g.dim("d", width=1), g.dim("e", width=1), g.dim("n", width=1)
    x = g.input("x", g.dim("in"))
    h = g.linear(x, d, "W_d")
    early = g.concat([h, g.linear(x, n, "W_n")], (e,), "early")
    late = g.concat([g.linear(x, n, "W_a"), g.linear(x, n, "W_b")], (d,), "late")
    g.loss(g.linear(g.add(g.add(late, h, "res"), g.linear(early, d, "W_e"), "res2"), g.dim("out"), "W_o"))
    model, _ = executed(g)
    size = lambda name: model.shape.size(g, name)    # noqa: E731
    assert size("d") == 2 * size("n") and size("e") == size("d") + size("n")


def _dim_cycle():
    g = Graph()
    d, e, n = g.dim("d", width=1), g.dim("e", width=1), g.dim("n", width=1)
    x = g.input("x", g.dim("in"))
    y = g.concat([g.linear(x, d, "W_d"), g.linear(x, n, "W_n")], (e,), "y")
    w = g.concat([y, g.linear(x, n, "W_m")], (d,), "w")
    g.loss(g.linear(w, g.dim("out"), "W_o"))
    return g


def test_concats_that_fix_each_others_dims_without_end_are_refused_not_looped():
    from tensor_engine import lint
    from tensor_engine.liveness import Unexecuted
    g = _dim_cycle()
    with pytest.raises(Unexecuted, match="fix each other's extents without end"):
        executed(g)
    assert any("fix each other's extents" in str(f) for f in lint(g))


def test_two_concats_fixing_one_dim_to_different_extents_are_refused():
    from tensor_engine import lint
    from tensor_engine.liveness import Unexecuted
    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n", width=1)
    x = g.input("x", g.dim("in"))
    a, b = g.linear(x, n, "W_a"), g.linear(x, n, "W_b")
    first = g.concat([a, b], (d,), "first")
    second = g.concat([a, b, g.linear(x, n, "W_c")], (d,), "second")
    g.loss(g.linear(g.add(first, second, "sum"), g.dim("out"), "W_o"))
    with pytest.raises(Unexecuted, match="fixed to different extents"):
        executed(g)
    assert any("fixed to different extents" in str(f) for f in lint(g))


def test_an_input_executed_layout_is_its_physical_layout_with_or_without_its_positions():
    """``x`` laid out (batch, 3 positions, in): executed on all three axes or on (batch, in); any other executed
    layout is refused, not guessed."""
    from tensor_engine.liveness import Unexecuted
    g = Graph()
    x = g.input("x", g.dim("in"), encoding="dense")
    x.layout = ("batch", 3, x.dims[0])
    g.loss(g.linear(g.linear(x, g.dim("d", width=1), "W"), g.dim("out"), "W_o"))
    shapes = {layout: tuple(executed(g, layouts={"x": layout})[1]["x"].shape) for layout in ((0, 1, 2), (0, 1))}
    assert shapes == {(0, 1, 2): (2, 3, 4), (0, 1): (2, 4)}
    with pytest.raises(Unexecuted, match=r"input x: an executed layout of 4 axes is neither its physical layout"):
        executed(g, layouts={"x": (0, 1, 2, 3)})


def test_a_packed_feature_input_executes_at_its_features_product():
    """An input laid (batch, positions, head_dim x heads) in one axis executes as one laid in two, its axes merged."""
    def executed_query(packed: bool):
        g = Graph()
        heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
        q, k = (g.input(name, (heads, head_dim), encoding="dense") for name in "qk")
        g.contract(q, k, over=head_dim, name="scores")
        features = (("mul", head_dim, heads),) if packed else (head_dim, heads)
        q.layout = k.layout = ("batch", g.seq, *features)
        return tuple(executed(g)[1]["q"].shape)
    assert executed_query(True) == (*executed_query(False)[:2], math.prod(executed_query(False)[2:]))
