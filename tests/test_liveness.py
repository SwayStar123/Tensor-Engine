"""Index-level liveness (`liveness`) against autograd: at a generic point (every parameter random, random inputs, a
random linear functional of a random subset of the roots' entries), an index is predicted demanded iff its gradient is
nonzero, and a parameter copy predicted live iff its gradient is."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import pytest
import torch

from tensor_engine import roles
from tensor_engine.liveness import liveness
from tensor_engine.model_zoo import models
from tensor_engine.parameterize import Rule
from tensor_engine.exponents import ONE
from tensor_engine.graph import Graph
from tensor_engine.primitives import conformance_cases
from tensor_engine.primitives.base import lead_shape
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import _draw_inputs

BATCH, SEQ = 2, 5
NOISE = 1e-9        # relative to the largest parameter gradient: below it a gradient is rounding noise of an exact zero


def generic_model(graph, size: int = 4, depth: int = 2, seed: int = 0, sizes=None, seq: int = SEQ):
    """A float64 `GraphModel` of ``graph`` at a generic point: every dim ``size`` (``sizes``: per-dim overrides; a token
    vocabulary at least ``seq``), each stream ``depth`` blocks, every parameter drawn from a standard normal
    (zero-initialised ones included), free multipliers 1, and ``seq`` positions of distinct tokens (a repeated token
    makes two positions identical, which is not a generic point)."""
    rules = {name: Rule(name, "check", ONE, ONE, ONE if p.trainable else None, ONE if p.trainable else None,
                        plain_step=True) for name, p in graph.params.items()}
    tokens = {t.dims[0].name: seq for t in graph.tensors.values() if t.producer is None and t.encoding == "one_hot"}
    sizes = {**tokens, **(sizes or {})}
    shape = Shape({d: sizes.get(d, size) for d in graph.dims}, dict.fromkeys(graph.scaling_axes, 1.0),
                  {s: depth for s in roles.blocks(graph)})
    torch.manual_seed(seed)
    model = GraphModel(graph, None, rules, shape).double()
    model.factors = {op.output.name: 1.0 for op in graph.free_scales}
    with torch.no_grad():
        for p in model.params.values():
            p.normal_()
    inputs = _draw_inputs(graph, shape, BATCH, seq)
    for t in graph.tensors.values():
        if t.producer is None and t.encoding == "one_hot":
            ids = torch.stack([torch.randperm(inputs[t.name].shape[-1])[:seq] for _ in range(BATCH)])
            inputs[t.name] = torch.nn.functional.one_hot(ids, inputs[t.name].shape[-1]).double()
    return model, inputs


def autograd_support(model, inputs, roots, seed: int):
    """Per (tensor, layer): which non-feature indices have a nonzero gradient of a random functional of ``roots``'
    demanded entries; per parameter copy: whether its gradient is nonzero."""
    model.tape = []
    model(None, inputs=inputs)
    tape, model.tape = model.tape, None
    gen = torch.Generator().manual_seed(seed)
    loss = 0
    for op, layer, xs, out in tape:
        if out.requires_grad:
            out.retain_grad()
    tape = [step for step in tape if step[3].requires_grad]       # a detached output has no gradient to observe
    for name, mask in roots.items():
        out = [out for op, _, _, out in tape if op.output.name == name][-1]
        lead = lead_shape(graph_tensor(model, name), out.shape)
        weights = torch.randn(out.shape, generator=gen, dtype=out.dtype)
        keep = mask.reshape(*lead, *[1] * (out.dim() - len(lead)))
        loss = loss + (out.nan_to_num(neginf=0.0) * weights * keep).sum()       # 0 * -inf of an undemanded masked score
    loss.backward()
    support = {}
    for op, layer, xs, out in tape:
        lead = lead_shape(op.output, out.shape)
        grad = torch.zeros(out.shape, dtype=out.dtype) if out.grad is None else out.grad
        nonzero = grad.reshape(*lead, -1).ne(0).any(-1) if grad.numel() else torch.zeros(lead, dtype=torch.bool)
        key = (op.output.name, layer)
        support[key] = nonzero if key not in support else support[key] | nonzero
    top = max(p.grad.abs().max() for p in model.params.values() if p.grad is not None)
    params = {k: p.grad is not None and bool((p.grad.abs() > NOISE * top).any())
              for k, p in model.params.items() if p.requires_grad}
    return support, params


def graph_tensor(model, name):
    return model.graph.tensors[name]


def random_roots(model, inputs, seed: int):
    """Each loss / returned tensor demanded at a random nonempty subset of its finite non-feature indices (a loss reads
    no masked score)."""
    model.tape = []
    with torch.no_grad():
        model(None, inputs=inputs)
    tape, model.tape = model.tape, None
    gen = torch.Generator().manual_seed(seed)
    roots = {}
    for t in {t for t in (*model.graph.loss_inputs, *model.graph.return_inputs) if t.producer is not None}:
        out = [out for op, _, _, out in tape if op.output is t][-1]
        lead = lead_shape(t, out.shape)
        finite = torch.isfinite(out).reshape(*lead, -1).all(-1)
        mask = (torch.rand(lead, generator=gen) < 0.5) & finite
        mask.view(-1)[torch.multinomial(finite.view(-1).double(), 1, generator=gen)] = True
        roots[t.name] = mask
    return roots


def assert_exact(graph, seed: int = 0, exact: bool = True, **kwargs):
    """Predicted-dead entries and parameter copies have exactly zero gradient; with ``exact`` (every op analytic, so
    no Jacobian entry vanishes on a set of positive measure), predicted-live ones have a nonzero one."""
    model, inputs = generic_model(graph, seed=seed, **kwargs)
    roots = random_roots(model, inputs, seed)
    live = liveness(model, inputs=inputs, roots=roots)
    support, params = autograd_support(model, inputs, roots, seed)
    for key, grad in support.items():
        predicted = live.tensors[key]
        assert torch.equal(predicted, grad) if exact else not (grad & ~predicted).any(), (key, predicted, grad)
    for key, nonzero in params.items():
        assert nonzero <= live.params[key] and (live.params[key] == nonzero or not exact),             (key, live.params[key], nonzero, live.reasons.get(key))
    return live


def case(kind):
    return lambda: conformance_cases()[kind].graph()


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
    """A concatenation along features and a first-position readout (the slice drops the position axis)."""
    g = Graph()
    h, d = dense(g)
    wide = g.dim("wide", width=1)
    cat = g.concat([g.linear(h, d, "W_a"), g.act(g.linear(h, d, "W_b"), "gelu")], (wide,), "cat")
    g.loss(g.linear(g.slice(cat, (wide,), "first", position_index=(1, 0)), g.dim("out"), "W_out"))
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
    over a causal window of two keys (unit-norm queries and keys keep the softmax away from saturation, where rounding
    zeroes a gradient that is not zero)."""
    g = Graph()
    h, d = dense(g)
    heads, kv, hd = g.dim("heads", width=1), g.dim("kv", width=1), g.dim("head_dim")
    unit = dict(over=(hd,), kind="l2", gain=False)
    q = g.rope(g.norm(g.linear(h, (heads, hd), "W_q"), "q_unit", **unit), "q_rot", hd)
    k = g.expand(g.rope(g.norm(g.linear(h, (kv, hd), "W_k"), "k_unit", **unit), "k_rot", hd), (heads, hd), "k_all")
    v = g.expand(g.linear(h, (kv, hd), "W_v"), (heads, hd), "v_all")
    scores = g.keymask(g.contract(q, k, over=hd, name="scores"), "recent", "window", count=2)
    probs = g.sink_softmax(scores, "probs", mask="none") if sink else g.softmax(scores, "probs", mask="none")
    g.loss(g.linear(g.reshape(g.attend(probs, v, "attended"), (d,), "merge"), g.dim("out"), "W_out"))
    return g


def window_blocks_graph():
    """A joint softmax over a window of raw keys and the compressed keys of complete earlier blocks (no top-k)."""
    g = Graph()
    h, d = dense(g)
    heads, hd, block = g.dim("heads", width=1), g.dim("head_dim"), g.dim("block")
    q, kv = g.linear(h, (heads, hd), "W_q"), g.linear(h, (heads, hd), "W_kv")
    pooled = g.pool(kv, g.linear(h, (heads, hd), "W_z"), block, "pooled")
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


def delta_graph(erase: bool, decay: bool, beta: bool):
    """The scan without a decay, a write strength or the erasure (a gated linear attention), or with a scalar decay."""
    g = Graph()
    h, d = dense(g)
    heads, dk, hv = g.dim("heads"), g.dim("dk", width=1), g.dim("hv", width=1)
    q, k, v = (g.linear(h, (heads, dk), f"W_{c}") for c in "qkv")
    gates = {"decay": g.act(g.linear(h, (heads,), "W_decay"), "sigmoid", "decay") if decay else None,
             "beta": g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta") if beta else None}
    o = g.delta_rule(q, k, v, gates["decay"], gates["beta"], "o", erase=erase)
    g.loss(g.linear(g.reshape(o, (hv,), "merge"), g.dim("out"), "W_out"))
    return g


def conv_graph():
    """A padded 2x2 convolution of a 2x2 image of channels, average-pooled and read out per pixel."""
    g = Graph()
    h, width = dense(g)
    image = g.reshape(h, h.dims, "image")
    image.producer.attrs.update(physical_shape=("batch", width, 2, 2), source_batch_axis=0)
    kernel, out = g.dim("kernel"), g.dim("channels", width=1)
    y = g.conv(image, out, kernel, "conv")
    y.producer.attrs["spatial"] = {"kernel_size": (2, 2), "padding": (1, 1)}
    grid = g.reshape(y, y.dims, "grid")
    grid.producer.attrs.update(physical_shape=("batch", out, 3, 3), source_batch_axis=0)
    pooled = g.spatial_pool(grid, "pooled", {"kind": "avg", "kernel_size": 2, "stride": 1}, input_sizes=(2, 4, 3, 3))
    tokens = g.reshape(pooled, pooled.dims, "tokens")
    tokens.producer.attrs.update(physical_shape=("batch", 4, out), source_batch_axis=0)
    g.loss(g.linear(tokens, g.dim("classes"), "W_out"))
    return g


def embedding_graph():
    """A one-hot lookup with a padding index and its tied transpose readout."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    e = g.linear(g.input("tokens", vocab), d, "table")
    e.producer.attrs["embedding"] = {"padding_idx": 0}
    g.loss(g.linear(g.act(e, "gelu", name="act"), vocab, "readout", shared="table", scale=None, free_axes=("width",)))
    return g


GRAPHS = {      # name -> (graph, every op analytic[, generic_model dim sizes])
    "mlp_gelu": (lambda: models.mlp(act="gelu"), True),
    "mlp_relu": (lambda: models.mlp(), False),
    "transformer": (models.transformer, True, {"sizes": {"d_model": 16}}),
    "gpt": (models.gpt, True, {"sizes": {"ctx": SEQ, "d_model": 16}}),
    "attention_block": (models.attention_block, True, {"sizes": {"d_model": 16}}),
    "dropout_attention_off": (lambda: models.dropout_attention(dropout=False), True, {"sizes": {"d_model": 16}}),
    "delta_rule": (case("delta_rule"), True, {"sizes": {"hv": 16}}),
    "shortconv": (case("shortconv"), True),
    "pool": (case("pool"), True, {"sizes": {"block": 2, "d2": 8}}),
    "sink_softmax": (case("sink_softmax"), True),
    "keymask": (case("keymask"), False, {"sizes": {"block": 2}}),     # top-k: the selected keys are value dependent
    "spatial_pool": (case("spatial_pool"), False, {"seq": 4}),        # max pooling: a window's winner is value dependent
    "spatial_transform": (case("spatial_transform"), True, {"seq": 4}),
    "unfold": (case("unfold"), True, {"seq": 4}),
    "position_mean": (case("position_mean"), True),
    "positions": (positions_graph, True, {"sizes": {"half": 2, "block": 2}}),
    "features": (features_graph, True, {"sizes": {"wide": 8}}),
    "batch_concat": (batch_graph, True, {"seq": 4}),
    "grouped_query": (grouped_query_graph, True, {"sizes": {"d": 16, "kv": 2}}),
    "grouped_query_sink": (lambda: grouped_query_graph(True), True, {"sizes": {"d": 16, "kv": 2}}),
    "window_blocks": (window_blocks_graph, True, {"sizes": {"d": 16, "block": 2}}),
    "masked_scores": (masked_scores_graph, True, {"sizes": {"block": 2}}),
    "delta_plain": (lambda: delta_graph(False, False, False), True, {"sizes": {"hv": 16}}),
    "delta_scalar_decay": (lambda: delta_graph(True, True, False), True, {"sizes": {"hv": 16}}),
    "delta_gated": (lambda: delta_graph(False, True, True), True, {"sizes": {"hv": 16}}),
    "conv_avg_pool": (conv_graph, True, {"seq": 4}),
    "embedding": (embedding_graph, True),
}


@pytest.mark.parametrize("name", sorted(GRAPHS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_demand_matches_autograd(name, seed):
    build, exact, *kwargs = GRAPHS[name]
    assert_exact(build(), seed, exact, **(kwargs[0] if kwargs else {}))


def test_loss_reads_masked_scores():
    """A loss reading every entry of masked scores (the default roots) demands only the visible ones upstream."""
    model, inputs = generic_model(masked_scores_graph(), sizes={"block": 2})
    live = liveness(model, inputs=inputs)
    q, k = torch.arange(SEQ)[:, None], torch.arange(SEQ)[None]
    window = ((k <= q) & (q - k < 2)).expand(BATCH, SEQ, SEQ)
    blocks = (torch.arange(SEQ // 2)[None] < q // 2).expand(BATCH, SEQ, SEQ // 2)
    roots = {"window": torch.ones_like(window), "blocks": torch.ones_like(blocks)}
    support, _ = autograd_support(model, inputs, roots, 0)
    for name, expected in (("scores", window), ("far_scores", blocks)):
        assert torch.equal(live.tensors[(name, 0)], expected) and torch.equal(support[(name, 0)], expected), name
