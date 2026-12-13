"""Shared fixtures of the first-step tests: the prediction (`step_constants.step_constants`), its measurement
(`validate.measure_first_step`) and the attention signal cases."""
import inspect
import math

import numpy as np
import torch

from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.assumptions import DataLaw
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from scipy import stats

from tensor_engine.validate import ERROR_RATE, _ratios_of, measure_first_step


def predict(graph, optimizer, base, ratios, batch, seq, data=None, init_law="gaussian"):
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    rules = parameterize(d, optimizer)
    model = GraphModel(graph, d, rules, Shape(base, _ratios_of(ratios), {}), init_law=init_law)
    return step_constants(model, optimizer, batch=batch, seq_len=seq, data=data, betas=DEFAULT_BETAS)


def hashed_seeds(count, block):
    """``count`` torch seeds, hashed (`numpy.random.SeedSequence` of ``block``): consecutive integer seeds of torch's
    generator give first-step statistics correlated over thousands of seeds (findings 2026-11-02)."""
    return tuple(int(seed) for seed in np.random.SeedSequence(block).generate_state(count, np.uint64))


def measure(graph, optimizer, base, ratios, batch, seq, seeds, **kw):
    # the seeds share one derivation (what `measure_first_step` derives by default for each); `_backward_pass` only reads it
    if "derivation" not in kw:
        default = inspect.signature(measure_first_step).parameters["init_independent_of"].default
        kw["derivation"] = derive_for(graph, optimizer, init_independent_of=kw.get("init_independent_of", default))
    return [measure_first_step(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=s, **kw) for s in range(seeds)]


def _selection_graph(index, between="tanh"):
    """A position selection (``index`` into 4 positions, repeats allowed) after a tanh or a dropout, or before a tanh
    ("selected tanh"), read out by the loss."""
    g = Graph()
    width = g.dim("width")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    if between == "dropout":
        h = g.dropout(h, 0.25, "drop")
    elif between == "tanh":
        h = g.act(h, "tanh", name="act")
    h = g.slice(h, (width,), "selected", position_index=(1, index))
    if between == "selected tanh":
        h = g.act(h, "tanh", name="act")
    g.loss(g.linear(h, g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g


def sampling_sds(runs: int, comparisons: int) -> float:
    """The standard errors a mean over ``runs`` may sit from its prediction by sampling alone: the two-sided Student-t
    quantile with runs - 1 degrees of freedom at `validate.ERROR_RATE` split over the test's ``comparisons``."""
    return float(stats.t.ppf(1 - ERROR_RATE / (2 * comparisons), runs - 1))


def ratios_of_gain(sc, ms):
    out = {}
    for key, p in sc.params.items():
        values = np.array([m.gain[key] for m in ms])
        out[key] = (p.gain / values.mean(), values.std() / math.sqrt(len(values)) / values.mean())
    return out


def assert_gains_within(sc, ms, keep, tol, gaps=()):
    """Every kept parameter's predicted / measured gain within ``tol(key)`` plus the sampling margin (`sampling_sds`, the
    kept parameters the comparisons), which ``tol`` must exceed (else the seeds are too few to resolve it). A parameter in
    ``gaps`` (a listed miss, `tests/known_misses.py`) must instead lie beyond it: it fails when the gap closes. All
    failures are reported."""
    gains = {key: v for key, v in ratios_of_gain(sc, ms).items() if keep(key)}
    gaps = set(gaps)
    assert gaps <= gains.keys(), ("listed gaps not measured", gaps - gains.keys())
    k = sampling_sds(len(ms), len(gains))
    failures = []
    for key, (ratio, se) in gains.items():
        allowance = tol(key)
        beyond = abs(ratio - 1) > allowance + k * se
        if k * se > allowance:
            failures.append((key, "underpowered: raise the seeds", k * se, allowance))
        elif beyond != (key in gaps):
            failures.append((key, "gap closed: remove it from tests/known_misses.py" if key in gaps else "off", ratio,
                             se))
    assert not failures, failures


def check(sc, ms, names, tol, gaps=()):
    assert_gains_within(sc, ms, lambda key: key[0] in names, lambda key: tol, gaps)


# name -> (queries, keys) visible-key matrix: square and rectangular causal (both orientations; with more keys than queries
# the last keys are seen by no row), unequal unmasked, a sliding window, and block-local
def test_first_step_runs_through_attention_layer_norm_and_an_activation():
    """The (sequence 4) correlation attention hands to the next activation's quadrature rounded to 1 + 1 ulp."""
    graph = Graph()
    vocab, d = graph.dim("vocab"), graph.dim("d_model", width=1)
    heads, head_dim, d_ff = graph.dim("heads", width=1), graph.dim("head_dim"), graph.dim("d_ff", width=1)
    h = graph.stream(graph.linear(graph.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    a = graph.norm(h, "ln_attn", kind="layer")
    q, k, v = (graph.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = graph.contract(q, k, over=head_dim, name="scores", scale=Mono.of(width=-1))
    o = graph.attend(graph.softmax(scores, "probs"), v, "attn")
    h = graph.residual(h, graph.linear(graph.reshape(o, (d,), "merge"), d, "W_o"), "res_attn")
    u = graph.act(graph.linear(graph.norm(h, "ln_mlp", kind="layer"), d_ff, "W_up"), "relu", name="act")
    h = graph.residual(h, graph.linear(u, d, "W_down"), "res_mlp")
    graph.loss(graph.linear(graph.norm(h, "ln_f", kind="layer"), vocab, "unembed"), CROSS_ENTROPY)
    base = {"vocab": 64, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 256}
    derivation = derive_for(graph, ADAM)
    torch.manual_seed(0)
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM), Shape(base, {"width": 1.0, "depth": 1.0}, {"stream": 2}))
    constants = step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)
    assert all(math.isfinite(p.gain) and p.gain > 0 for p in constants.params.values())


def _correlated_rows(a):
    """A non-equicorrelated covariance with strong correlations: (I + a a^T) / 2."""
    return (np.eye(len(a)) + np.outer(a, a)) / 2


ATTENTION_BASE = {"width": 8, "head": 8, "classes": 4}
SKEWED_TARGETS = DataLaw(targets=(0.7, 0.1, 0.1, 0.1))     # a shared loss gradient: the loss kernel is not the identity
# UNVERIFIED: the signal-covariance model's error relative to each measured matrix (`softmax.SCORE_ROWS`). The measured
# deficit grows with T (1800 seeds, findings 2026-10-24). With three jackknife standard errors added (3-9% of the
# within-sequence matrix's norm for W_q and W_k), the effective within budget is 20-35% for them, 13-17% for W_v.
def _with_zero_slot(g, projected, label, suffix):
    """``projected`` with one zero position appended: a slice of its first position, zeroed, concatenated along the
    positions (the frontend's trace of nn.MultiheadAttention's add_zero_attn)."""
    token = g.slice(projected, projected.dims, f"{label}_slot_source{suffix}", position_index=(1, slice(0, 1)))
    return g.concat([projected, g.zero(token, f"{label}_slot{suffix}")], projected.dims, f"{label}_appended{suffix}",
                    along="positions")


def _attention_graph(mask="causal", lookup=False, layers=1, keys=None, window=None, zero_slot=False, key_bias=False,
                     zero_query=False, readout_scale=1.0):
    """Square attention on a dense input (or a lookup of a 4-token vocabulary), ``layers`` attention layers (the last one's
    projections are W_q, W_k, W_v; earlier ones are suffixed with their index and mixed back to the width by W_o).
    ``keys``: the keys and values come from a second dense input ``memory`` of that many positions (one layer);
    ``window``: a sliding window of that many keys, on top of an unmasked softmax;
    ``zero_slot``: one zero key and value position appended to each layer's keys and values, as the frontend traces
    nn.MultiheadAttention(add_zero_attn=True) (a slice of the projection's first position, zeroed, concatenated);
    ``key_bias``: a randomly initialised bias shared across keys. ``zero_query`` starts every query map at zero;
    ``readout_scale`` scales the final logits."""
    g = Graph()
    width, head, classes = g.dim("width"), g.dim("head"), g.dim("classes")
    x = g.linear(g.input("x", g.dim("vocab"), encoding="one_hot"), width, "emb") if lookup else g.input(
        "x", width, encoding="dense")
    memory, count = None, None
    if keys is not None:
        memory, count = g.input("memory", width, encoding="dense"), ("input", "memory", 1)
        g.position_extents[("memory", 1)] = (keys, Mono())
    if zero_slot:
        if window is not None:
            raise ValueError("a zero slot is appended to unwindowed keys only")
        count = ("add", count, 1)           # the keys' count: the sequence length (None) or the memory's, plus the slot
    for layer in range(layers):
        suffix = "" if layer == layers - 1 else str(layer)
        q = g.linear(x, head, "W_q" + suffix, zero_init=zero_query)
        k, v = (g.linear(x if memory is None else memory, head, name + suffix) for name in ("W_k", "W_v"))
        if key_bias:
            k = g.bias(k, "b_k" + suffix, zero_init=False)
        if zero_slot:
            k, v = (_with_zero_slot(g, t, label, suffix) for t, label in ((k, "k"), (v, "v")))
        scores = g.contract(q, k, over=head, name="scores" + suffix, key_count=count)
        if window is not None:
            scores, mask = g.keymask(scores, "window" + suffix, "window", count=window), "none"
        probs = g.softmax(scores, "probs" + suffix, mask=mask, key_count=count)
        x = g.attend(probs, v, "attended" + suffix, key_count=count)
        if layer < layers - 1:
            x = g.linear(x, width, "W_o" + suffix)
    logits = g.linear(x, classes, "W_out")
    if readout_scale != 1.0:
        logits = g.scale(logits, Mono(), "logits", base_factor=readout_scale)
    g.loss(logits, CROSS_ENTROPY)
    return g


# name -> (graph keywords, base sizes, positions)
SIGNAL_CASES = {
    "T4": ({}, ATTENTION_BASE, 4),
    "T8": ({}, ATTENTION_BASE, 8),
    "T16": ({}, ATTENTION_BASE, 16),
    "unmasked": ({"mask": "none"}, ATTENTION_BASE, 4),
    "head32": ({}, {**ATTENTION_BASE, "head": 32}, 4),
    "lookup": ({"lookup": True}, {**ATTENTION_BASE, "vocab": 4}, 4),
    "two_layer": ({"layers": 2}, ATTENTION_BASE, 4),
    "T4_w32": ({}, {**ATTENTION_BASE, "width": 32, "head": 32}, 4),
    "causal_4q_6k": ({"keys": 6}, ATTENTION_BASE, 4),         # torch's top-left tril: the last two keys are never visible
    "causal_6q_4k": ({"keys": 4}, ATTENTION_BASE, 6),
    "cross_4q_6k": ({"mask": "none", "keys": 6}, ATTENTION_BASE, 4),
    "window3_T8": ({"mask": "none", "window": 3}, ATTENTION_BASE, 8),
    "window3_4q_6k": ({"mask": "none", "window": 3, "keys": 6}, ATTENTION_BASE, 4),
    "window3_6q_4k": ({"mask": "none", "window": 3, "keys": 4}, ATTENTION_BASE, 6),
    "zero_slot_T4": ({"mask": "none", "zero_slot": True}, ATTENTION_BASE, 4),
    "zero_slot_cross_4q_6k": ({"mask": "none", "keys": 6, "zero_slot": True}, ATTENTION_BASE, 4),
    "key_bias": ({"mask": "none", "key_bias": True}, ATTENTION_BASE, 4),
}


def _law(uses=8, rows=16, cols=16):
    from tensor_engine.step_constants import GradientLaw, Stat, dense_columns
    x = Stat(1.0)
    return GradientLaw(rows, dense_columns(cols, uses, x), 1.0, Stat(0.1), float(uses), True, x)


def _head(g):
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    return vocab, d, g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)


TWO_HEADS_BASE = {"in": 16, "d": 32, "a": 8, "b": 4}


def two_heads(shared: bool, second=CROSS_ENTROPY):
    """Two loss inputs on a dense input: heads ``a`` (cross-entropy) and ``b`` (``second``) reading one tanh trunk
    (``shared``) or a trunk each (disjoint parameters)."""
    g = Graph()
    i, d, a, b = g.dim("in"), g.dim("d", width=1), g.dim("a"), g.dim("b")
    x = g.input("x", i, encoding="dense")
    trunks = [g.act(g.linear(x, d, f"W_{k}"), "tanh", name=f"h_{k}") for k in (("h",) if shared else ("a", "b"))]
    g.loss(g.linear(trunks[0], a, "head_a"), CROSS_ENTROPY)
    g.loss(g.linear(trunks[-1], b, "head_b"), second)
    return g


LOOKUP_READOUT_BASE = {"vocab": 64, "d": 32}


def lookup_readout():
    """A token lookup, tanh, and a cross-entropy readout over the vocabulary (V = 64 classes)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    g.loss(g.linear(g.act(g.linear(g.input("tokens", vocab), d, "E_a"), "tanh", name="a"), vocab, "head_a"),
           CROSS_ENTROPY)
    return g


def _expand_graph():
    g = Graph()
    vocab, d, n, c = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("c", width=1)
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    g.loss(g.linear(g.expand(g.linear(h, (c,), "W_a"), (n, c), "ex", new=(0,)), vocab, "out"), CROSS_ENTROPY)
    return g


def _contract_head(readout=False):
    """Dense x -> W_a, W_b -> contract over head -> tanh: a pairwise (query, key) loss input; ``readout``: a readout of
    x to ``out`` instead."""
    g = Graph()
    head = g.dim("head", width=1)
    x = g.input("x", g.dim("in"), encoding="dense")
    if readout:
        g.loss(g.linear(x, g.dim("out"), "W_out"), CROSS_ENTROPY)
        return g
    g.loss(g.act(g.contract(g.linear(x, head, "W_a"), g.linear(x, head, "W_b"), over=head, name="s"), "tanh", "t"),
           CROSS_ENTROPY)
    return g
