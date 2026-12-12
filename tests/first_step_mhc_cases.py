"""mHC first-step predictions and float64 execution checks at hashed seeds."""
from tensor_engine.objectives import CROSS_ENTROPY
import math
from unittest import mock

import numpy as np

from tensor_engine import ADAM, MUON, SGD, Graph, derive_for, parameterize
from tensor_engine.model_zoo.models import multi_stream
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of, measure_first_step
from tests.known_misses import listed
from tests.step_constants_cases import hashed_seeds

BASE = {"vocab": 64, "d": 32, "n": 4, "d_ff": 64, "half": 16, "joined": 64}
BATCH, SEQ, SEEDS, SEED_BLOCK = 2, 4, 48, 5
# Model error plus two measured standard errors. SGD's energy gain has twice the sign gain's relative error.
BUDGET = {"adam": 0.15, "sgd": 0.25, "muon": 0.15}
OPTIMIZERS = {"adam": ADAM, "sgd": SGD, "muon": MUON}
ZERO = 1e-9
PREDICTED_ZERO = math.sqrt(64 * np.finfo(float).eps)


def _copies(g, width=1):
    vocab, d, n = g.dim("vocab"), g.dim("d", width=width), g.dim("n")
    x = g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,))
    return vocab, d, n, x


def _heads_from_fixed_kv(heads_grow):
    """Key-value heads (a fixed axis) repeated onto the query heads, an activation, an output map: grouped-query
    attention's value path. Fixed-size key-value heads copied onto growing query heads are per-use factors."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    heads = g.dim("heads", width=1) if heads_grow else g.dim("heads")
    kv, head_dim = g.dim("kv"), g.dim("hd") if heads_grow else g.dim("hd", width=1)
    v = g.expand(g.linear(g.linear(g.input("tokens", vocab), d, "embed"), (kv, head_dim), "W_v"), (heads, head_dim),
                 "v_rep", new=())
    o = g.linear(g.act(v, "tanh", name="a"), d, "W_o")
    g.loss(g.linear(g.norm(o, "lnf", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def _offset_act():
    """A shifted pre-activation: an activation's input with a derived nonzero mean."""
    g = Graph()
    i, h, o = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    z = g.offset(g.linear(g.input("x", i, encoding="dense"), h, "W1"), "sh", value=1.0)
    g.loss(g.linear(g.act(z, "tanh", name="a"), o, "W2"), CROSS_ENTROPY)
    return g



def _summed_sigmoids(shift):
    """Three sigmoid maps of the embedding over the growing features, one shifted by ``shift``, summed in two adds and
    normalised: each summand takes its share of the norm's orthogonality by its cosine with the sum, means included."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    e = g.linear(g.input("tokens", vocab), d, "embed")
    a, first, second = (g.act(g.linear(e, d, f"W_{k}"), "sigmoid", name=f"s_{k}") for k in ("a", "s1", "s2"))
    if shift:
        first = g.offset(first, "shift", value=shift)
    g.loss(g.linear(g.norm(g.add(g.add(a, first, "a1"), second, "a2"), "ln", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def _mixed_biased_written(**sinkhorn):
    """Copied streams mixed by a Sinkhorn (``sinkhorn``: its iters, eps), a bias of nonzero init, a gated write added,
    normalised over the streams and features: the bias over every stream entry keeps the along; each summand takes its
    share of the orthogonality."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    d_ff = g.dim("d_ff", width=1)
    xh = g.norm(x, "xh", gain=False)
    logits = g.bias(g.linear(xh, (n, n), "W_res"), "S_res")
    weights = g.sinkhorn(logits, n, n, "B", **sinkhorn)
    mixed = g.bias(g.mix(weights, x, n, "mixed"), "yb", zero_init=False)
    gate = g.act(g.bias(g.linear(xh, (n,), "W_post"), "S_post"), "sigmoid", name="C")
    read = g.norm(g.mix(g.act(g.linear(xh, (n,), "W_pre"), "sigmoid", name="A"), x, n, "rd"), "l0")
    branch = g.linear(g.act(g.linear(read, d_ff, "W_up"), "relu", name="act"), d, "W_down")
    write = g.mul(g.expand(gate, (n, d), "Cx", new=(1,)), g.expand(branch, (n, d), "bx", new=(0,)), "write")
    g.loss(g.linear(g.norm(g.add(mixed, write, "X1"), "ny", gain=False, over=(n, d)), vocab, "head"), CROSS_ENTROPY)
    return g


def _mixed_copies(sinkhorn=True):
    """Copies mixed by a Sinkhorn (or a sigmoid) of their norm, read out over the streams and features (no normalisation
    of the mix): the logits' cotangent is constant along the sources, which the Sinkhorn annihilates."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    logits = g.bias(g.linear(g.norm(x, "xh", gain=False), (n, n), "W_res"), "S_res")
    mixing = g.sinkhorn(logits, n, n, "B") if sinkhorn else g.act(logits, "sigmoid", name="B")
    g.loss(g.linear(g.mix(mixing, x, n, "mixed"), vocab, "head"), CROSS_ENTROPY)
    return g


def _norm_stack():
    """embed -> norm -> MLP -> norm -> head, no streams: the plain stack whose final norm's gain reads its statistic at
    the mean (`NORM_STATISTIC_AT_MEAN`)."""
    g = Graph()
    vocab, d, f = g.dim("vocab"), g.dim("d", width=1), g.dim("d_ff", width=1)
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln_in")
    h = g.linear(g.act(g.linear(h, f, "W_up"), "gelu", name="up"), d, "W_down")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"), CROSS_ENTROPY)
    return g


def _gated_mix(reshaped=False, normalised=False):
    """Copies mixed by a Sinkhorn of their norm, gated entrywise by copies of a second embedding (``reshaped``: through
    a reshape, which composes no covariance along fixed axes), read out (``normalised``: through a norm over the streams
    and features). The gate is built first, so the mix's backward runs before the gate copies' own."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    tokens = g.input("tokens", vocab)
    gate = g.expand(g.linear(tokens, d, "E_gate"), (n, d), "gate_copies", new=(0,))
    if reshaped:
        gate = g.reshape(gate, (n, d), "gate")
    x = g.expand(g.linear(tokens, d, "embed"), (n, d), "copies", new=(0,))
    logits = g.bias(g.linear(g.norm(x, "xh", gain=False), (n, n), "W_res"), "S_res")
    y = g.mul(g.mix(g.sinkhorn(logits, n, n, "B", eps=0.0), x, n, "mixed"), gate, "gated")
    if normalised:
        y = g.norm(y, "ln", gain=False, over=y.dims)
    g.loss(g.linear(y, vocab, "head"), CROSS_ENTROPY)
    return g


GQA_BASE = {"vocab": 32, "d": 32, "heads": 4, "kv": 2, "hd": 8}
CASES = {
    "multi_stream": (lambda: multi_stream(blocks=2), BASE, {}),
    "hyper_1": (lambda: conformance_graph(streams=1), {**BASE, "n": 1}, {"stream": 2}),
    "gated_mix": (_gated_mix, BASE, {}),
    "gated_mix_reshaped": (lambda: _gated_mix(reshaped=True), BASE, {}),
    "gated_mix_normalised": (lambda: _gated_mix(normalised=True), BASE, {}),
    "mixed_copies": (_mixed_copies, BASE, {}),
    "gqa_fixed": (lambda: _heads_from_fixed_kv(False), GQA_BASE, {}),
    "offset_act": (_offset_act, {"in": 16, "hidden": 32, "out": 8}, {}),
    "mixed_biased_written": (_mixed_biased_written, BASE, {}),
    "summed_sigmoids": (lambda: _summed_sigmoids(0.0), BASE, {}),
    "summed_sigmoids_shifted": (lambda: _summed_sigmoids(-1.0), BASE, {}),
    "norm_stack": (_norm_stack, BASE, {}),
    "norm_stack_vocab4": (_norm_stack, {**BASE, "vocab": 4}, {}),
}


def _case_derivation(case, optimizer):
    build, _, _ = CASES[case]
    graph = build()
    return graph, derive_for(graph, optimizer, init_independent_of=("depth",))


def _model(case, optimizer):
    graph, derivation = _case_derivation(case, optimizer)
    _, base, depth = CASES[case]
    return GraphModel(graph, derivation, parameterize(derivation, optimizer),
                      Shape(base, _ratios_of({"width": 1}), depth))


def _predict(case, name, batch=BATCH, seq=SEQ):
    optimizer = OPTIMIZERS[name]
    return step_constants(_model(case, optimizer), optimizer, batch=batch, seq_len=seq, betas=DEFAULT_BETAS)


def _predict_past_gated(case, name):
    """`_predict` with a gated normalisation statistic read through (not refused): reaches the refusals downstream of
    it, which a plant plants against."""
    norm = type(PRIMITIVES["norm"])
    with mock.patch.object(norm, "_concentrates", lambda *args: None):
        return _predict(case, name)


def _measured(case, name, batch=BATCH, seq=SEQ, seeds=SEEDS):
    optimizer = OPTIMIZERS[name]
    graph, derivation = _case_derivation(case, optimizer)
    _, base, depth = CASES[case]
    runs = [measure_first_step(graph, optimizer, base, {"width": 1}, batch=batch, seq=seq, seed=seed,
                               derivation=derivation, base_depth=depth).gain
            for seed in hashed_seeds(seeds, SEED_BLOCK)]
    return {key: np.array([run[key] for run in runs]) for key in runs[0]}


def _misses(case, name, predicted, params=None, batch=BATCH, seq=SEQ, seeds=SEEDS, *, measured=None):
    """The parameters (of ``params``, default all) whose predicted gain falls outside the budget of the measured one:
    (key, predicted, measured mean, its standard error)."""
    if measured is None:
        measured = _measured(case, name, batch, seq, seeds)
    total = sum(gains.mean() for gains in measured.values())
    misses = []
    for key, gains in measured.items():
        if params is not None and key[0] not in params:
            continue
        mean, se = gains.mean(), gains.std(ddof=1) / np.sqrt(len(gains))
        step = predicted.params.get(key)
        pred = 0.0 if step is None else step.gain
        if pred <= PREDICTED_ZERO * total:
            if abs(mean) > ZERO * total:
                misses.append((key, pred, mean, se))
        elif abs(pred / mean - 1.0) > BUDGET[name] + 2.0 * se / mean:
            misses.append((key, pred, mean, se))
    return misses


LISTED = listed("first-step misses")    # (case, optimizer, batch, seq, seeds, parameter) -> its pinned ratio
PIN = 1e-3      # the pins' recorded precision: the hashed seeds make a measurement move only with the code


def _assert_listed_misses(case, name, predicted, batch=BATCH, seq=SEQ, seeds=SEEDS):
    """Every parameter compared: the parameters missing their budget are exactly the listed ones, both ways, each at
    its pinned predicted / measured ratio."""
    found = _misses(case, name, predicted, None, batch, seq, seeds)
    misses = {key[0]: pred / mean for key, pred, mean, _ in found}
    assert len(misses) == len(found), ("a parameter misses at several layers: pin them apart", found)
    pinned = {key[-1]: ratio for key, ratio in LISTED.items() if key[:-1] == (case, name, batch, seq, seeds)}
    assert misses.keys() <= pinned.keys(), ("unlisted", misses)
    assert pinned.keys() <= misses.keys(), ("closed: remove it from tests/known_misses.py", pinned.keys() - misses)
    moved = {p: misses[p] for p, ratio in pinned.items() if abs(misses[p] - ratio) > PIN}
    assert not moved, ("moved off its pin", moved, pinned)
