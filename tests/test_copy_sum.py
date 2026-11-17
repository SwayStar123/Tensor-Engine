"""The sum over repeated uses (`expand` backward, `claims.BROADCAST_BACKWARD_SUM`): coherent where training has built a part of
the copies' gradients that they share, a CLT sum otherwise (todo P0.7.1).

The reading is derived per expand op from the graph (`provenance.copy_common`: a trainable weight, not upstream of the expand,
on or after a consumer of its copies) and applies at the training gradient scale only; at init copies a random weight
separates have mean-zero gradients, so the sum is CLT whatever is trainable (identical copies, or copies apart by data
alone, are read coherent at init: `provenance.copy_sums`, section 3). Checked against (1) the Tensor Programs limit of the same
graph (`tp.program`, which the engine's reading did not enter) and (2) finite-width execution
(`experiments/copy_gradient.py`: the gradient at the shared value's output along width over independent seed sets
(`tests/slope_null.py`), Adam and SGD).
"""
import gc
from fractions import Fraction

import numpy as np
import pytest
import torch

from experiments.copy_gradient import CASES, mean_fractions
from tensor_engine import ADAM, SGD, Assumptions, derive_for, parameterize, provenance, validate
from tensor_engine.exponents import ONE, mono_max
from tensor_engine.graph import Graph, total_size
from tensor_engine.rules import sum_gains
from tensor_engine.tp.finite import finite_trace
from tensor_engine.tp.program import LimitModel
from tensor_engine.model_zoo import models as M
from tests.cached import copied
from tests.test_conformance import MLP_SIZES
from tests.slope_null import SETS, Mean, log_slope
from tests.tp_checks import converged, limit_vs_finite, series_at, visible_rms


def test_copy_common_is_derived_from_which_weights_train():
    assert provenance.copy_common(M.copy_sum()) == ["v_rep"]
    assert provenance.copy_common(M.copy_sum(trainable=False)) == []
    assert provenance.copy_common(M.deep_transformer(kv_groups=True)) == ["k_rep", "v_rep"]       # grouped-query attention
    assert provenance.copy_common(M.deep_transformer()) == []                                       # no expand at all


def _grads(trainable: bool, optimizer, **assumptions):
    """The shared value's gradient at the training scale and at init (where every sum is CLT)."""
    return tuple(derive_for(M.copy_sum(trainable), optimizer, Assumptions(gradient_scale=scale, **assumptions))
                 .params["V"].grad for scale in ("training", "init"))


# a coherent sum over the copies against a CLT one, read from the engine's sum rule (`rules.sum_gains`)
COPIES = M.copy_sum().dims["heads"].size
COHERENT_GAIN = mono_max(sum_gains(COPIES, "aligned")) - mono_max(sum_gains(COPIES, "independent"))


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
def test_the_coherent_sum_enters_the_gradient_exponent_only_where_it_is_derived(optimizer):
    """The copies' sum is coherent (r^1/2 above the CLT one at init) only where it is derived (trainable consumers) or
    given; the frozen graph's gradient stays at its CLT init scale (whose exponent its derived inits set: W_out's
    reads the copies' change with the CLT gain, `provenance.built_parts`)."""
    trainable, frozen = derive_for(M.copy_sum(), optimizer), derive_for(M.copy_sum(trainable=False), optimizer)
    assert trainable.assumptions.copy_common == ("v_rep",) and frozen.assumptions.copy_common == ()
    (trained, at_init), (held, held_init) = _grads(True, optimizer), _grads(False, optimizer)
    assert trained == at_init + COHERENT_GAIN and held == held_init
    given, given_init = _grads(False, optimizer, copy_common=("v_rep",))      # a given assumption is not re-derived
    assert given == given_init + COHERENT_GAIN


# ----- (1) the Tensor Programs limit ---------------------------------------------------------------------------------

BASE = {"in": 8, "slot": 4, "heads": 2, "hidden": 16, "out": 8}


def _limit(trainable, optimizer, lr, virtual):
    tokens, targets = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    cmp = limit_vs_finite(M.copy_sum(trainable), optimizer, BASE, tokens, targets, 2, ratios=(16, 64), virtual=virtual,
                          limit_seeds=2, finite_seeds=4, gradients=True, lr=lr)
    return cmp.rows[(1, ("grad V", 0))]


@copied
def _series(trainable, optimizer, lr, virtual, seed=0, grow_slot=False):
    """The limit's step-1 gradient of the shared value V (its series in r) and the run's null tests."""
    graph = M.copy_sum(trainable, grow_slot)
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    tokens, targets = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    trace = LimitModel(graph, d, parameterize(d, optimizer), optimizer, BASE, base_lr=lr, virtual=virtual, seed=seed,
                       base_eps=None).train(tokens, targets, 2)
    result = trace.grads[1][("V", 0)], trace.resolution
    del graph, d, trace
    gc.collect()                                  # the run's graphs are cyclic: ~1.1 GB per series otherwise
    return result


def _rms(series, e):
    return float(series.terms[Fraction(e)].coef.pow(2).mean().sqrt()) if Fraction(e) in series.terms else 0.0


@pytest.mark.slow
@pytest.mark.parametrize("optimizer, lr, virtual", [(SGD, 0.5, 128), (ADAM, 0.02, 512)], ids=["sgd", "adam"])
def test_the_tp_limit_has_a_common_part_at_step_one_iff_the_consumers_train(optimizer, lr, virtual):
    """After one step the shared value's gradient has a part r^1/2 above its CLT init order (a law of large numbers
    over the copies) when the consumers train (the trained weights build a part the copies share), and none when they
    are frozen; besides it, in both, the CLT sum of the copies' independent Gaussian parts (Z-hat of W_c, a fresh
    Gaussian per copy, at the init order). So the trained case's RMS is its coherent order plus a correction r^-1/2
    below it (not flat to 1% between ratios 16 and 64), the frozen one exactly its CLT order. The orders are the
    engine's (`_grads`)."""
    trained, tests = _series(True, optimizer, lr, virtual)
    frozen, _ = _series(False, optimizer, lr, virtual)
    (coherent, clt), (_, frozen_clt) = ((g.get("width") for g in _grads(t, optimizer)) for t in (True, False))
    assert trained.lead == coherent == clt + Fraction(1, 2) and _rms(trained, coherent) > 0.01
    assert frozen.lead == frozen_clt and _rms(frozen, frozen_clt + Fraction(1, 2)) == 0.0
    # the copies' common part is a sum of identical terms and their Gaussian parts an exact CLT sum (`GaussianMatrix.parts`):
    # no entry is left to the null test's resolution
    assert tests.unresolved == 0
    trainable, frozen = _limit(True, optimizer, lr, virtual), _limit(False, optimizer, lr, virtual)
    assert trainable["fin"][64] == pytest.approx(4.0 ** float(coherent) * trainable["fin"][16], rel=0.2)
    assert trainable["fin"][64] == pytest.approx(trainable["lim"][64], rel=0.3)
    assert frozen["lim"][64] == pytest.approx(4.0 ** float(frozen_clt) * frozen["lim"][16], rel=0.01)   # exactly CLT
    assert frozen["fin"][64] == pytest.approx(frozen["lim"][64], rel=0.3)


@pytest.mark.slow
@pytest.mark.parametrize("optimizer, lr", [(SGD, 0.5), (ADAM, 0.02)], ids=["sgd", "adam"])
@pytest.mark.parametrize("grow_slot, virtuals, bound", [(False, (128, 1024), 1.5), (True, (16, 64), 1.25)],
                         ids=["fixed_slot", "growing_slot"])
def test_a_weight_is_a_parity_source_only_of_sums_along_its_own_dims(optimizer, lr, grow_slot, virtuals, bound):
    """V is one draw shared by every copy of the shared value (`expand` copies it along heads, which V's entries do not
    vary along): a part of the copies' gradients odd under flipping V has a nonzero mean over the copies for the V drawn, so
    their sum is a law of large numbers, not a CLT sum (`tape.Layout.along`). Read as CLT, its particle sum scaled by
    sqrt(base / particles) grew like sqrt(particles): the step-1 CLT coefficient was 0.27, 0.36, 0.48 at 128, 512, 2048
    particles per base unit with V of fixed size (in x slot), 0.10, 0.20, 0.37 at 16, 64, 256 with a growing slot (SGD;
    W_c's init then one r^1/2 too small; now 0.088, 0.090, 0.086). Now it does not depend on the particle count beyond
    Monte Carlo error: with a fixed slot the RMS of 16 sampled Gaussian entries (relative spread 1 / sqrt(32) = 0.18
    per seed, 0.10 for the mean of three, 0.14 for a ratio of two such means) within 1.5x where the artifact was 2.8x
    (sqrt(8)); with a growing slot 512 or more entries (spread under 0.04 for the ratio) within 1.25x where it was 2x.
    The law-of-large-numbers coefficient with a fixed slot within 10%."""
    def mean(virtual, e):
        return sum(_rms(_series(True, optimizer, lr, virtual, seed, grow_slot)[0], e) for seed in range(3)) / 3
    coarse, fine = virtuals
    clt = _series(True, optimizer, lr, coarse, 0, grow_slot)[0].lead - Fraction(1, 2)
    assert 1 / bound < mean(fine, clt) / mean(coarse, clt) < bound
    if not grow_slot:
        assert mean(fine, 0) == pytest.approx(mean(coarse, 0), rel=0.1)


@pytest.mark.slow
def test_growing_slot_step_one_relu_mask_is_pre_asymptotic():
    """With a growing slot z = W_c v_rep is r^-1/2 at init (coefficient ~0.96) and its step-1 change r^0 (~0.14), so the
    limit's relu mask is that of the change alone; the init part still dominates until r ~ 50 and relu has no Taylor
    correction to carry it. The limit's step-1 gradient at W_c's output matches the finite network's gradient taken
    with the change's mask (1{z1 - z0 > 0} dL/dz) within 10% at r = 16 and 64; the finite gradient itself (mask
    1{z1 > 0}) is 0.75-0.85 of it there (W_c^T of it, the shared value's gradient, follows): a known pre-asymptotic
    gap, not a rule."""
    graph = M.copy_sum(True, True)
    d = derive_for(graph, SGD, init_independent_of=("depth",))
    rules = parameterize(d, SGD)
    tokens, targets = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    traces = [LimitModel(graph, d, rules, SGD, BASE, base_lr=0.5, virtual=16, seed=s, base_eps=None)
              .train(tokens, targets, 2) for s in range(2)]
    for r in (16, 64):
        assert not any(converged(t.values[1][("W_c", 0)], r) for t in traces)
        limit = np.sqrt(np.mean([visible_rms(series_at(t.grads[1][("W_c", 0)], r))[0] ** 2 for t in traces]))
        masked, actual = [], []
        for s in range(4):
            f = finite_trace(graph, d, rules, SGD, BASE, {"width": float(r)}, tokens, targets, 2, base_lr=0.5, seed=s,
                             base_eps=None)
            change = f["values"][1][("W_c", 0)] - f["values"][0][("W_c", 0)]
            masked.append(((change > 0) * f["grads"][1][("z", 0)]).double().pow(2).mean().item())
            actual.append(f["grads"][1][("W_c", 0)].double().pow(2).mean().item())
        assert np.sqrt(np.mean(masked)) / limit == pytest.approx(1, abs=0.1)
        assert 0.75 < np.sqrt(np.mean(actual)) / limit < 0.85


# ----- (2) finite width ---------------------------------------------------------------------------------------------

def _exponents(case, optimizer, steps):
    """The width exponents (of the shared value's gradient, of the copies' mean fraction) the engine derives after
    ``steps`` steps, and the competing reading's: the sum over the copies read the other way (CLT or coherent)."""
    build, _, _, _, copy, shared = CASES[case]
    graph = build()
    copies = total_size(graph.tensors[copy].dims) - total_size(graph.tensors[shared].dims)

    def of(assumptions):
        d = derive_for(graph, optimizer, assumptions)
        return tuple(float(m.get("width")) for m in (d.grad[shared], d.grad[shared] - d.grad[copy] - copies))
    expected = of(Assumptions(gradient_scale="init" if steps == 0 else "training"))
    (competing,) = {of(Assumptions(copy_common=common)) for common in ((), (copy,))} - {expected}
    return expected, competing


# base lrs (O(1) constants): SGD's 0.8 is 0.1 on the 8-position summed loss, as the mean loss's step
@pytest.mark.slow
@pytest.mark.parametrize("optimizer, lr", [(ADAM, 0.1), (SGD, 0.8)], ids=["adam", "sgd"])
@pytest.mark.parametrize("case, steps", [("copy_sum", 0), ("copy_sum_frozen", 0), ("copy_sum", 2),
                                         ("copy_sum_frozen", 2)])
def test_measured_gradient_is_clt_at_init_and_coherent_after_training_iff_the_consumers_train(optimizer, lr, case,
                                                                                               steps):
    """The shared value's gradient (RMS at its output) and the copies' mean fraction along r = heads, one seed per seed
    set: CLT at init for both graphs; after two steps coherent when the consumers train, still CLT when they are
    frozen (the engine's exponents), each told apart from the other reading."""
    ratios = (1, 2, 4, 8, 16, 32)
    runs = [mean_fractions(case, optimizer, steps, lr, 32, ratios, (k,)) for k in range(SETS)]
    measured = [Mean.of([log_slope(ratios, run[i]) for run in runs]) for i in range(2)]
    expected, competing = _exponents(case, optimizer, steps)
    for mean, e, c in zip(measured, expected, competing):
        assert mean.conforms(e), (case, steps, mean, e)
        assert mean.rejects(c, at=e), (case, steps, mean, c)


# ----- (3) at init: identical copies, copies read apart by data alone, copies a random weight separates --------------

def _copy_graph(site: str, read: str) -> Graph:
    """A sum over copies along a growing d: an expand of W1's output into d copies (``site`` "expand") or a bias
    broadcast over d (``site`` "bias"), whose copies are averaged over d (``read`` "mean"), passed through a gelu and
    averaged ("gelu": apart by the bias's data input), contracted with a per-copy weight W2 ("weight"), shifted by a
    random per-copy bias and averaged ("random_bias"), gated by a map of a per-copy weight Wp of a token and averaged
    ("gate_sigmoid": even in Wp; "gate_tanh": odd; "gate_tanh_relu": odd, then a relu), or by its square times its
    mean over d ("shared_odd") or a random map of it ("shared_odd_matrix") broadcast back: odd in Wp only through a
    factor every copy shares."""
    g = Graph()
    d, f, one, k = g.dim("d", width=1), g.dim("f", width=1), g.dim("one", base_size=1), g.dim("classes", base_size=8)
    if site == "expand":
        h = g.linear(g.input("x", (g.dim("vocab", base_size=16),), "one_hot"), (f,), "W1")
        copies = g.expand(h, (d, f), "copies", new=(0,))
    else:
        copies = g.bias(g.input("x", (d, f), "dense"), "b", dims=(f,))
    copies.layout = ("batch", ONE, d, f)
    if read == "weight":
        out = g.linear(copies, (g.dim("o", width=1),), "W2", over=(d, f))
    elif read.startswith("gate"):
        fn, *after = read.removeprefix("gate_").split("_")
        gated = g.mul(copies, _gate(g, (d, f), fn), "gated")
        out = g.feature_reduce(g.act(gated, *after, "after") if after else gated, d, (one, f), "mean", "mean", (2,),
                               True)
    elif read.startswith("shared_odd"):
        gate = g.linear(g.input("tok", (g.dim("tokens", base_size=16),), "one_hot"), (d, f), "Wp")
        gate.layout = ("batch", ONE, d, f)
        shared = (g.linear(gate, (f,), "Wm", over=(d, f)) if read.endswith("matrix")
                  else g.feature_reduce(gate, d, (f,), "S", "mean", (2,), False))
        mean = g.expand(shared, (d, f), "Sb", new=(0,))
        gated = g.mul(g.mul(copies, g.mul(gate, gate, "sq"), "m1"), mean, "m2")
        out = g.feature_reduce(gated, d, (one, f), "mean", "mean", (2,), True)
    elif read == "random_bias":
        out = g.feature_reduce(g.bias(copies, "bp", dims=(d, f), zero_init=False), d, (one, f), "mean", "mean", (2,),
                               True)
    else:
        out = g.feature_reduce(g.act(copies, "gelu", "act") if read == "gelu" else copies, d, (one, f), "mean", "mean",
                               (2,), True)
    g.loss(g.linear(out, (k,), "W_out"))
    return g


def _gate(g: Graph, dims, fn: str):
    """``fn`` of a per-copy random weight Wp of a one-hot token, laid out over ``dims``."""
    return g.act(g.linear(g.input("tok", (g.dim("tokens", base_size=16),), "one_hot"), dims, "Wp"), fn, "gate")


COPY_SITES = {"expand": ("W1", "copies"), "bias": ("b", "b")}       # the parameter reading the sum, the sum's site
COPY_BASE = {"d": 8, "f": 8, "o": 8, "one": 1, "classes": 8, "vocab": 16, "tokens": 16}
COPY_SEEDS = validate.powered_seeds(46)        # 46 needed (the weight-read bias's gradient), rounded up


@pytest.mark.parametrize("site, read, reading", [("expand", "mean", "identical"), ("bias", "mean", "identical"),
                                                 ("bias", "gelu", "bound"), ("expand", "weight", "mean-zero"),
                                                 ("bias", "weight", "mean-zero"), ("expand", "gate_sigmoid", "bound"),
                                                 ("bias", "gate_sigmoid", "bound"),
                                                 ("expand", "gate_tanh", "mean-zero"),
                                                 ("bias", "gate_tanh", "mean-zero"),
                                                 ("expand", "gate_tanh_relu", "bound"),
                                                 ("expand", "random_bias", "bound"),
                                                 ("expand", "shared_odd", "bound"),
                                                 ("expand", "shared_odd_matrix", "bound")])
def test_a_sum_over_copies_is_read_at_init_as_its_copies_differ(site, read, reading):
    """Copies nothing separates (a mean over them) have identical gradients: their sum is coherent at init, not a CLT
    sum; copies apart by data alone (a gelu of the bias's input) have no derived zero mean: read coherent, an upper
    bound, stated; a per-copy random weight leaves the copies' gradients mean zero where each copy's summed term is odd
    in its own draw: the CLT reading. A relu after the odd gate, a random bias (added, not multiplied), or an odd
    factor every copy shares leaves a common part: a bound. The engine's init-scale gradient of the parameter reading
    the sum against its execution at init."""
    param, name = COPY_SITES[site]
    graph = _copy_graph(site, read)
    (c,) = (c for c in provenance.copy_sums(graph) if c.site == name)
    assert {"identical": c.identical, "bound": c.bound is not None,
            "mean-zero": not c.identical and c.bound is None}[reading]
    checks = validate.conformance(graph, ADAM, "width", ratios=(1, 2, 4, 8), base=COPY_BASE, gradient_scale="init",
                                  batch=2, seq=8, seeds=COPY_SEEDS)
    read_sum = [c for c in checks if c.name == param and c.quantity in ("grad", "param")]
    assert read_sum and validate.off(read_sum, MLP_SIZES) == []


@pytest.mark.parametrize("fn, after, reading", [("sigmoid", None, "bound"), ("gelu", None, "bound"),
                                                ("tanh", None, "mean-zero"), ("tanh", "relu", "bound")])
def test_a_weight_separates_a_linears_prefix_terms_to_mean_zero_only_through_an_odd_map(fn, after, reading):
    """A linear W over f applied to each of d copies of x, gated by ``fn`` of a per-copy weight Wp: W's gradient sums
    its d terms (the prefix copy sum). A map odd in Wp (tanh) leaves them mean zero (CLT); an even one (sigmoid, gelu),
    or a relu ``after`` W, keeps a common part, read coherent as a bound. The engine's init-scale gradient of W against
    execution."""
    g = Graph()
    d, f, one, k = g.dim("d", width=1), g.dim("f", width=1), g.dim("one", base_size=1), g.dim("classes", base_size=8)
    o = g.dim("o", width=1)
    copies = g.expand(g.input("x", (f,), "dense"), (d, f), "copies", new=(0,))
    y = g.linear(g.mul(copies, _gate(g, (d, f), fn), "gated"), (o,), "W", over=(f,))
    y.layout = ("batch", ONE, d, o)
    if after:
        y = g.act(y, after, "after")
        y.layout = ("batch", ONE, d, o)
    g.loss(g.linear(g.feature_reduce(y, d, (one, o), "mean", "mean", (2,), True), (k,), "W_out"))
    (c,) = (c for c in provenance.copy_sums(g) if c.site == "W")
    assert (c.bound is not None) == (reading == "bound") and not c.identical
    checks = validate.conformance(g, ADAM, "width", ratios=(1, 2, 4, 8), base=COPY_BASE, gradient_scale="init",
                                  batch=2, seq=8, seeds=COPY_SEEDS)
    read_sum = [c for c in checks if c.name == "W" and c.quantity == "param"]
    assert read_sum and validate.off(read_sum, MLP_SIZES) == []


def test_a_pretrained_weight_does_not_separate_copies_to_mean_zero():
    """A pretrained per-copy weight is a fixed matrix, its sign flip no symmetry of its law: the copies it reads apart
    are not read mean zero (structure only: execution redraws the weight)."""
    readings = []
    for pretrained in (False, True):
        g = _copy_graph("expand", "weight")
        if pretrained:
            g.freeze("W2", pretrained=True)
        (c,) = provenance.copy_sums(g)
        readings.append("bound" if c.bound else "mean-zero")
    assert readings == ["mean-zero", "bound"]


def test_a_shared_factor_is_no_copys_own_draw_in_its_own_copy_sum():
    """The broadcast Sb of a random map Wm of the per-copy gate (`_copy_graph` "shared_odd_matrix") is a copy sum of
    its own: each copy's term reads Wp through Sb itself, shared by every copy, and through the even gate^2, so it is
    not mean zero (a bound). The engine's init-scale gradient of Wm, which reads that sum, against execution."""
    graph = _copy_graph("expand", "shared_odd_matrix")
    (c,) = (c for c in provenance.copy_sums(graph) if c.site == "Sb")
    assert c.bound is not None
    checks = validate.conformance(graph, ADAM, "width", ratios=(1, 2, 4, 8), base=COPY_BASE, gradient_scale="init",
                                  batch=2, seq=8, seeds=COPY_SEEDS)
    read_sum = [c for c in checks if c.name == "Wm" and c.quantity in ("grad", "param")]
    assert read_sum and validate.off(read_sum, MLP_SIZES) == []
