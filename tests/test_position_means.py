"""A mean shared across positions, read by every reduction over a growing count (`provenance.position_mean`): zero
where a flip of sign-symmetric data read position-wise makes the entries odd (CLT), shared where every input read is
such data (coherent), undecided otherwise (read coherent, the stable side). Each check is the executed slope along
the count against the derivation's; negative controls show it can fire."""
from collections import defaultdict

import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize, provenance
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import engine_slope, fired, off

from .slope_checks import slope_check

SIZES, SEEDS, RATIOS, FEATURES, VOCAB = 0.1, 8, (1, 4, 16), 8, 8


def _map(g, x, fn):
    """``fn`` of input ``x``: an activation, "square" (x * x), "W_<act>": of a random linear map, "B_<act>" / "Z_<act>":
    of x plus a random / zero-init bias, or "A_<act>": an attention average over the positions of it (its own query
    and key inputs)."""
    if fn.startswith("W_"):
        return _map(g, g.linear(x, x.dims, f"W{x.name}"), fn[2:])
    if fn[:2] in ("B_", "Z_"):
        return _map(g, g.bias(x, f"b{x.name}", zero_init=fn[0] == "Z"), fn[2:])
    if fn.startswith("A_"):
        q, k = (g.input(f"{name}_{x.name}", x.dims, encoding="dense") for name in ("q", "k"))
        scores = g.contract(q, k, over=x.dims, name=f"s_{x.name}")
        return g.attend(g.softmax(scores, f"p_{x.name}", mask="none"), _map(g, x, fn[2:]), f"mixed({x.name})")
    return g.mul(x, x, f"{x.name}2") if fn == "square" else g.act(x, fn, f"{fn}({x.name})")


def _graph(kind: str, fn: str, encoding: str, origin: str):
    """The mean over positions (``kind``: position_reduce, attend, pool, delta_rule) of values ``fn`` of an input x;
    "odd_product" values are tanh(x) * tanh(y) of two inputs."""
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    f = g.dim("feats")
    vocab = {"one_hot": g.dim("vocab"), "position_index": g.dim("ctx", seq=1)}.get(encoding, f)
    x = g.input("x", vocab, encoding=encoding, origin=origin)
    if fn in ("odd_product", "odd_times_mixed"):
        y = _map(g, g.input("y", f, encoding="dense"), "tanh" if fn == "odd_product" else "A_tanh")
        v = g.mul(_map(g, x, "tanh"), y, "v")
    else:
        v = _map(g, x, fn)
    if kind == "position_reduce":
        out = g.position_reduce(v, "out", keepdim=True)
    elif kind == "attend":
        q, k = (g.input(name, f, encoding="dense") for name in ("q", "k"))
        out = g.attend(g.softmax(g.contract(q, k, over=f, name="s"), "p", mask="none"), v, "out")
    elif kind == "pool":
        out = g.pool(v, g.input("q", f, encoding="dense"), g.dim("block", compression=1), "out", bias=False)
    else:   # an unnormalised linear-attention read, its query scaled by 1 / T: the memory's mean
        k = _map(g, g.input("k", f, encoding="dense"), fn)
        out = g.delta_rule(g.scale(g.input("q", f, encoding="dense"), Mono.of(seq=-1), "q / T"), k, v, None, None,
                           "out", erase=False)
    g.loss(out, CROSS_ENTROPY)
    return g, "compression" if kind == "pool" else "seq"


def _check(kind: str, fn: str, encoding: str = "dense", origin: str = "data", query: float = 0.3):
    """The executed slope of rms(out) along the count (64..1024 positions; pool: blocks of 16..256) against the
    derivation's. Dense inputs are standard Gaussian; attention's and pool's logits are scaled by ``query``, so the
    weights stay spread (SPREAD_ATTENTION) over this range."""
    g, axis = _graph(kind, fn, encoding, origin)
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    rms = []
    for r in RATIOS:
        torch.manual_seed(0)        # one parameter draw at every size: a shared draw's mean is the same count's
        model = GraphModel(g, d, rules, Shape({"feats": FEATURES, "vocab": VOCAB, "ctx": 64, "block": 16}, {axis: r},
                                              {})).double()
        positions = 64 * r
        row = []
        for seed in range(SEEDS):
            gen = torch.Generator().manual_seed(seed)
            inputs = {t.name: torch.randn(4, positions, FEATURES, generator=gen, dtype=torch.float64)
                      * (query if t.name.startswith("q") and (t.name, kind) != ("q", "delta_rule") else 1.0)
                      for t in g.tensors.values() if t.producer is None and t.encoding == "dense"}
            tokens = torch.randint(VOCAB, (4, positions), generator=gen)
            with torch.no_grad():
                row.append(float(model(tokens, inputs=inputs)[0][0].pow(2).mean().sqrt()))
        rms.append(row)
    # one output tensor, no copies pooled: the paired reading
    return slope_check("forward", f"{kind} of {fn}", engine_slope(d.forward["out"], axis, RATIOS), RATIOS, rms,
                       varying=False)


KINDS = ["position_reduce", "attend", "pool", "delta_rule"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("fn", ["relu", "square", "tanh"])
def test_a_mean_over_positions_of_a_map_of_sign_symmetric_data_is_its_execution(kind, fn):
    """relu(x) and x * x share a nonzero mean every position reads (Theta(1)); tanh(x) is odd (count^-1/2)."""
    check = _check(kind, fn)
    assert check.engine == pytest.approx(-0.5 if fn == "tanh" else 0.0, abs=1e-9)
    assert off([check], SIZES) == []


@pytest.mark.parametrize("kind", ["attend", "pool", "delta_rule"])
@pytest.mark.parametrize("fn", ["B_tanh", "Z_tanh"])
def test_a_mean_over_positions_through_a_random_bias_keeps_its_shared_shift(kind, fn):
    """A random bias is one draw every position shares: tanh(x + b) keeps that draw's nonzero mean (Theta(1)); a
    zero-init bias leaves tanh(x) odd in the data (count^-1/2)."""
    check = _check(kind, fn)
    assert check.engine == pytest.approx(-0.5 if fn == "Z_tanh" else 0.0, abs=1e-9)
    assert off([check], SIZES) == []


@pytest.mark.parametrize("kind", ["attend", "pool", "delta_rule"])
@pytest.mark.parametrize("fn", ["W_relu", "W_tanh"])
def test_a_mean_over_positions_through_a_random_map_reads_the_data_parity(kind, fn):
    """A weight is one draw every position shares: relu(W x) keeps that draw's nonzero mean (Theta(1)), tanh(W x) is odd
    in the data (count^-1/2). The delta rule's keys map another input (relu(W_k y))."""
    check = _check(kind, fn)
    assert check.engine == pytest.approx(-0.5 if fn == "W_tanh" else 0.0, abs=1e-9)
    assert off([check], SIZES) == []


@pytest.mark.parametrize("kind, fn, engine", [("attend", "A_tanh", -0.5), ("delta_rule", "A_tanh", -1.0),
                                              ("attend", "odd_times_mixed", -1.0)])
def test_a_mean_over_positions_already_mixed_keeps_their_common_part(kind, fn, engine):
    """tanh(x) averaged over the positions (o_t ~ T^-1/2, every o_t sharing that average) is no longer orthogonal across
    positions: attending to it keeps its scale (T^-1/2); a delta rule whose keys and values are both such averages
    keeps the product of their common parts (T^-1, not the CLT T^-3/2). A position-wise odd factor (tanh(x) times
    the attended tanh(y)) keeps the product's positions orthogonal: attending to it is CLT (T^-1)."""
    check = _check(kind, fn)
    assert check.engine == pytest.approx(engine, abs=1e-9)
    assert off([check], SIZES) == []


def test_the_mixed_check_fires_where_positions_are_read_position_wise(monkeypatch):
    """Negative control: reading the attended tanh's positions as unmixed reads its average CLT (T^-1)."""
    monkeypatch.setattr(provenance, "_position_mixed", lambda graph, streams: defaultdict(frozenset))
    check = _check("attend", "A_tanh")
    assert check.engine == pytest.approx(-1.0, abs=1e-9)
    assert fired([check], SIZES)


@pytest.mark.parametrize("fn", ["abs", "gelu", "odd_product"])
def test_a_position_mean_reads_the_data_parity_of_its_entries(fn):
    """|x| and gelu(x) are not odd (Theta(1)); tanh(x) tanh(y) of two inputs is odd under either flip (T^-1/2)."""
    check = _check("position_reduce", fn)
    assert check.engine == pytest.approx(-0.5 if fn == "odd_product" else 0.0, abs=1e-9)
    assert off([check], SIZES) == []


@pytest.mark.parametrize("kind", [kind for kind in KINDS if kind != "pool"])     # a pool's logits share its values' dims
def test_a_position_mean_of_ids_is_read_coherent(kind):
    """One-hot ids are no sign-symmetric law: undecided, read coherent by every reduction over positions (an average
    read CLT there misses the repeated ids); their mean is the ids' law (Theta(1))."""
    check = _check(kind, "relu", encoding="one_hot")
    assert check.engine == 0
    assert off([check], SIZES) == []


@pytest.mark.parametrize("encoding, origin", [("position_index", "data"), ("dense", "fixed_map")])
def test_an_undecided_position_mean_is_read_coherent_where_execution_averages_down(encoding, origin):
    """Position indices (one-hot, a different one per position) and a fixed map have no declared sign symmetry, so
    tanh of them is undecided and read coherent (0): an over-statement execution refutes (T^-1/2), the stable side."""
    check = _check("position_reduce", "tanh", encoding=encoding, origin=origin)
    assert check.engine == 0
    assert fired([check], SIZES)


@pytest.mark.parametrize("kind, fn", [(kind, "relu") for kind in KINDS]
                         + [(kind, "W_relu") for kind in KINDS if kind != "position_reduce"])
def test_the_check_fires_without_the_derived_shared_mean(kind, fn, monkeypatch):
    """Negative control: relu's mean read ZERO gives count^-1/2, which execution refutes."""
    monkeypatch.setattr(provenance, "position_mean", lambda ts, out: (provenance.ZERO, [], ()))
    check = _check(kind, fn)
    assert check.engine == pytest.approx(-0.5, abs=1e-9)
    assert fired([check], SIZES)


def test_large_scores_leave_an_odd_attention_read_pre_asymptotic():
    """At unscaled scores (sd ~ sqrt(8)) the softmax concentrates on few keys over 64..1024 positions, so tanh's
    attention read falls slower than the T^-1/2 it tends to (SPREAD_ATTENTION's regime), which the spread scores of
    `test_a_mean_over_positions_of_a_map_of_sign_symmetric_data_is_its_execution` attain."""
    concentrated = _check("attend", "tanh", query=1.0)
    assert concentrated.engine == pytest.approx(-0.5, abs=1e-9)
    assert fired([concentrated], SIZES)


def _stream(write: str):
    """A residual block on a stream of dense data: h = tanh(s), red = its mean over positions; the block writes back
    a position mix (attend(h) + red) or h itself (red read by a loss of its own)."""
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    f = g.dim("feats")
    s = g.stream(g.input("x", f, encoding="dense"), "stream", depth=Mono.of(depth=1))
    h = g.act(s, "tanh", "h")
    red = g.position_reduce(h, "red", keepdim=True)
    if write == "mix":
        q, k = (g.input(name, f, encoding="dense") for name in ("q", "k"))
        branch = g.add(g.attend(g.softmax(g.contract(q, k, over=f, name="s"), "p", mask="none"), h, "a"), red, "br")
    else:
        branch = h
        g.loss(red)
    g.loss(g.residual(s, branch, "res"))
    return g


@pytest.mark.parametrize("write, coherent", [("mix", True), ("position-wise", False)])
def test_a_stream_carries_its_layers_position_mix(write, coherent):
    """A layer's write reaches every layer's input: where the block mixes positions, tanh(s) at its start reads them
    mixed, so its mean over positions is SHARED (coherent); a position-wise stream keeps it ZERO."""
    (record,) = [c for c in provenance.init_coherence(_stream(write)) if c.op == "red"]
    assert record.coherent == (record.over if coherent else ())


def test_a_sum_with_a_mix_of_its_own_data_is_not_read_zero():
    """x + attend(x): odd in x, but its positions share attend(x)'s average, so an attention over them is read
    coherent (SHARED), not ZERO."""
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    f = g.dim("feats")
    x, q, k, q2, k2 = (g.input(name, f, encoding="dense") for name in ("x", "q", "k", "q2", "k2"))
    mixed = g.add(x, g.attend(g.softmax(g.contract(q, k, over=f, name="s"), "p", mask="none"), x, "a"), "y")
    g.loss(g.attend(g.softmax(g.contract(q2, k2, over=f, name="s2"), "p2", mask="none"), mixed, "out"))
    assert provenance.position_mean((mixed,), provenance.init_provenance(g))[0] == provenance.SHARED
    assert "out" in provenance.coherent_averages(g)


def test_a_feature_dim_cannot_take_a_count_name():
    """Count dims (`Primitive.count_dims`) are named from `graph.COUNT`, so no feature dim can collide with one."""
    from tensor_engine.graph import AVERAGED
    with pytest.raises(ValueError, match="counts'"):
        Graph().dim(AVERAGED)
