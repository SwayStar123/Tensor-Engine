"""GraphModel's execution of a graph (the primitives' execution halves, `roles`): structure read from the graph,
not from names or fixed axes."""
import math
from dataclasses import replace
from fractions import Fraction

import pytest
import torch
from scipy import stats

from tensor_engine.errors import (DerivationError, UnprovedJoinExtents, UnprovedJoinRoles, UnsupportedMeasurementError,
                                  UnsupportedSelector)
from tensor_engine.objectives import CROSS_ENTROPY, Objective
from tensor_engine import Graph, Mono, derive_for, onset, parameterize, roles
from tensor_engine.primitives import of
from tensor_engine.primitives.base import key_axis
from tensor_engine.calculus import ADAM, SGD
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import ERROR_RATE
from tests import bands
from tests.test_lookup_growth import sum_change_readings


def _stack(depth: Mono) -> Graph:
    """Embedding, one stream of pre-norm MLP blocks with ``depth``, head."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "s", depth=depth)
    u = g.act(g.linear(g.norm(h, "ln"), d, "W_up"), "relu", name="act")
    h = g.residual(h, g.linear(u, d, "W_down"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"))
    return g


# A comparison must resolve this relative error between readings (a stated resolution, not derived): a sampling band
# wider than it refuses the comparison, as too few runs to tell the readings apart.
RESOLUTION = 0.05


def _rms_band(ms: list[float], comparisons: int = 1) -> tuple[float, float]:
    """The RMS over runs' mean squares ``ms`` and its sampling band, relative (delta method: the two-sided Student-t
    quantile at `validate.ERROR_RATE` split over the test's ``comparisons``, times sd(ms) / (2 mean(ms) sqrt(runs))),
    which must resolve RESOLUTION."""
    values = torch.tensor(ms, dtype=torch.float64)
    k = stats.t.ppf(1 - ERROR_RATE / (2 * comparisons), len(values) - 1)
    band = k * (values.std() / (2 * values.mean() * len(values) ** 0.5)).item()
    assert band < RESOLUTION, (band, ms)
    return values.mean().sqrt().item(), band


def _assert_rms_within_sampling(ms: list[float], predicted: float, allowance: float = 0.0, comparisons: int = 1):
    """The RMS within its sampling band, plus a finite-size ``allowance``, of ``predicted``."""
    rms, band = _rms_band(ms, comparisons)
    assert abs(rms / predicted - 1) < allowance + band, (rms, predicted, band)


def _rms_outside_sampling(ms: list[float], other: float, comparisons: int = 1, miss: float = 0.0) -> bool:
    """Whether the RMS misses ``other`` by more than ``miss`` (relative) plus its sampling band."""
    rms, band = _rms_band(ms, comparisons)
    return abs(rms / other - 1) > miss + band


def test_the_rms_sampling_gate_fires_beyond_its_band_and_refuses_an_unresolved_one():
    ms = (1 + 0.05 * torch.randn(24, generator=torch.Generator().manual_seed(0), dtype=torch.float64)).tolist()
    rms, band = _rms_band(ms)
    _assert_rms_within_sampling(ms, rms * (1 + 0.9 * band))
    for sign in (1, -1):
        with pytest.raises(AssertionError):
            _assert_rms_within_sampling(ms, rms * (1 + sign * 1.1 * band))
    assert _rms_outside_sampling(ms, rms * (1 + 1.1 * band)) and not _rms_outside_sampling(ms, rms)
    assert _rms_outside_sampling(ms, rms / (1.3 + 1.1 * band), miss=0.3)
    assert not _rms_outside_sampling(ms, rms / (1.3 + 0.9 * band), miss=0.3)
    with pytest.raises(AssertionError):
        _rms_band(ms[:4])


def _model(graph: Graph, shape: Shape) -> GraphModel:
    d = derive_for(graph, ADAM, init_independent_of=tuple(a for a in shape.ratios if a.startswith("depth")))
    return GraphModel(graph, d, parameterize(d, ADAM), shape)


def test_blocks_follow_the_streams_own_depth_axis():
    graph = _stack(Mono.of(depth_outer=1))
    shape = Shape({"vocab": 8, "d": 8}, {"width": 1.0, "depth": 1.0, "depth_outer": 2.0}, {"s": 2})
    assert shape.blocks(graph, "s") == 4
    model = _model(graph, shape)
    assert sorted(k for k in model.params if k.startswith("W_up")) == [f"W_up__{i}" for i in range(4)]
    (logits,), rec = model(torch.randint(0, 8, (2, 5)), record=True)
    assert len(rec["act"]) == 4 and logits.shape == (2, 5, 8)


def test_normalized_residual_normalises_every_stream_dim():
    g = Graph()
    vocab, a, b = g.dim("vocab"), g.dim("a", width=1), g.dim("b")
    h = g.stream(g.norm(g.linear(g.input("tokens", vocab), (a, b), "embed"), "embed_norm", gain=False), "s",
                 depth=Mono.of(depth=1))
    y = g.norm(g.linear(h, (a, b), "W"), "out_norm", gain=False)
    h = g.residual(h, y, "res", normalized="step")
    g.loss(g.linear(h, vocab, "head"))
    torch.manual_seed(0)
    model = _model(g, Shape({"vocab": 8, "a": 4, "b": 3}, {"width": 1.0, "depth": 1.0}, {"s": 2}))
    _, rec = model(torch.randint(0, 8, (2, 5)), record=True)
    out = rec["res"][-1]                                    # (batch, positions, a, b)
    assert torch.allclose(out.pow(2).mean((-2, -1)), torch.ones(2, 5), atol=1e-5)
    assert not torch.allclose(out.pow(2).mean(-1), torch.ones(2, 5, 4), atol=1e-2)


def test_inputs_follow_their_encoding():
    g = Graph()
    feats, ctx, vocab, d = g.dim("feats"), g.dim("ctx"), g.dim("vocab"), g.dim("d", width=1)
    dense = g.linear(g.input("f", feats, encoding="dense"), d, "W_f")
    pos = g.linear(g.input("pos", ctx, encoding="position_index"), d, "W_p")
    g.loss(g.linear(g.norm(g.add(dense, pos, "sum"), "ln"), vocab, "head"))
    with pytest.raises(ValueError):
        g.input("bad", feats, encoding="positions")
    torch.manual_seed(0)
    model = _model(g, Shape({"feats": 16, "ctx": 5, "vocab": 8, "d": 8}, {"width": 1.0}, {}))
    ops = {op.output.name: op for op in g.ops}
    assert of(ops["W_f"]).base_gain(ops["W_f"], model.ctx) == 0.25   # CLT
    assert of(ops["W_p"]).base_gain(ops["W_p"], model.ctx) == 1.0    # one column
    tokens = torch.zeros(2, 5, dtype=torch.long)
    with pytest.raises(ValueError, match="inputs="):
        model(tokens)
    _, rec = model(tokens, record=True, inputs={"f": torch.randn(2, 5, 16)})
    w = model.params["W_p__0"] * model.multiplier("W_p")
    assert torch.allclose(rec["W_p"][0], w.T.expand(2, 5, 8))          # position t reads column t
    rms = model.predicted_rms(5, with_rho=True)
    assert rms["W_p"][0][1] == 0.0                                       # positions never share an index


def _attention(mask: str) -> Graph:
    g = Graph()
    vocab, d, heads, head_dim = g.dim("vocab"), g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    q, k, v = (g.linear(h, (heads, head_dim), f"W_{c}") for c in "qkv")
    probs = g.softmax(g.contract(q, k, over=head_dim, name="scores", scale=None), "probs", mask=mask)
    g.loss(g.linear(g.reshape(g.attend(probs, v, "attn"), (d,), "merge"), vocab, "head"))
    return g


_INITS_RMS, _INITS_SOFTMAX = 32, 32


def _shared_input_ms(keys: list[int], score_rms: float, fan_in: int, value_ms: float, repeat: float) -> float:
    """The mean square Sum_j p_j v_j adds over the width limit's independent scores and values when keys and values are
    independent Gaussian maps of one isotropic input of ``fan_in`` entries: given the weights each head's values regress
    on the scores (s_j = u . h_j, v_j = W_v h_j: share ||W_v u||^2 / (||u||^2 ||W_v||_F^2 / fan_in) = 1/fan_in of their
    energy on average), so ``value_ms`` / fan_in reads E(Sum p s)^2 / score_rms^2 for E Sum p^2, averaged over the rows'
    ``keys`` under i.i.d. N(0, score_rms^2) scores (fixed-seed draws, `softmax.SAMPLES`), on the part not shared by
    repeated tokens (``repeat``). The query's own key (also read through the query) is read as any other."""
    import numpy as np
    from tensor_engine.primitives.softmax import SAMPLES
    gain = []
    for k in keys:
        s = np.random.default_rng(0).standard_normal((SAMPLES, k)) * score_rms
        p = np.exp(s - s.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        gain.append(((p * s).sum(axis=1) ** 2).mean() / score_rms ** 2 - (p ** 2).sum(axis=1).mean())
    return (1 - repeat) * value_ms * float(np.mean(gain)) / fan_in


@pytest.mark.parametrize("mask", ["causal", "none"])
def test_softmax_mask_is_executed_and_predicted(mask):
    """The attention output at its width-limit prediction plus the finite-width term of keys and values sharing their
    input (`_shared_input_ms`): 1.4% (causal) and 4.6% (no mask) of the RMS at fan-in 64, measured 1.2% and 4.8% over
    200 held-out inits (residual -0.3% and +0.2%, unresolved at these inits); the band resolves the term."""
    from tensor_engine.primitives.keymask import Visibility
    from tensor_engine.primitives.softmax import visible_rows
    graph = _attention(mask)
    sizes = {"vocab": 256, "d": 64, "heads": 4, "head_dim": 16}
    ms = []
    for seed in range(_INITS_SOFTMAX):
        torch.manual_seed(seed)
        model = _model(graph, Shape(sizes, {"width": 1.0}, {}))
        with torch.no_grad():
            _, rec = model(torch.randint(0, 256, (64, 16)), record=True)
        later = rec["probs"][0][:, 0, 1:]                 # what the first query puts on later keys
        assert (later > 0).all() if mask == "none" else (later == 0).all()
        ms.append(rec["attn"][0].pow(2).mean().item())
    rms = model.predicted_rms(16)
    keys = visible_rows(Visibility(mask), 16, 16).sum(axis=1).tolist()
    shared = _shared_input_ms(keys, rms["scores"][0], sizes["d"], rms["W_v"][0] ** 2, 1 / sizes["vocab"])
    _assert_rms_within_sampling(ms, math.sqrt(rms["attn"][0] ** 2 + shared), comparisons=2)
    assert _rms_outside_sampling(ms, rms["attn"][0], comparisons=2)
    with pytest.raises(ValueError):
        graph.softmax(graph.tensors["scores"], "bad", mask="sliding")


def test_a_bias_declared_random_starts_random_at_its_rule_scale():
    """Graph.bias(zero_init=False): the executor initialises it at the rule's init std (not zeros)."""
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.torch_model import GraphModel, Shape

    from tensor_engine.model_zoo.models import mlp
    for zero in (True, False):
        g = mlp(2, zero_bias=zero)
        d = derive_for(g, ADAM)
        rules = parameterize(d, ADAM)
        torch.manual_seed(0)
        model = GraphModel(g, d, rules, Shape({"in": 16, "hidden": 256, "out": 256}, {"width": 1.0}, {}))
        biases = [(name, p) for name, p in model.params.items() if not g.params[name.rsplit("__", 1)[0]].is_matrix]
        assert biases
        for name, p in biases:
            rule = rules[name.rsplit("__", 1)[0]]
            if zero:
                assert torch.count_nonzero(p) == 0
            else:
                low, high = bands.std_ratio(p.numel(), tests=len(biases))
                assert low <= p.std().item() / rule.init_std.value({"width": 1.0}) <= high, name


_SEQ, _BATCH, _INITS = 4, 4, 300


def _biased(appended: bool, zero_init: bool = False) -> Graph:
    """x -> W -> bias b, and a bias b0 on a zero input: one appended position (as nn.MultiheadAttention's add_bias_kv
    traces) or every position (added to b)."""
    g = Graph()
    width = g.dim("width", width=1)
    h = g.bias(g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W"), "b", zero_init=zero_init)
    if appended:
        g.position_extents[("x", 1)] = (_SEQ, None)
        token = g.zero(g.slice(h, (width,), "token", position_index=(1, slice(0, 1))), "token_zero")
        out = g.concat([h, g.bias(token, "b0", zero_init=zero_init)], (width,), "keys", along="positions")
    else:
        out = g.add(h, g.bias(g.zero(h, "zero"), "b0", zero_init=zero_init), "sum")
    g.loss(g.linear(out, g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


_BIASED_SHAPE = Shape({"in": 16, "width": 64, "out": 8}, {"width": 1.0}, {})


def _measured_products(graph: Graph, names) -> dict[str, list[tuple]]:
    """Per tensor, per init: the mean over entries of y^2, of y_t y_s (two positions of one sequence) and of y y' (two
    sequences); NaN where a sequence has one position."""
    out = {name: [] for name in names}
    d = derive_for(graph, ADAM)
    rules = parameterize(d, ADAM)
    for seed in range(_INITS):
        torch.manual_seed(seed)
        model = GraphModel(graph, d, rules, _BIASED_SHAPE)
        with torch.no_grad():
            _, rec = model(None, record=True, inputs={"x": torch.randn(_BATCH, _SEQ, 16)})
        for name in names:
            y = rec[name][0].double()
            batch, seq = y.shape[:2]
            gram = torch.einsum("btf,csf->btcs", y, y) / y.shape[-1]
            same_b = torch.eye(batch, dtype=torch.bool)[:, None, :, None].expand(gram.shape)
            same_t = torch.eye(seq, dtype=torch.bool)[None, :, None, :].expand(gram.shape)
            out[name].append((gram[same_b & same_t].mean().item(), gram[same_b & ~same_t].mean().item(),
                              gram[~same_b].mean().item()))
    return out


def _assert_within_sampling(measured: list[tuple], predicted: tuple, name: str):
    """Each predicted moment within 4 standard errors of its mean over the independent inits (a Gaussian 4-sigma band),
    the standard error resolving it to 5% of the mean square."""
    values = torch.tensor(measured, dtype=torch.float64)
    for k, (column, target) in enumerate(zip(values.T, predicted)):
        if target is None:
            continue
        se = (column.std() / len(column) ** 0.5).item()
        assert 4 * se < 0.05 * predicted[0], (name, k, se)
        assert abs(column.mean().item() - target) < 4 * se, (name, k, column.mean().item(), target, se)


def test_a_random_bias_adds_its_init_energy_shared_by_every_use():
    """predict: x + m b adds m^2 sigma^2 to every entry, fully correlated across positions and sequences; on a zero input
    (an appended key position) it is the position's whole energy."""
    graph = _biased(appended=True)
    predicted = _model(graph, _BIASED_SHAPE).predicted_rms(_SEQ, with_rho=True)
    (rms, rho), (token_rms, token_rho) = predicted["b"][0], predicted["b0"][0]
    assert rho > 0 and token_rms > 0
    measured = _measured_products(graph, ("b", "b0"))
    _assert_within_sampling(measured["b"], (rms ** 2, rho * rms ** 2, None), "b")
    # one position per sequence: its correlation is between sequences, which the shared b makes the same
    _assert_within_sampling(measured["b0"], (token_rms ** 2, None, token_rho * token_rms ** 2), "b0")


def test_a_random_bias_enters_the_first_step_forward_statistics():
    """first_step: the bias's uses mix the input's with an all-ones block by energy; on a zero input every position gets
    the bias's energy."""
    import numpy as np

    from tensor_engine.step_constants import step_constants
    graph = _biased(appended=False)
    model = _model(graph, _BIASED_SHAPE)
    steps = step_constants(model, ADAM, batch=_BATCH, seq_len=_SEQ, betas=DEFAULT_BETAS)
    forward = steps.forward
    measured = _measured_products(graph, ("b", "b0", "sum"))
    for name in ("b", "b0", "sum"):
        stat = forward[name][0]
        ms = stat.rms ** 2
        across = stat.rho if stat.rho_across is None else stat.rho_across
        _assert_within_sampling(measured[name], (ms, stat.rho * ms, across * ms), name)
    assert np.array_equal(forward["b0"][0].uses.within, np.ones((_SEQ, _SEQ)))
    for name in ("b", "b0"):            # its stored init std (a sphere's radius), read from its drawn entries
        drawn = model.params[f"{name}__0"]
        low, high = bands.std_ratio(drawn.numel(), tests=2)
        assert low <= drawn.std().item() / steps.params[(name, 0)].law.stored_std <= high, name


def test_a_zero_init_bias_leaves_the_statistics_unchanged():
    from tensor_engine.step_constants import step_constants
    graph = _biased(appended=False, zero_init=True)
    model = _model(graph, _BIASED_SHAPE)
    predicted = model.predicted_rms(_SEQ, with_rho=True)
    assert predicted["b"] == predicted["W"] and predicted["b0"] == predicted["zero"]
    steps = step_constants(model, ADAM, batch=_BATCH, seq_len=_SEQ, betas=DEFAULT_BETAS)
    x, y = steps.forward["W"][0], steps.forward["b"][0]
    assert steps.params[("b", 0)].law.stored_std == 0.0
    assert (y.rms, y.rho, y.rho_across, y.kurt, y.abs, y.uses) == (x.rms, x.rho, x.rho_across, x.kurt, x.abs, x.uses)


def test_sliced_bias_rejects_incomplete_or_symbolically_inconsistent_storage():
    g = Graph()
    feature = g.dim("feature", width=1)
    packed = g.dim("packed", width=1)
    other = g.dim("other", width=2)
    x = g.input("x", feature, encoding="dense")
    with pytest.raises(ValueError, match="bias missing_slice: param_dims and param_slice"):
        g.bias(x, "missing_slice", param_dims=(packed,))
    with pytest.raises(ValueError, match="bias missing_dims: param_dims and param_slice"):
        g.bias(x, "missing_dims", param_slice=(Fraction(0), Fraction(1, 3)))
    with pytest.raises(ValueError, match="bias wrong_growth: invalid parameter slice"):
        g.bias(x, "wrong_growth", param_dims=(other,), param_slice=(Fraction(0), Fraction(1, 3)))


@pytest.mark.parametrize("stored, expected, message", [
    (10, 4, "non-integral endpoints"),
    (12, 5, "has size 4, expected 5"),
])
def test_sliced_bias_rejects_invalid_concrete_shape_before_execution(stored, expected, message):
    g = Graph()
    feature = g.dim("feature", width=1)
    packed = g.dim("packed", width=1)
    x = g.input("x", feature, encoding="dense")
    y = g.bias(x, "selected", param_name="packed_bias", param_dims=(packed,),
               param_slice=(Fraction(0), Fraction(1, 3)))
    g.loss(y, CROSS_ENTROPY)
    shape = Shape({"feature": expected, "packed": stored}, {"width": 1.0}, {})
    with pytest.raises(ValueError, match=rf"bias selected: parameter 'packed_bias'.*{message}"):
        _model(g, shape)


@pytest.mark.parametrize("features", [1, 2, 3])
def test_rope_rotates_the_last_dim_for_any_number_of_feature_dims(features):
    """The executed rope op on (batch, positions, *features) against a direct rotate-half reference."""
    g = Graph()
    dims = tuple(g.dim(f"f{i}") for i in range(features - 1)) + (g.dim("d"),)
    x = g.input("x", dims, encoding="dense")
    out = g.rope(x, "rot", over=dims[-1])
    sizes = (2, 3, 4)[:features - 1] + (8,)
    torch.manual_seed(0)
    v = torch.randn(2, 5, *sizes)
    y = of(out.producer).run(out.producer, [v], None, None)
    T, d = v.shape[1], v.shape[-1]
    inv = 10000.0 ** (-torch.arange(0, d, 2, dtype=v.dtype) / d)
    ang = torch.arange(T, dtype=v.dtype)[:, None] * inv[None]
    cos = ang.cos().view(1, T, *([1] * (features - 1)), d // 2)
    sin = ang.sin().view(1, T, *([1] * (features - 1)), d // 2)
    x1, x2 = v[..., :d // 2], v[..., d // 2:]
    assert torch.allclose(y, torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1))


def test_rope_rejects_an_odd_rotary_dimension():
    from tensor_engine import torch_ops

    with pytest.raises(ValueError, match=r"rope: rotary feature dimension must be even, got 3"):
        torch_ops.rope(torch.randn(2, 4, 3), lead=0)


def test_graph_model_rejects_an_odd_rotary_dimension():
    g = Graph()
    d = g.dim("d", width=1)
    g.rope(g.input("x", d, encoding="dense"), "rot", over=d)

    with pytest.raises(ValueError, match=r"rope 'rot': rotary feature dimension must be even, got 3"):
        GraphModel(g, None, {}, Shape({"d": 2}, {"width": 1.5}, {}))


def test_graph_model_rejects_a_mismatched_feature_concat_extent():
    g = Graph()
    left, right, declared = (g.dim(name) for name in ("left", "right", "declared"))
    x = g.input("x", left, encoding="dense")
    y = g.input("y", right, encoding="dense")
    g.concat([x, y], (declared,), "joined")

    shape = Shape({"left": 2, "right": 3, "declared": 99}, {}, {})
    with pytest.raises(
        ValueError,
        match=r"concat joined: output feature extent 99 does not equal the sum of input extents 5",
    ):
        GraphModel(g, None, {}, shape)


def test_a_feature_concat_joins_its_linked_axis_where_the_output_repeats_its_dim():
    """Two (n, h) parts joined into (n, n) along the second axis: run, shape check and lineage read the joined axis
    from `Concat.axis_links`, not the first axis holding n."""
    g = Graph()
    one, n, h = g.dim("one", base_size=1), g.dim("n", width=1), g.dim("h", width=1)
    x = g.input("x", one, encoding="dense")
    parts = [g.linear(x, (n, h), f"W{i}") for i in range(2)]
    g.loss(g.concat(parts, (n, n), "joined"), CROSS_ENTROPY)
    d = derive_for(g, SGD)
    model = GraphModel(g, d, parameterize(d, SGD), Shape({"one": 1, "n": 8, "h": 4}, {"width": 2.0}, {})).double()
    _, recorded = model(None, record=True, inputs={"x": torch.ones(1, 1, 1, dtype=torch.float64)})
    joined = recorded["joined"][0]
    assert joined.shape[-2:] == (16, 16)
    torch.testing.assert_close(joined, torch.cat([recorded["W0"][0], recorded["W1"][0]], dim=-1))


_TIED_BASE = {"heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 16}


def _tied_logits_ms(graph, deriv, rules, shape, unit, seeds=_INITS_RMS, seq=16):
    """The executed logits' mean square at each of ``seeds`` inits and random tokens, and the model of the last seed."""
    ms = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        model = GraphModel(graph, deriv, rules, shape, unit=unit, seq_len=seq if unit else None)
        tokens = torch.randint(0, shape.base["vocab"], (8, seq), generator=torch.Generator().manual_seed(100 + seed))
        with torch.no_grad():
            (logits,), _ = model(tokens)
        ms.append(logits.pow(2).mean().item())
    return ms, model


# how far the CLT reading alone misses at d >= vocab: master's band, measured, not derived (the engine's own term
# there is 0.40-3.0 of the CLT mean square at these shapes, at most d / vocab of it, so no sqrt(2) - 1 follows)
OWN_TERM_MISS = 0.3


@pytest.mark.parametrize("vocab, width", [(512, 32), (32, 64), (16, 128)])
def test_a_tied_head_s_init_rms_adds_its_own_rows(vocab, width):
    """A tied embedding and head: the head reads a stream holding its token's row, so the token's logit adds the own
    term (`own_rows`: at most d / vocab of the CLT mean square, comparable to it at d >= vocab) to the CLT sum. Predicted matches executed
    at vocab >> d and d >= vocab; the CLT reading alone misses where the own term dominates."""
    from tensor_engine.model_zoo.models import deep_transformer
    graph = deep_transformer(tied=True)
    deriv = derive_for(graph, ADAM)
    assert "own-row readout" in {s.name for s in deriv.stated}
    shape = Shape({**_TIED_BASE, "vocab": vocab, "d_model": 16}, {"width": width / 16, "depth": 1.0}, {"stream": 2})
    ms, model = _tied_logits_ms(graph, deriv, parameterize(deriv, ADAM), shape, unit=False)
    rms = model.predicted_rms(16)
    _assert_rms_within_sampling(ms, rms["unembed"][0], comparisons=2)
    head = graph.tensors["unembed"].producer
    clt = of(head).predict(head, [(rms["ln_f"][0], 0.0)], model.ctx)[0]
    if width >= vocab:
        assert _rms_outside_sampling(ms, clt, comparisons=2, miss=OWN_TERM_MISS), (ms, clt)
    else:       # the CLT holds up to the own term's O(width / vocab) share of the mean square
        _assert_rms_within_sampling(ms, clt, allowance=math.sqrt(1 + width / vocab) - 1, comparisons=2)


def test_a_tied_head_over_a_vocabulary_growing_with_width_adds_its_own_rows():
    """With the vocabulary growing alongside d the embedding is a Gaussian matrix (its head a Z-dot product, no
    coherent contraction), yet the own term stays d / V of the mean square: predicted, not the CLT sum alone."""
    g = Graph()
    vocab, d = g.dim("vocab", width=1), g.dim("d", width=1)
    s = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "s", depth=Mono.of(depth=1))
    h = g.residual(s, g.linear(g.act(g.linear(g.norm(s, "ln"), d, "W_up"), "relu", name="act"), d, "W_down"), "res")
    g.loss(g.linear(g.norm(h, "ln_f", gain=False), vocab, "head", shared="embed", scale=None, free_axes=("width",)),
           CROSS_ENTROPY)
    deriv = derive_for(g, ADAM)
    shape = Shape({"vocab": 64, "d": 64}, {"width": 1.0, "depth": 1.0}, {"s": 2})
    ms, model = _tied_logits_ms(g, deriv, parameterize(deriv, ADAM), shape, unit=False)
    rms = model.predicted_rms(16)
    head = g.tensors["head"].producer
    clt = of(head).predict(head, [(rms["ln_f"][0], 0.0)], model.ctx)[0]
    _assert_rms_within_sampling(ms, rms["head"][0], comparisons=2)
    assert _rms_outside_sampling(ms, clt, comparisons=2)


@pytest.mark.parametrize("vocab, width", [(512, 128), (16, 128)])
def test_a_tied_head_s_unit_constant_is_its_base_shape_s_and_its_multiplier_carries_the_width(vocab, width):
    """Unit scaling divides the head by its predicted RMS at the base shape (`own_rows`): the logits start at RMS 1
    there; at a wider shape the constant is the same, the head's effective multiplier follows the derived rules and
    the executed logits match the prediction (below the crossover d ~ V they fall like n^-1/2)."""
    from tensor_engine import UnitInit
    from tensor_engine.model_zoo.models import deep_transformer
    graph = deep_transformer(tied=True)
    deriv = derive_for(graph, ADAM)
    rules = parameterize(deriv, ADAM, UnitInit())
    head = graph.tensors["unembed"].producer
    effective = []
    for ratio in (1.0, width / 16):
        shape = Shape({**_TIED_BASE, "vocab": vocab, "d_model": 16}, {"width": ratio, "depth": 1.0}, {"stream": 2})
        ms, model = _tied_logits_ms(graph, deriv, rules, shape, unit=True)
        _assert_rms_within_sampling(ms, model.predicted_rms(16)["unembed"][0], comparisons=3)
        if ratio == 1.0:
            _assert_rms_within_sampling(ms, 1.0, comparisons=3)
        effective.append((model.use_multiplier(head) * model.factor(head), model.op_scale[(head, 0)]))
    (base, constant), (wide, wide_constant) = effective
    derived = (rules["embed"].multiplier + deriv.factors["unembed"]).value({"width": width / 16, "depth": 1.0})
    assert wide_constant == constant and wide / base == pytest.approx(derived, rel=1e-12), (effective, derived)


def test_a_tied_head_s_unit_constant_absorbs_the_depth_its_multiplier_does_not_carry():
    """The base-shape pass holds only the axes the head's derived multiplier carries (here the width): at depth 4 the
    constant differs from the base's, so the logits still start at RMS 1 where the stream is deeper, less the final
    norm's spread on the own logit (O(1/n)): above master's edge 0.95 (not derived: `_own_row_approx` is no floor),
    and within the sampling band of `_own_row_approx`, a separate check."""
    from tensor_engine import UnitInit
    from tensor_engine.model_zoo.models import deep_transformer
    graph = deep_transformer(tied=True)
    deriv = derive_for(graph, ADAM)
    rules = parameterize(deriv, ADAM, UnitInit())
    head = graph.tensors["unembed"].producer
    constants = []
    for depth in (1.0, 4.0):
        shape = Shape({**_TIED_BASE, "vocab": 16, "d_model": 16}, {"width": 1.0, "depth": depth}, {"stream": 2})
        ms, model = _tied_logits_ms(graph, deriv, rules, shape, unit=True)
        assert model._multiplier_scale(head).axes == {"width"}
        rms, band = _rms_band(ms, comparisons=4)
        assert 0.95 < rms < 1 + band, (rms, band)
        _assert_rms_within_sampling(ms, _own_row_approx(graph, model, 16), comparisons=4)
        constants.append(model.op_scale[(head, 0)])
    assert constants[1] < 0.95 * constants[0], constants


def _own_row_approx(graph, model, vocab: int) -> float:
    """The tied logits' RMS under the final norm's spread, approximately: the own logit k e . h / r (r the norm's
    per-position RMS) has E[y^2] >= k^2 (E e . h)^2 / E r^2 (Cauchy-Schwarz), `claims.LINEAR_INIT_COHERENT`'s squared
    mean alone; the other logits read a unit direction, untouched by the spread. Not a floor: E r^2 and E e . h are read
    at their predicted values (`own_rows.OWN_ROW`: h = e + z, coefficient 1), which miss the stream's finite-width
    spread, so it does not follow the fall from depth 1 to depth 4 (at depth 4: measured 0.9656, this 0.969).
    Measured: the own logit 7% (depth 1) and 11% (depth 4) below its prediction, the others at theirs (200 held-out
    inits)."""
    from tensor_engine.claims import LINEAR_INIT_COHERENT
    from tensor_engine.init_law import ENTRY_KURTOSIS
    head = graph.tensors["unembed"].producer
    rms = model.predicted_rms(16)
    n, s = model.ctx.numel(head.inputs[0].dims), rms["embed"][0]
    rest = n * (rms[graph.tensors["ln_f"].producer.inputs[0].name][-1] ** 2 - s ** 2)
    full = LINEAR_INIT_COHERENT.evaluate(k=1.0, c=1.0, n=n, s=s, m4=ENTRY_KURTOSIS[model.init_law] * s ** 4, z=rest)
    mean = LINEAR_INIT_COHERENT.evaluate(k=1.0, c=1.0, n=n, s=s, m4=s ** 4, z=0.0)
    clt = of(head).predict(head, [(rms["ln_f"][0], 0.0)], model.ctx)[0] * model.op_scale[(head, 0)]
    own = vocab * rms["unembed"][0] ** 2 - (vocab - 1) * clt ** 2
    return math.sqrt((own * mean / full + (vocab - 1) * clt ** 2) / vocab)


@pytest.mark.parametrize("tied, passes", [(False, 1), (True, 2)], ids=["untied", "tied"])
def test_unit_op_scales_reads_the_base_shape_only_for_a_derived_own_row(monkeypatch, tied, passes):
    from tensor_engine import UnitInit
    from tensor_engine.model_zoo.models import deep_transformer
    graph = deep_transformer(tied=tied)
    deriv = derive_for(graph, ADAM)
    shape = Shape({**_TIED_BASE, "vocab": 16, "d_model": 16}, {"width": 2.0, "depth": 1.0}, {"stream": 2})
    model = GraphModel(graph, deriv, parameterize(deriv, ADAM, UnitInit()), shape, unit=True, seq_len=16)
    calls = []
    predicted_rms = model.predicted_rms
    monkeypatch.setattr(model, "predicted_rms", lambda *a, **kw: calls.append(1) or predicted_rms(*a, **kw))
    model.unit_op_scales(16)
    assert bool(model.own_rows) is tied and len(calls) == passes


def test_absorbed_constants_cancel_only_exactly(monkeypatch):
    """`rescaling.absorbed` carries op constants as exact rationals: 2 and 1/2 on a product's operands cancel and move
    nothing; 3 and the float 1/3, whose float product rounds to 1.0, do not, and their product moves into the head. A
    slot of non-integer degree, whose power of a constant is not rational, is refused."""
    from tensor_engine.primitives.base import rescaled
    from tensor_engine.primitives.mul import Mul
    from tensor_engine.rescaling import absorbed
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    x = g.input("x", d_in, encoding="dense")
    u = g.act(g.linear(x, n, "W_u"), "relu", "u")
    v = g.act(g.linear(x, n, "W_v"), "relu", "v")
    g.loss(g.linear(g.mul(u, v, "uv"), d_out, "head"))
    ops = {op.output.name: op for op in g.ops}
    assert absorbed(g, {(ops["u"], 0): 2.0, (ops["v"], 0): 0.5}) == {}
    assert 3.0 * (1 / 3) == 1.0
    assert absorbed(g, {(ops["u"], 0): 3.0, (ops["v"], 0): 1 / 3}) == {(ops["head"], 0): 3 * Fraction(1 / 3)}
    monkeypatch.setattr(Mul, "rescaling", lambda self, op: rescaled(op, {0: Fraction(1, 2), 1: 1}))
    with pytest.raises(DerivationError, match="degree 1/2"):
        absorbed(g, {(ops["u"], 0): 4.0})


def test_a_weight_read_on_its_own_transpose_of_a_dense_code_adds_its_own_rows():
    """W (W^T c) with c a dense fixed-size code: no coherent mean (c has mean zero), but the own rows dominate the RMS
    (`own_rows`, the source's input dense: E[c_i^2] = ms(c))."""
    g = Graph()
    d_in, n, code = g.dim("in"), g.dim("hidden", width=1), g.dim("code")
    c = g.linear(g.input("x", d_in), code, "V1")
    a = g.linear(c, n, "W")
    g.loss(g.linear(a, code, "R"))
    g.loss(g.linear(g.stop_gradient(a, "ad"), code, "Wf", shared="W"))
    deriv = derive_for(g, ADAM)
    shape = Shape({"in": 8, "hidden": 64, "code": 4}, {"width": 8.0}, {})
    ms = []
    for seed in range(150):
        torch.manual_seed(seed)
        model = GraphModel(g, deriv, parameterize(deriv, ADAM), shape)
        with torch.no_grad():
            outs, _ = model(torch.randint(0, 8, (1, 64), generator=torch.Generator().manual_seed(100 + seed)))
        ms.append(outs[1].pow(2).mean().item())
    rms = model.predicted_rms(64)
    wf = g.tensors["Wf"].producer
    clt = of(wf).predict(wf, [(rms["ad"][0], 0.0)], model.ctx)[0]
    _assert_rms_within_sampling(ms, rms["Wf"][0], comparisons=2)
    assert _rms_outside_sampling(ms, clt, comparisons=2)


def _tied_head(between=lambda g, h: h, embed_dims=None, extra=None):
    """tokens -> embed -> (``extra``) -> ``between`` -> a head tied to embed."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.linear(g.input("tokens", vocab), embed_dims(g) if embed_dims else d, "embed")
    if extra is not None:
        h = extra(g, h)
    g.loss(g.linear(between(g, h), vocab, "head", shared="embed"), CROSS_ENTROPY)
    return g


def _refusal(graph, base, **kw):
    """The head's init-moment refusal (None: derived) and the model."""
    deriv = derive_for(graph, ADAM)
    model = GraphModel(graph, deriv, parameterize(deriv, ADAM), Shape(base, {"width": 1.0, "depth": 1.0}, {"s": 1}),
                       **kw)
    return model.unpredicted.get("head"), model


_BASE = {"vocab": 64, "d": 32, "heads": 4, "head_dim": 8}


def _normed(g, h):
    return g.norm(h, "ln", gain=False)


def _normalised_stream(g, h):
    s = g.stream(g.norm(h, "en", gain=False), "s", depth=Mono.of(depth=1))
    return g.residual(s, g.norm(g.linear(s, g.dims["d"], "W"), "bn", gain=False), "res", normalized="step")


def _second_lookup(g, h):
    other = g.linear(g.input("other", g.dims["vocab"]), g.dims["d"], "e2", shared="embed")
    return g.add(h, other, "sum")


def _pretrained():
    g = _tied_head(_normed)
    g.freeze("embed", pretrained=True)
    return g


@pytest.mark.parametrize("build, kw, expected", [
    (lambda: _tied_head(lambda g, h: g.act(h, "tanh", name="a")), {},
     "through act a, which has an exponent reading only: taken at its slope at 0, an approximation"),
    (lambda: _tied_head(_normalised_stream), {},
     "through residual res, which has an exponent reading only: a normalised residual renormalises its sum"),
    (lambda: _tied_head(lambda g, h: g.norm(h, "hn", gain=False, over=(g.dims["head_dim"],)),
                        embed_dims=lambda g: (g.dim("heads", width=1), g.dim("head_dim"))), {},
     "through norm hn, which has an exponent reading only: its statistic does not concentrate"),
    (_pretrained, {}, "embed is pretrained, convolutional or grouped"),
    (lambda: _tied_head(_normed), {"init_law": "orthogonal"},
     "its rows are drawn by the orthogonal law, whose entries are not independent"),
], ids=["activation", "normalised_residual", "fixed_count_norm", "pretrained", "orthogonal"])
def test_a_tied_head_s_own_row_refusal_names_what_is_missing(build, kw, expected):
    """Where the own-row moment has no rule its init moment refuses, naming why and saying to untie."""
    refusal, _ = _refusal(build(), _BASE, **kw)
    assert refusal.startswith("head: its init moment reads embed's own rows, but ") and expected in refusal, refusal
    assert refusal.endswith(": untie embed for init predictions and unit scaling (the derived rules and the mup gauge's "
                            "execution do not read it)"), refusal


def test_a_tied_head_reading_per_block_copies_of_its_rows_refuses_its_moment():
    """Rows each block looks up for itself: the model keys own coefficients by op, not by layer, so it refuses."""
    from tests.tp_models import tied_depth_writes
    graph = tied_depth_writes(in_block=True)
    deriv = derive_for(graph, ADAM)
    model = GraphModel(graph, deriv, parameterize(deriv, ADAM),
                       Shape({"vocab": 8, "d": 16, "feat": 8}, {"width": 1.0, "depth": 1.0}, {"st": 2}))
    assert "embed has a copy per block of stream st" in model.unpredicted["head"]


def test_a_tied_head_with_two_sources_has_no_own_row_rule():
    """Two lookups of the head's weight feed its input: no single source (read off `own_rows`, structure only)."""
    from tensor_engine.own_rows import own_rows
    from tensor_engine.provenance import init_provenance
    graph = _tied_head(_normed, extra=_second_lookup)
    (row,) = own_rows(graph, init_provenance(graph)).values()
    assert row.source is None and row.missing == "embed has 2 upstream uses in the other orientation, not one"


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_second_lookup_of_a_tied_weight_derives_the_rules_of_one(optimizer):
    """The share variable `M[ln:shared]` is built in some solves of a derive and not others, so the solves' variables
    differ: a solve's certificates are sampled only against its own variables. The rules and issues are those of one
    lookup (the norm's input is named `sum`, not `embed`), but for the premise of the sum's change row embed's change
    crosses."""
    two = derive_for(_tied_head(_normed, extra=_second_lookup), optimizer)
    one = derive_for(_tied_head(_normed), optimizer)
    two_rules, one_rules = parameterize(two, optimizer), parameterize(one, optimizer)
    assert two_rules.keys() == one_rules.keys() == {"embed"}
    for name in one_rules:
        assert replace(two_rules[name], assumes=()) == replace(one_rules[name], assumes=()), name
        assert set(one_rules[name].assumes) <= set(two_rules[name].assumes)
        gained = {s.name for s in two_rules[name].assumes} - {s.name for s in one_rules[name].assumes}
        assert gained == sum_change_readings(two, "sum")
    assert [i.replace("input sum", "input embed") for i in two.issues] == one.issues


def _own_row_notes_of(graph, *args):
    return [n for n in derive_for(graph, ADAM, *args).assumed if "reads its own rows over a fixed count" in n]


def test_a_tied_head_notes_its_crossover_only_where_its_own_row_is_derived():
    from tensor_engine.own_rows import own_rows
    from tensor_engine.provenance import init_provenance
    for graph, derived in ((_tied_head(_normed), True), (_tied_head(_normed, extra=_second_lookup), False)):
        (row,) = own_rows(graph, init_provenance(graph)).values()
        assert (row.missing is None) is derived
        assert len(_own_row_notes_of(graph)) == derived


def test_a_tied_head_notes_no_crossover_where_its_coherent_term_is_not_above_the_remainder_or_not_coherent():
    """No note for an own row whose coherent term does not exceed the remainder's CLT sum (the embedding scaled by
    n^-1/2 before a stream of unit scale: `solve.OwnFraction`), nor for a derived own row the user reads as a CLT
    sum."""
    from tensor_engine import Assumptions
    from tensor_engine.own_rows import own_rows
    from tensor_engine.provenance import init_provenance
    g = Graph()
    vocab, d, feat = g.dim("vocab"), g.dim("d_model", width=1), g.dim("feat")
    e = g.scale(g.linear(g.input("tokens", vocab), d, "embed"), Mono.of(width=Fraction(-1, 2)), name="small")
    h = g.add(e, g.linear(g.input("x", feat), d, "W_x"), "h")
    g.loss(g.linear(g.norm(h, "ln"), vocab, "unembed", shared="embed", scale=None, free_axes=("width",)))
    (row,) = own_rows(g, init_provenance(g)).values()
    assert row.missing is None
    f = derive_for(g, ADAM).own_fractions["unembed"]
    assert f.coherent.le(f.remainder)
    assert _own_row_notes_of(g) == []
    tied = _tied_head(_normed)
    assert len(_own_row_notes_of(tied)) == 1
    assert _own_row_notes_of(tied, Assumptions(init_coherent=())) == []


def test_a_tied_head_s_moment_needs_its_input_s_history():
    refusal, model = _refusal(_tied_head(_normed), _BASE)
    assert refusal is None
    with pytest.raises(DerivationError, match=r"^head: its init moment reads its input's own component"):
        model.predicted_rms(4, unit_inputs=True)


def test_a_tied_head_s_first_step_constants_refuse_naming_the_two_uses():
    """First-step constants of a tied head refuse: its init moment is derived (or why not), not its weight's two-use
    gradient law."""
    from tensor_engine.step_constants import step_constants
    _, model = _refusal(_tied_head(_normed), _BASE)
    with pytest.raises(DerivationError) as error:
        step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)
    assert str(error.value) == (
        "first-step constants of head: it reads embed's own rows (`own_rows`); its init moment is derived, and neither "
        "the first step's joint gradient law of embed's two uses (whose sum this use's input correlates with the rows) "
        "nor its backward through them is: untie embed for first-step constants")
    _, model = _refusal(_tied_head(lambda g, h: g.act(h, "tanh", name="a")), _BASE)
    with pytest.raises(DerivationError, match=r"its init moment is not derived \(its input carries embed through"):
        step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)


def test_a_size_changing_slice_is_not_executed():
    """`Graph.slice` may change the feature count (a feature slice, or positions folded into features); which
    features it keeps is not recorded, so it is refused with a clear error rather than a failed reshape."""
    from tensor_engine.primitives import of
    g = Graph()
    a, b = g.dim("a"), g.dim("b")
    part = g.slice(g.input("x", a, encoding="dense"), (b,), "part")
    sizes = {"a": 6, "b": 2}
    ctx = type("Ctx", (), {"size": staticmethod(lambda d: sizes[d.name])})()
    with pytest.raises(UnsupportedMeasurementError, match="changes the number of features"):
        of(part.producer).run(part.producer, [torch.randn(2, 3, 6)], None, ctx)
    sizes["b"] = 6
    assert of(part.producer).run(part.producer, [torch.randn(2, 3, 6)], None, ctx).shape == (2, 3, 6)


def test_a_slice_that_records_what_it_keeps_is_executed():
    """A feature slice with ``select`` (the part of each feature dim it keeps, as fractions of the dim's size) is executed
    as that slice, at any size of the dim; the frontend records it for `x[..., a:b]`, `split` and `chunk`."""
    from fractions import Fraction
    g = Graph()
    a, b = g.dim("a", width=1), g.dim("b", width=1)
    part = g.slice(g.input("x", a, encoding="dense"), (b,), "part", select={0: (Fraction(1, 4), Fraction(3, 4))})
    sizes = {"a": 8, "b": 4}
    ctx = type("Ctx", (), {"size": staticmethod(lambda d: sizes[d.name])})()
    x = torch.randn(2, 3, 8)
    assert torch.equal(of(part.producer).run(part.producer, [x], None, ctx), x[..., 2:6])
    sizes.update(a=16, b=8)                                  # the same fraction at twice the width
    y = torch.randn(2, 3, 16)
    assert torch.equal(of(part.producer).run(part.producer, [y], None, ctx), y[..., 4:12])


def test_the_frontend_records_the_part_a_slice_keeps():
    import torch.nn as nn
    from tensor_engine.frontend import trace

    class Net(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.e, self.fused, self.mix, self.out = (nn.Embedding(32, w), nn.Linear(w, 3 * w, bias=False),
                                                       nn.Linear(w, 24, bias=False), nn.Linear(w, 32, bias=False))
            self.small = nn.Linear(4, 32, bias=False)

        def forward(self, idx):
            h = self.e(idx)
            q, k, v = self.fused(h).chunk(3, dim=-1)
            return self.out(q * k + v) + self.small(self.mix(h)[..., 8:12])

    t = trace(lambda w: Net(w), lambda m: (torch.randint(0, 32, (2, 8)),), (16, 32), {"idx": "BT"})
    from fractions import Fraction as F
    kept = [op.attrs["select"] for op in t.graph.ops if op.kind == "reshape"]
    assert kept == [{0: (F(0), F(1, 3))}, {0: (F(1, 3), F(2, 3))}, {0: (F(2, 3), F(1))}, {0: (F(1, 3), F(1, 2))}]


def test_a_convolution_is_not_executed():
    """A conv is a linear map over (features x a fixed kernel window) at each spatial position; the executor has no
    spatial layout, so it refuses instead of contracting the kernel window with the positions axis."""
    from tensor_engine.primitives import of
    g = Graph()
    out = g.conv(g.input("x", g.dim("c"), encoding="dense"), g.dim("d", width=1), g.dim("k"), "conv")
    with pytest.raises(UnsupportedMeasurementError, match="convolution"):
        of(out.producer).run(out.producer, [torch.randn(2, 3, 4)], torch.randn(5, 4, 3), None)


def test_a_gain_over_a_leading_feature_dim_is_not_taken_for_a_suffix():
    """A per-head gain on a (heads, features) tensor varies along the dim before the last: it is laid out by dim, not
    broadcast from the right (which silently multiplied the wrong axis, or failed when the sizes differ)."""
    g = Graph()
    vocab, heads, feat = g.dim("vocab"), g.dim("heads", width=1), g.dim("feat")
    x = g.linear(g.input("tokens", vocab), (heads, feat), "embed")
    y = g.gain(x, "temp", (heads,))
    g.loss(g.linear(g.norm(y, "ln", gain=False, over=(heads, feat)), vocab, "head"))
    shape = Shape({"vocab": 8, "heads": 4, "feat": 3}, {"width": 1.0}, {})
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), shape)
    with torch.no_grad():
        next(v for k, v in model.params.items() if k.startswith("temp")).copy_(torch.arange(1.0, 5.0))
    (_,), rec = model(torch.randint(0, 8, (2, 5)), record=True)
    before, after = rec[x.name][0], rec[y.name][0]
    ratio = (after / before).mean(dim=(0, 1, 3))
    assert torch.allclose(ratio / ratio[0], torch.arange(1.0, 5.0), atol=1e-5)
    assert torch.allclose(after / before, ratio.view(1, 1, 4, 1).expand_as(after), atol=1e-5)


def test_gain_matches_one_repeated_dimension_occurrence_from_the_right():
    g = Graph()
    width = g.dim("width", width=1)
    gain = g.gain(g.input("x", (width, width)), "gain", (width,)).producer
    assert gain.attrs["uses"] == Mono.of(width=1)


def test_gain_rejects_a_dimension_absent_from_the_input_with_parameter_context():
    g = Graph()
    x = g.input("x", g.dim("width", width=1))
    with pytest.raises(ValueError, match="gain.*parameter dims"):
        g.gain(x, "gain", (g.dim("other"),))


def test_a_frontend_traced_graph_runs_in_graph_model_and_the_finite_trace():
    """Parameters named by module path ('h.0.c_attn.weight') contain dots, which torch forbids in a module's names:
    `GraphModel` keeps them under a stand-in character and reads them back as given, so a traced model runs on the
    engine's own executor (and in `tp.finite`, the finite side of the limit checks)."""
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.frontend import trace
    from tensor_engine.tp.finite import finite_trace
    from tensor_engine.model_zoo.torch_models import GPT
    t = trace(GPT, lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64), {"idx": "BT"}, objective=CROSS_ENTROPY)
    d = derive_for(t.graph, ADAM)
    rules = parameterize(d, ADAM)
    base = {name: size for name, size in t.base_sizes.items() if name in t.graph.dims}
    blocks = {s: 1 for s in roles.blocks(t.graph)}
    model = GraphModel(t.graph, d, rules, Shape(base, {"width": 1.0}, blocks))
    assert "h.0.c_attn.weight__0" in model.params and "h.0.c_attn.weight__0" in model.params.keys()
    (logits,), _ = model(torch.randint(0, 64, (2, 6)), record=True)
    assert logits.shape[:2] == (2, 6)
    tokens = torch.randint(0, 64, (2, 6))
    trace_ = finite_trace(t.graph, d, rules, ADAM, base, {"width": 1.0}, tokens, tokens, 1, base_depth=blocks, seed=0)
    assert trace_["grads"][0] and all(torch.isfinite(g).all() for g in trace_["grads"][0].values())


def _embed_graph() -> Graph:
    g = Graph()
    g.loss(g.linear(g.input("tokens", g.dim("vocab")), g.dim("d", width=1), "embed"), CROSS_ENTROPY)
    return g


_EMBED_SHAPE = Shape({"vocab": 4, "d": 4}, {"width": 1.0}, {})


def test_a_trainable_parameter_without_a_rule_is_refused_at_init():
    with pytest.raises(DerivationError, match="missing rule for trainable parameter 'embed'"):
        GraphModel(_embed_graph(), None, {}, _EMBED_SHAPE)


def test_a_trainable_parameter_without_a_rule_has_no_multiplier():
    graph = _embed_graph()
    d = derive_for(graph, ADAM)
    model = GraphModel(graph, d, parameterize(d, ADAM), _EMBED_SHAPE)
    model.rules = {}
    with pytest.raises(DerivationError, match="missing rule for trainable parameter 'embed'"):
        model.multiplier("embed")


def test_a_feature_reduction_over_no_dimension_is_refused():
    """torch reduces every axis for dim=(): the builder refuses it rather than record an op the rules read as a copy."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    with pytest.raises(ValueError, match="over no dimension"):
        g.feature_reduce(x, (), d, "none", "sum", (), False)


@pytest.mark.parametrize("sizes", [(3, 4), (2, None)], ids=["base sizes", "executed sizes"])
def test_an_expand_is_a_whole_number_of_repeats_before_any_rule_reads_it(sizes):
    """An output dim that is not a multiple of its source's is refused where the sizes are known: at build from base
    sizes, else at `GraphModel` from the executed ones, never first at `run` after the derivation read the copies."""
    g = Graph()
    kv, heads = g.dim("kv", base_size=sizes[0]), g.dim("heads", base_size=sizes[1])
    x = g.input("x", kv, encoding="dense")
    if sizes[1] is not None:
        with pytest.raises(ValueError, match=r"expand copies: heads \(4\) is not a multiple of its source kv's size"):
            g.expand(x, (heads,), "copies", new=())
        return
    g.loss(g.expand(x, (heads,), "copies", new=()))
    with pytest.raises(ValueError, match=r"expand copies: heads \(3\) is not a multiple of its source kv's size"):
        GraphModel(g, None, {}, Shape({"kv": 2, "heads": 3}, {}, {}))


def test_an_expand_into_a_dim_growing_slower_than_its_source_is_refused():
    g = Graph()
    d, fixed = g.dim("d", width=1), g.dim("fixed", base_size=4)
    with pytest.raises(ValueError, match="grows slower than its source d"):
        g.expand(g.input("x", d, encoding="dense"), (fixed,), "copies", new=())


def _pairwise_operands(explicit: bool, mask: bool = False):
    g = Graph()
    d = g.dim("d", base_size=1)
    x = g.input("x", d, encoding="dense")
    bias = g.input("bias", d if explicit else (), encoding="dense")
    if mask:
        bias.layout = ("batch", g.seq, g.seq)
    scores = g.contract(x, x, d, "scores")
    if explicit:
        bias.layout = ("batch", ("input", x.name, 1), d)
        ones = g.offset(g.zero(x), "ones", value=1)
        bias = g.contract(bias, ones, d, "bias_grid")      # bias[batch, query, 0] * 1[batch, key, 0]
    return g, scores, bias


def _pairwise_join(kind: str, explicit: bool, mask: bool = False):
    g, scores, bias = _pairwise_operands(explicit, mask)
    y = (g.lerp(scores, bias, "joined", "weight") if kind == "lerp"
         else getattr(g, kind)(scores, bias, "joined"))
    g.loss(y, Objective("value", "sum", "mean", "mean"))
    return g, y


def test_a_raw_mask_cannot_inherit_roles_from_matching_runtime_shapes():
    with pytest.raises(UnprovedJoinRoles, match="unproved query/key roles"):
        _pairwise_join("add", False, True)


def test_pair_free_join_keeps_ordinary_position_broadcasting():
    g = Graph()
    a, b = (g.input(name, (), encoding="dense") for name in ("a", "b"))
    g.loss(g.add(a, b), Objective("value", "sum", "mean", "mean"))
    model = GraphModel(g, None, {}, Shape({}, {}, {}))
    out, _ = model(None, inputs={"a": torch.tensor([[10., 20.]]), "b": torch.tensor([[3.]])})
    torch.testing.assert_close(out[0], torch.tensor([[13., 23.]]))


def test_key_reduction_restores_pair_free_join_semantics():
    g, scores, bias = _pairwise_operands(False)
    scores.layout = ("batch", g.seq, g.seq)
    summed = g.position_reduce(scores, "sum_keys", axes=(2,), operation="sum")
    g.loss(g.add(summed, bias), Objective("value", "sum", "mean", "mean"))
    model = GraphModel(g, None, {}, Shape({"d": 1}, {}, {}))
    inputs = {"x": torch.tensor([[[1.], [2.]]]), "bias": torch.tensor([[10.]])}
    out, _ = model(None, inputs=inputs)
    torch.testing.assert_close(out[0], torch.tensor([[13., 16.]]))


def _keepdim_key_join(keepdim):
    g, scores, bias = _pairwise_operands(False)
    scores.layout = ("batch", g.seq, g.seq)
    summed = g.position_reduce(scores, "sum_keys", axes=(2,), operation="sum", keepdim=keepdim)
    return g.add(summed, bias, "joined")


def _attended_join(transpose):
    g, scores, bias = _pairwise_operands(False)
    if transpose:
        scores = g.reshape(scores, (), "transposed", order=(0, 2, 1))
    v = g.input("v", (), encoding="dense")
    out = g.attend(g.softmax(scores, "probs"), v, "attended")
    return g.add(out, bias, "joined")


def _raw_grid_join(grid):
    g = Graph()
    a, b = (g.input(name, (), encoding="dense") for name in ("a", "b"))
    if grid:
        a.layout = ("batch", g.seq, g.seq)
    return g.add(a, b, "joined")


def _regrouped_pair_join(regroup):
    g, scores, bias = _pairwise_operands(False)
    if regroup:
        merged = g.reshape(scores, (), "merged")
        merged.producer.attrs.update(physical_shape=("batch", "infer"), source_batch_axis=0)
        return g.add(merged, bias, "joined")
    return g.add(scores, scores, "joined")


@pytest.mark.parametrize("join", [_keepdim_key_join, _attended_join, _raw_grid_join, _regrouped_pair_join])
def test_unremoved_keys_and_unclassified_grids_cannot_take_the_pair_free_path(join):
    with pytest.raises(UnprovedJoinRoles, match="query/key roles"):
        join(True)
    join(False)


def _topk_query_join(singleton):
    g, scores, _ = _pairwise_operands(False)
    selector = g.slice(scores, (), "selector", position_index=(1, slice(0, 1))) if singleton else scores
    return g.keymask(scores, "topk", "topk", selector=selector, count=1)


def test_topk_selector_cannot_broadcast_its_queries():
    with pytest.raises(UnprovedJoinExtents, match="unproved extent equality"):
        _topk_query_join(True)
    _topk_query_join(False)


def test_a_declared_batchless_residual_shares_its_streams_position_extent():
    g = Graph()
    x = g.input("x", (), encoding="dense")
    b = g.input("b", (), encoding="dense")
    b.layout = (("input", x.name, 1),)
    y = g.residual(g.stream(x, "s", depth=Mono()), b, "y", scale=Mono())
    g.loss(y, Objective("value", "sum", "mean", "mean"))
    model = GraphModel(g, None, {}, Shape({}, {}, {"s": 1}))
    out, _ = model(None, inputs={"x": torch.zeros(2, 3), "b": torch.arange(3.)})
    torch.testing.assert_close(out[0], torch.arange(3.).expand(2, 3))


def test_a_failed_join_does_not_register_an_op_or_discard_a_declared_parameter():
    g, scores, bias = _pairwise_operands(False)
    initial = g.lerp(bias, bias, "initial", "declared").producer
    g.lerp(bias, bias, "tied", "declared")
    declared = initial.param
    before = tuple(g.ops), dict(g.tensors), dict(g.params)
    for name in ("declared", "new"):
        with pytest.raises(UnprovedJoinRoles, match="query/key roles"):
            g.lerp(scores, bias, "refused", name)
        assert before == (tuple(g.ops), g.tensors, g.params)
        assert declared.init_use is initial and declared.tied


def _transposed_join(singleton: bool):
    g, scores, bias = _pairwise_operands(False)
    p = g.reshape(scores, (), "transposed", order=(0, 2, 1))
    other = g.slice(p, (), "one", position_index=(2, slice(0, 1))) if singleton else bias
    return g.add(p, other, "joined")


def test_a_transpose_does_not_hide_a_key_axis_or_permit_a_singleton_broadcast():
    with pytest.raises(UnprovedJoinRoles, match="query/key roles"):
        _transposed_join(False)
    with pytest.raises(ValueError, match="incompatible declared axes"):
        _transposed_join(True)


def _selected_key_join(left, right):
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d", base_size=1)
    x = g.input("x", d, encoding="dense")
    scores = g.contract(x, x, d, "scores")
    a = g.slice(scores, (), "left", position_index=(2, left))
    b = g.slice(scores, (), "right", position_index=(2, right))
    return g.add(a, b, "joined")


@pytest.mark.parametrize("left, right, clean", [
    ([0], [0, 1], [1]), (slice(0, 1), slice(0, 2), slice(None, 1)),
    (slice(None, None, 2), slice(1, None, 2), slice(0, None, 2)),
])
def test_two_selections_of_one_key_axis_must_declare_equal_extents(left, right, clean):
    with pytest.raises(UnprovedJoinExtents, match="unproved extent equality"):
        _selected_key_join(left, right)
    _selected_key_join(left, clean)


def test_a_positionwise_feature_concat_checks_keys_without_an_elementwise_flag():
    g = Graph()
    f, d = g.dim("f", base_size=1), g.dim("d", base_size=1)
    a = g.input("a", (f, d), encoding="dense")
    b = g.input("b", f, encoding="dense")
    scores = g.contract(a, a, d, "scores")
    with pytest.raises(UnprovedJoinRoles, match="query/key roles"):
        g.concat([scores, b], (g.dim("joined", base_size=2),), "joined")


@pytest.mark.parametrize("kind", ["add", "mul", "lerp"])
def test_a_pointwise_join_requires_an_explicit_key_axis(kind):
    with pytest.raises(UnprovedJoinRoles, match="query/key roles"):
        _pairwise_join(kind, explicit=False)
    _pairwise_join(kind, explicit=True)


def test_an_explicit_per_query_bias_is_read_across_keys_not_as_keys():
    g, y = _pairwise_join("add", explicit=True)
    derive_for(g, ADAM)
    model = GraphModel(g, None, {}, Shape({"d": 1}, {}, {}))
    b = torch.tensor([[[10.], [20.]]])
    out, _ = model(None, inputs={"x": torch.zeros_like(b), "bias": b})
    torch.testing.assert_close(out[0], b.expand(1, 2, 2))
    # A caller cannot supply a per-query array directly to this pairwise join.
    with pytest.raises(UnsupportedMeasurementError, match="incompatible key layouts"):
        model.execute(y.producer, [out[0], b.squeeze(-1)], 0)
    with pytest.raises(UnsupportedMeasurementError, match="incompatible key layouts"):
        model.execute(y.producer, [out[0], b], 0)


def _residual_layout(stream_from: str, branch_from: str, batchless: bool = False):
    """A stream of ``stream_from`` (scores keeping their key axis, x, an attention's output, or the scores permuted),
    written by a linear map of ``branch_from`` (the stream, the stream permuted, the scores permuted, one query of
    cross-attention scores, of distinct query and key inputs, or of the permuted scores, or one of those)."""
    g = Graph()
    f, d = g.dim("f"), g.dim("d", width=1)
    x = g.input("x", f, encoding="dense")
    copies = g.expand(x, (f, d), "copies", new=(1,))
    scores = g.contract(copies, copies, d, "scores")
    attended = g.attend(g.softmax(scores, "probs"), g.linear(x, f, "V"), "attended")
    permuted = g.reshape(scores, scores.dims, "perm_scores", order=(0, 2, 1, 3))
    sources = {"scores": scores, "x": x, "attended": attended, "permuted scores": permuted}
    if branch_from == "query of cross scores":
        keys = g.expand(g.input("x_keys", f, encoding="dense"), (f, d), "keys", new=(1,))
        sources[branch_from] = g.slice(g.contract(copies, keys, d, "cross"), (f,), "query", position_index=(1, 0))
    if branch_from == "query of permuted scores":
        sources[branch_from] = g.slice(permuted, (f,), "query", position_index=(1, 0))
    if branch_from == "pair of scores":     # a second selection, of no (batch, queries, keys) layout
        query = g.slice(scores, (f,), "query", position_index=(1, 0))
        sources[branch_from] = g.slice(query, (f,), "pair", position_index=(1, 0))
    if branch_from == "query of a key of scores":     # one key picked (the key axis consumed), then a query
        key = g.slice(scores, (f,), "key", position_index=(2, 0))
        sources[branch_from] = g.slice(key, (f,), "pair", position_index=(1, 0))
    if branch_from == "query of probabilities":
        sources[branch_from] = g.slice(g.softmax(scores, "p"), (f,), "row", position_index=(1, 0))
    s = g.stream(sources[stream_from], "s", depth=Mono.of(depth=1))
    sources |= {"stream": s} | ({"permuted": g.reshape(s, s.dims, "perm", order=(0, 2, 1, 3))}
                                if branch_from == "permuted" else {})
    branch = g.linear(sources[branch_from], f, "W_b")
    if batchless:
        branch.layout = (g.seq, f)
    return g, g.residual(s, branch, "res", scale=Mono())


@pytest.mark.parametrize("stream_from, branch_from, fits", [
    ("scores", "stream", True), ("x", "stream", True), ("scores", "permuted", False), ("x", "permuted scores", False),
    ("x", "query of permuted scores", True), ("x", "pair of scores", True), ("x", "query of a key of scores", True),
    ("x", "scores", False), ("scores", "x", False), ("x", "query of probabilities", False),
    ("attended", "scores", False), ("x", "query of cross scores", False)])
def test_a_residual_requires_compatible_positional_axes(stream_from, branch_from, fits):
    if fits:
        _residual_layout(stream_from, branch_from)
    else:
        with pytest.raises(UnprovedJoinRoles, match="query/key roles"):
            _residual_layout(stream_from, branch_from)


def _transposed_cross_residual(pick: int, index=0, *, shared_extent: bool = True):
    g = Graph()
    d = g.dim("d", base_size=1)
    q = g.input("q", d, encoding="dense")
    k = g.input("k", d, encoding="dense")
    x = g.input("x", (), encoding="dense")
    if shared_extent:
        x.layout = ("batch", ("input", q.name, 1))
    scores = g.reshape(g.contract(q, k, d, "scores"), (), "transposed", order=(0, 2, 1))
    branch = g.slice(scores, (), "row", position_index=(pick, index))
    y = g.residual(g.stream(x, "s", depth=Mono()), branch, "y", scale=Mono())
    g.loss(y, Objective("value", "sum", "mean", "mean"))
    model = GraphModel(g, None, {}, Shape({"d": 1}, {}, {"s": 1}))
    values = {"q": torch.tensor([[[1.], [2.]]]), "k": torch.tensor([[[3.], [5.]]]), "x": torch.tensor([[10., 20.]])}
    return model(None, inputs=values)[0][0]


def test_cross_score_pick_must_leave_queries_not_keys_for_a_query_stream():
    # Both slices have equal storage rank and extent. Only picking a key leaves queries.
    with pytest.raises(UnprovedJoinRoles, match="query/key roles"):
        _transposed_cross_residual(2)
    with pytest.raises(UnsupportedSelector, match="unsupported position selector"):
        _transposed_cross_residual(2, torch.tensor(0))
    with pytest.raises(UnprovedJoinExtents, match="unproved extent equality"):
        _transposed_cross_residual(1, shared_extent=False)
    torch.testing.assert_close(_transposed_cross_residual(1), torch.tensor([[13., 26.]]))


def test_chained_key_slices_keep_the_key_axis():
    """A slice of the keys keeps the key axis of scores laid out (batch, queries, keys): forty in a row read it in one
    walk each (`laid_out_pairwise` follows `Primitive.pairwise_key_inputs`, not the gated `key_inputs`)."""
    g = Graph()
    f, d = g.dim("f"), g.dim("d", width=1)
    copies = g.expand(g.input("x", f, encoding="dense"), (f, d), "copies", new=(1,))
    t = g.contract(copies, copies, d, "scores")
    for k in range(40):
        t = g.slice(t, t.dims, f"keys{k}", position_index=(2, slice(0, None)))
    assert key_axis(t) is True


def _residual_run(branch_shape: tuple[int, ...], stream_shape: tuple[int, ...] = (2, 2, 2, 5),
                  stream_from: str = "scores", branch_from: str = "stream", *,
                  primitive_only: bool = False, batchless: bool = False):
    g, y = _residual_layout(stream_from, branch_from, batchless)
    g.freeze(*g.params)
    model = GraphModel(g, None, {}, Shape({"f": 5, "d": 1}, {"width": 1, "depth": 1}, {"s": 1}))
    xs = [torch.zeros(stream_shape), torch.ones(branch_shape)]
    if primitive_only:
        return of(y.producer).run(y.producer, xs, None, model.ctx)
    return model.execute(y.producer, xs, 0)


def test_a_residual_write_aligns_axis_by_axis():
    """The join rejects replication; the residual's own write check also refuses to enlarge its stream."""
    assert torch.broadcast_shapes((2, 2, 2, 5), (2, 2, 5)) == (2, 2, 2, 5)
    for stream_from in ("scores", "permuted scores"):
        for branch in ((2, 2, 5), (2, 2, 1, 5)):
            with pytest.raises(UnsupportedMeasurementError, match="incompatible key layouts"):
                _residual_run(branch, stream_from=stream_from)
        torch.testing.assert_close(_residual_run((2, 2, 2, 5), stream_from=stream_from), torch.ones(2, 2, 2, 5))
    with pytest.raises(UnsupportedMeasurementError, match="incompatible key layouts"):
        _residual_run((2, 2, 5), primitive_only=True)
    torch.testing.assert_close(_residual_run((2, 2, 2, 5), primitive_only=True), torch.ones(2, 2, 2, 5))
    for branch in ((2, 2, 2, 5), (2, 3, 5)):
        with pytest.raises(UnsupportedMeasurementError, match="is not laid out as its stream"):
            _residual_run(branch, (2, 2, 5), "x", primitive_only=True)
    for stream_from in ("x", "attended"):
        assert key_axis(_residual_layout(stream_from, "stream")[1].producer.inputs[0]) is False
        torch.testing.assert_close(_residual_run((3, 5), (2, 3, 5), stream_from, batchless=True), torch.ones(2, 3, 5))


def test_a_readout_of_scores_is_live():
    """A linear readout of scores with a bias over its classes (a distogram head) keeps their key axis (`key_axis`),
    and the loss reads its classes, not the keys: the bias gets a gradient (`onset.gradient_free` none)."""
    g = Graph()
    f, d = g.dim("f"), g.dim("d", width=1)
    copies = g.expand(g.input("x", f, encoding="dense"), (f, d), "copies", new=(1,))
    readout = g.bias(g.linear(g.contract(copies, copies, d, "scores"), g.dim("bins"), "W"), "b", zero_init=False)
    g.loss(readout, CROSS_ENTROPY)
    assert key_axis(readout) is True and not onset.gradient_free(g)
