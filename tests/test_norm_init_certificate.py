"""The init attainment certificate of a floored divisor's output side (P402 work item 3:
`primitives.base.floor_certificate` from the row floors of `measurable.Rows`): certified where the init law gives the
floor, the scoped statement kept everywhere else and for training always. Executed parts: GraphModel, float64, SEEDS
seeds."""
import math

import pytest
import torch

from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import ADAM, derive_for, measurable, parameterize, verification
from tensor_engine.assumptions import NORMALIZED_RESIDUAL_ENERGY, Decision, floor_attained
from tensor_engine.exponents import ONE, Mono
from tensor_engine.graph import Graph, Reduction
from tensor_engine.primitives import of
from tensor_engine.primitives.base import floor_certificate
from tensor_engine.validate import _model_and_inputs

from tests import bands
from tests.test_norm_eps_dominance import (P402_EPS, SEEDS, WIDTHS, _base_sizes, _derived, _diagnostic, _norm,
                                           _passes, _release_gdn, _scaled_mlp, _slope_failures)

EVERY, SOME = measurable.EVERY, measurable.SOME
VOCAB, WIDTH = 64, 32


def _dims(g: Graph):
    return g.dim("vocab", base_size=VOCAB), g.dim("d", base_size=WIDTH, width=1)


def _block(g: Graph, x, hidden, k: int, **out):
    """A pre-norm block's write: norm -> W_in -> relu -> W_out (``out``: W_out's options)."""
    h = g.act(g.linear(g.norm(x, f"norm{k}", eps=P402_EPS), hidden, f"in{k}"), "relu", name=f"h{k}")
    return g.linear(h, x.dims, f"out{k}", **out)


def _stream(writes: int = 2, **last) -> Graph:
    """tokens -> embed -> ``writes`` pre-norm blocks added at a fixed depth -> norm_f -> unembed (``last``: the last
    block's W_out options)."""
    g = Graph()
    vocab, n = _dims(g)
    hidden = g.dim("hidden", base_size=2 * WIDTH, width=1)
    x = g.linear(g.input("tokens", vocab), n, "embed")
    for k in range(writes):
        x = g.add(x, _block(g, x, hidden, k, **(last if k == writes - 1 else {})), f"x{k + 1}")
    g.loss(g.linear(g.norm(x, "norm_f", eps=P402_EPS), vocab, "unembed"), CROSS_ENTROPY)
    return g


def _read(build) -> Graph:
    """tokens -> embed -> ``build(g, x, vocab, n)`` -> norm "ln" -> unembed."""
    g = Graph()
    vocab, n = _dims(g)
    x = build(g, g.linear(g.input("tokens", vocab), n, "embed"), vocab, n)
    g.loss(g.linear(g.norm(x, "ln", eps=P402_EPS), vocab, "unembed"), CROSS_ENTROPY)
    return g


def _level(d, name: str) -> str | None:
    """The certified level of op ``name``'s output side, read off its decision; None: its init statement is stated.
    Exactly one of the two holds, and the training statement is stated either way."""
    init = floor_attained("output", name)
    reasons = [part for decided in d.decided if decided.name == init.name and decided.outcome is Decision.DERIVED
               for part in decided.reason.split("; ") if part.startswith(f"{name}: ")]
    assert init.remainder in d.stated and len(reasons) == (init not in d.stated) and len(reasons) <= 1
    if not reasons:
        return None
    (level,) = [level for level in (EVERY, SOME) if reasons[0].startswith(f"{name}: {level} of ")]
    assert reasons[0] == f"{name}: {floor_certificate(_norm(d, name), d, 'output')}"
    return level


def _levels(graph: Graph) -> dict:
    d = derive_for(graph, ADAM)
    floored = [op for op in d.graph.ops if of(op).eps_moment(op, [ONE] * len(op.inputs), [None] * len(op.inputs))]
    return {op.output.name: _level(d, op.output.name) for op in floored}


def _moments(d, names, ratio: float, seed: int, weights=None) -> dict:
    """Each row's second moment of the tensors ``names`` in one forward pass of the shipped model at width ``ratio``
    (``weights``: stored parameters replaced, per unit of their multiplier)."""
    model, inputs = _model_and_inputs(d.graph, ADAM, _base_sizes(d, 1), {"width": ratio}, batch=4, seq=8, seed=seed,
                                      base_depth={}, data=None, derivation=d, init_independent_of=())
    with torch.no_grad():
        for name, value in (weights or {}).items():
            op = next(op for op in d.graph.ops if op.param is not None and op.param.name == name)
            model.params[model._key(op, 0)].copy_(value(model.params[model._key(op, 0)]) / model.use_multiplier(op))
        _, rec = model(None, record=True, inputs=inputs)
    return {name: rec[name][0].pow(2).mean(-1).flatten() for name in names}


# ----- positive -------------------------------------------------------------------------------------------------------

def test_stream_norms_behind_fresh_writes_are_certified_every_row_at_init_and_stated_in_training():
    """Each norm reads the looked-up stream plus fresh writes: the init statement of its output side is derived (every
    row), its training statement and both gradient-side statements stay, in the derivation and on every coefficient;
    with every floored op certified the init name leaves `verification.statuses`."""
    d = derive_for(_stream(), ADAM)
    norms = ("norm0", "norm1", "norm_f")
    assert {name: _level(d, name) for name in norms} == dict.fromkeys(norms, EVERY)
    for name in norms:
        gradient = floor_attained("gradient", name)
        assert gradient in d.stated and gradient.remainder in d.stated
    output, gradient = floor_attained("output", "norm_f"), floor_attained("gradient", "norm_f")
    assert not any(output.name in (s.name for s in found) for found in d.param_stated.values())
    rules = parameterize(d, ADAM)
    statuses = verification.statuses(d, rules, ())
    assert statuses and all(statuses[name] for name in rules)
    for found in (v for by in statuses.values() for v in by.values()):
        assert output.name not in found.stated
        assert {output.remainder.name, gradient.name, gradient.remainder.name} <= set(found.stated)


def test_executed_rows_keep_the_looked_up_rows_moment_within_the_derived_failure_bound():
    """Through l fresh writes a row keeps M_l >= M_0 (1 - delta)^l unless some cos^2(x, b) > delta, of probability
    at most l / (d delta) (E cos^2 <= 1 / d, `measurable.Rows.fresh`): at delta = 1/2, the share of rows with
    M_l < M_0 / 4^(l/2) is at most 2 l / d at every width."""
    d = derive_for(_stream(), ADAM)
    for ratio in WIDTHS:
        runs = [_moments(d, ("embed", "x1", "x2"), ratio, seed) for seed in range(SEEDS)]
        for writes, name in ((1, "x1"), (2, "x2")):
            below = torch.cat([run[name] < run["embed"] * 0.5 ** writes for run in runs]).double().mean().item()
            assert below <= 2 * writes / (WIDTH * ratio), (ratio, name, below)


def test_control_a_is_certified_with_every_row_below_eps_while_the_diagnostic_refutes():
    """P402's control A (a looked-up row times 1e-4: moment ~1e-8 << eps at order 0): the row floor is relative to
    E m, never to eps, so the certificate holds where `validate.norm_eps_dominance` refutes at every width, and the
    measured slopes are the derived ones."""
    d = derive_for(_scaled_mlp(ONE, 1e-4), ADAM)
    op = _norm(d, "norm")
    assert _level(d, "norm") == EVERY
    for ratio in WIDTHS:
        found = _diagnostic(d, ratio)
        assert found.refuted == ("norm",) and all(r < 1 for r in found.margins["norm"])
    failures = _slope_failures(op, _passes(d, op, batch=4, seq=4), _derived(d, op))
    assert not failures, failures
    assert "onset" not in floor_certificate(op, d, "output")


def test_a_growing_moment_below_its_floor_is_certified_with_its_onset_named():
    """P402's control A'' (a clamped L2 norm over the width, below eps at the base): the rows keep a constant times
    E m at every width, and E m passes eps only at the onset the derivation records, which the reason names."""
    d = derive_for(_scaled_mlp(ONE, 1e-9, kind="l2", clamp=True), ADAM)
    op = _norm(d, "norm")
    assert _level(d, "norm") == EVERY
    assert floor_certificate(op, d, "output").endswith("past the recorded onset (`solve._eps_crossovers`)")
    assert [c for c in d.crossovers[("forward", "norm")] if c.axis == "width" and c.holds == "below"]


def test_a_fresh_map_of_a_dense_data_input_has_no_row_floor():
    """W x of a data row x: its moment follows |x|^2, whose law is the data's, not the init's."""
    g = Graph()
    d_in, (vocab, n) = g.dim("in", base_size=16), _dims(g)
    g.loss(g.linear(g.norm(g.linear(g.input("x", d_in, encoding="dense"), n, "W_in"), "ln", eps=P402_EPS), vocab, "U"),
           CROSS_ENTROPY)
    assert _levels(g) == {"ln": None}


def _direct(kept: bool) -> Graph:
    """tokens -> embed -> x + W x (W square; ``kept``: a module's own tensor, not a draw) -> ln -> unembed."""
    def build(g, x, vocab, n):
        return g.add(x, g.linear(x, n, "W"), "sum")
    g = _read(build)
    if kept:
        g.params["W"].init_law = "rescaled"
    return g


@pytest.mark.parametrize("kept", [False, True], ids=["trained_state", "kept_init"])
def test_a_write_equal_to_minus_the_stream_zeroes_every_row_so_only_a_fresh_draw_is_certified(kept):
    """x + W x: certified for a drawn W, at init only (the training statement stays, `_level`); stated for a kept
    tensor. Executed at W = -I, a state training may reach and a kept tensor may hold: every row's moment is 0."""
    d = derive_for(_direct(kept), ADAM)
    assert _level(d, "ln") == (None if kept else EVERY)
    for seed in range(SEEDS):
        at_init = _moments(d, ("embed", "sum"), 1, seed)
        cancelled = _moments(d, ("sum",), 1, seed, weights={"W": lambda w: -torch.eye(w.shape[0], dtype=w.dtype)})
        assert at_init["sum"].min() > at_init["embed"].min() / 4 and cancelled["sum"].max() < 1e-24


# ----- negative controls and the break-it list ------------------------------------------------------------------------

def test_a_write_through_a_weight_the_stream_already_read_is_not_fresh():
    """The second block's W_out shared with the first's (b1 = W h1, b2 = W h2 may cancel): the norm after the first
    write is certified, the one after the second stated."""
    assert _levels(_stream(shared="out0")) == {"norm0": EVERY, "norm1": EVERY, "norm_f": None}


def test_a_zero_write_leaves_the_carried_row_and_a_zero_row_has_no_floor():
    """x + 0 is x: certified by the carried row. An exactly zero stream start has no floor of its own; the sum is then
    its other term's."""
    assert _levels(_stream(zero_init=True)) == dict.fromkeys(("norm0", "norm1", "norm_f"), EVERY)

    def onto_zero(g, x, vocab, n):
        return g.add(g.linear(g.input("ids", vocab), n, "zero", zero_init=True), x, "sum")
    d = derive_for(_read(onto_zero), ADAM)
    rows, n = measurable.rows(d), d.graph.tensors["sum"].dims
    assert rows.of(d.graph.tensors["zero"], n) is None and rows.of(d.graph.tensors["sum"], n) == EVERY


@pytest.mark.parametrize("write", [
    lambda g, x, vocab, n: g.scale(g.norm(x, "inner", eps=P402_EPS), ONE, "minus", base_factor=-1.0),
    lambda g, x, vocab, n: g.act(g.linear(g.norm(x, "inner", eps=P402_EPS), n, "W"), "relu", name="h"),
], ids=["a_function_of_the_stream", "no_output_projection"])
def test_a_write_no_draw_of_its_own_slices_is_refused(write):
    """A parameter-free function of the stream (-x / rms(x) cancels it at rms 1), or a branch ending in a
    nonlinearity instead of its own draw: no slice flip negates the write entry by entry."""
    levels = _levels(_read(lambda g, x, vocab, n: g.add(x, write(g, x, vocab, n), "sum")))
    assert levels == {"inner": EVERY, "ln": None}


def test_a_broadcast_draw_has_no_row_floor_and_its_executed_share_below_does_not_fall_with_width():
    """One drawn coordinate per token expanded over the width: m is that coordinate's square, so
    P(m < E m / 4) = P(|z| < 1/2) of the Gaussian init law at every width; no rule gives it a floor."""
    def broadcast(g, x, vocab, n):
        one = g.dim("one", base_size=1)
        return g.expand(g.linear(g.input("ids", vocab), one, "coordinate"), (one, n), "copies", new=(1,))
    d = derive_for(_read(lambda g, x, vocab, n: g.reshape(broadcast(g, x, vocab, n), (n,), "flat")), ADAM)
    assert _level(d, "ln") is None
    p = math.erf(0.5 / math.sqrt(2))
    for ratio in WIDTHS:
        model, _ = _model_and_inputs(d.graph, ADAM, _base_sizes(d, 1), {"width": ratio}, batch=1, seq=1, seed=0,
                                     base_depth={}, data=None, derivation=d, init_independent_of=())
        op = _norm(d, "coordinate")
        mean = (model.weight_std(op) * model.factor(op)) ** 2
        below = []
        for seed in range(SEEDS):
            torch.default_generator.manual_seed(seed)
            table = model.initial_params()[model._key(op, 0)].detach() * model.use_multiplier(op) * model.factor(op)
            below.append(table.pow(2).flatten() < mean / 4)
        below = torch.cat(below).double()
        assert abs(below.mean().item() - p) < bands.proportion(below.numel(), p, len(WIDTHS)), (ratio, below.mean())


def test_a_fixed_size_statistic_is_certified_for_a_share_of_rows_only():
    """Rows over a fixed group of a fresh draw's entries do not concentrate: a share of rows, never every row."""
    g = Graph()
    vocab, n = _dims(g)
    heads, head = g.dim("heads", base_size=4, width=1), g.dim("head", base_size=8)
    x = g.norm(g.linear(g.input("tokens", vocab), (heads, head), "embed"), "per_head", over=(head,), eps=P402_EPS)
    g.loss(g.linear(g.norm(g.reshape(x, (n,), "flat"), "ln", eps=P402_EPS), vocab, "unembed"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert _level(d, "per_head") == SOME
    rows, t = measurable.rows(d), d.graph.tensors
    assert rows.of(t["embed"], (heads, head)) == EVERY and rows.of(t["embed"], (head,)) == SOME
    assert rows.of(t["embed"], (heads,)) is None            # not its trailing dims


def test_a_plain_regroup_of_every_feature_passes_the_row_and_a_sub_block_does_not():
    g = Graph()
    vocab, n = _dims(g)
    heads, head = g.dim("heads", base_size=4, width=1), g.dim("head", base_size=8)
    x = g.reshape(g.linear(g.input("tokens", vocab), n, "embed"), (heads, head), "view")
    g.loss(g.linear(g.norm(g.reshape(g.norm(x, "per_head", over=(head,), eps=P402_EPS), (n,), "flat"), "ln",
                           eps=P402_EPS), vocab, "unembed"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    rows, t = measurable.rows(d), d.graph.tensors
    assert rows.of(t["view"], (heads, head)) == EVERY and rows.of(t["view"], (head,)) is None
    assert _level(d, "per_head") is None and _level(d, "ln") is None


def test_a_statistic_that_is_not_an_uncentred_feature_group_is_refused():
    """A centred statistic (LayerNorm) and a grouped one (GroupNorm's groups) are not derived."""
    def read(**norm):
        g = Graph()
        vocab, n = _dims(g)
        x = g.linear(g.input("tokens", vocab), n, "embed")
        over = {"over": Reduction.of(g, (n,), "ln", groups=2)} if norm.pop("grouped", False) else {}
        g.loss(g.linear(g.norm(x, "ln", eps=P402_EPS, **norm, **over), vocab, "unembed"), CROSS_ENTROPY)
        return _levels(g)
    assert read() == {"ln": EVERY} and read(kind="l2") == {"ln": EVERY}
    assert read(kind="layer") == {"ln": None} and read(grouped=True) == {"ln": None}


def test_a_norm_whose_gain_is_not_a_known_constant_passes_no_row_floor():
    """A pretrained gain is one unknown value per coordinate: its norm's output is no multiple of the input row."""
    def pretrained(g, x, vocab, n):
        y = g.norm(x, "inner", eps=P402_EPS)
        g.freeze("inner", pretrained=True)
        return y
    d = derive_for(_read(pretrained), ADAM)
    rows, t = measurable.rows(d), d.graph.tensors
    assert rows.of(t["embed"], t["embed"].dims) == EVERY and rows.of(t["inner"], t["inner"].dims) is None
    assert _level(d, "ln") is None


def test_a_lookup_with_a_padding_row_is_refused():
    """A table with a structurally zero row (`padding_idx`, recorded by the frontend) has rows of moment 0."""
    g = _read(lambda g, x, vocab, n: x)
    next(op for op in g.ops if op.output.name == "embed").attrs["embedding"] = {"padding_idx": 0}
    assert _levels(g) == {"ln": None}


def _residual_stream(depth: Mono, tied: bool = False, normalized: bool = False) -> Graph:
    """tokens -> embed -> a stream of ``depth`` blocks (norm -> W_block, a residual write; ``normalized``: nGPT's
    step, the write renormalised) -> ln -> unembed."""
    g = Graph()
    vocab, n = _dims(g)
    x = g.linear(g.input("tokens", vocab), n, "embed")
    x = g.stream(g.norm(x, "start", gain=False, eps=P402_EPS) if normalized else x, "stream", depth=depth)
    b = g.linear(x if normalized else g.norm(x, "pre", eps=P402_EPS), n, "W_block")
    b = g.norm(b, "branch", gain=False, eps=P402_EPS) if normalized else b
    x = g.residual(x, b, "res", normalized="step" if normalized else None)
    if tied:
        g.tie_depth("W_block")
    g.loss(g.linear(g.norm(x, "ln", eps=P402_EPS), vocab, "unembed"), CROSS_ENTROPY)
    return g


def test_a_stream_is_certified_over_a_fixed_block_count_only_and_not_through_depth_tied_writes():
    """The induction over the blocks adds one failure probability per write: derived at a fixed depth, refused along a
    depth axis; a depth-tied write reads a weight the stream already read."""
    assert _levels(_residual_stream(ONE)) == {"pre": EVERY, "ln": EVERY}
    assert _levels(_residual_stream(Mono.of(depth=1))) == {"pre": None, "ln": None}
    assert _levels(_residual_stream(ONE, tied=True)) == {"pre": None, "ln": None}


@pytest.mark.parametrize("depth,level", [(ONE, EVERY), (Mono.of(depth=1), None)])
def test_a_normalised_residuals_interpolated_row_is_certified_at_a_fixed_depth_only(depth, level):
    """The interpolated row's init certificate feeds downstream norms. Unit-order output needs retained mix energy."""
    d = derive_for(_residual_stream(depth, normalized=True), ADAM)
    res = d.graph.tensors["res"]
    assert measurable.rows(d).of(res, res.dims) == level
    assert _level(d, "start") == EVERY and _level(d, "branch") == _level(d, "ln") == level
    assert NORMALIZED_RESIDUAL_ENERGY in d.stated
    assert floor_attained("output", "res").remainder not in d.stated


def test_the_gradient_side_has_no_certificate():
    d = derive_for(_stream(), ADAM)
    assert all(floor_certificate(op, d, "gradient") is None for op in d.graph.ops)


def test_row_levels_combine_as_conditional_and_as_joint_events():
    assert measurable.weakest(EVERY, SOME, SOME) == SOME and measurable.weakest(EVERY, None) is None
    assert measurable.jointly(EVERY, SOME) == SOME and measurable.jointly(SOME, SOME) is None
    assert measurable.jointly(EVERY, EVERY) == EVERY


# ----- the release Llama (slow: its traces alone take 10-60 s each) ---------------------------------------------------

def _llama(mixers: tuple, axes: dict, **held):
    from experiments.models.llama import Llama
    from tensor_engine.frontend import trace

    def build(**sizes):
        return Llama(vocab=64, seq=8, head_dim=8, mixers=mixers, **held, **sizes)

    def example(model):
        return (torch.randint(0, 64, (2, 8)),)
    return derive_for(trace(build, example, None, {"idx": "BT"}, axes=axes, objective=CROSS_ENTROPY).graph, ADAM)


def _wide(op) -> bool:
    """Whether a norm's statistic is over a growing group (the stream's width, not a head's fixed entries)."""
    return any(extent.size != ONE for extent in op.attrs["over"].extents)


@pytest.mark.slow
@pytest.mark.parametrize("mixers", [("attention",), ("gdn",), ("kda",), ("attention", "gdn")],
                         ids=["dense", "gdn", "kda", "hybrid"])
def test_llama_stream_norms_are_certified_every_row_at_a_fixed_depth(mixers):
    """Traced at a fixed depth (the demos' protocol) the blocks are sums: every stream norm reads the token lookup
    plus fresh output projections, whatever the mixer computes. The per-head norms (fixed groups behind a view, the
    delta mixers' output norm) keep their statement."""
    d = _llama(mixers, {"width": (32, 64)}, depth=2 * len(mixers) if mixers == ("attention",) else len(mixers))
    norms = [op for op in d.graph.ops if op.kind == "norm"]
    writes = [op for op in d.graph.ops if op.kind == "add"]
    assert writes and len([op for op in norms if _wide(op)]) == len(writes) + 1      # one per write, and the first
    for op in norms:
        assert _level(d, op.output.name) == (EVERY if _wide(op) else None), op.output.name


@pytest.mark.slow
def test_llama_stream_norms_stay_stated_along_a_depth_axis():
    """The release sweep traces depth as an axis: the stream is a depth-growing stack, which the certificate refuses."""
    d = _llama(("attention",), {"width": (32, 64), "depth": (1, 2)})
    norms = [op for op in d.graph.ops if op.kind == "norm"]
    assert norms and all(_level(d, op.output.name) is None for op in norms)


@pytest.mark.slow
def test_the_gdn_output_norm_keeps_its_statement():
    """The delta mixer's output norm (fixed group, behind the scan): no every-row floor (a width-free share of
    position-0 heads sits below eps, `test_norm_eps_dominance`'s control C), and no expectation-level certificate
    either: the scan output's scale is not attained in the derivation, which the fourth-moment route would need."""
    d = _release_gdn()
    (op,) = [op for op in d.graph.ops if op.kind == "norm" and op.inputs[0].producer.kind == "delta_rule"]
    scan = op.inputs[0]
    assert _level(d, op.output.name) is None and measurable.rows(d).of(scan, op.attrs["over"].extents) is None
    assert d.attained_forward.get(scan.name) != d.forward[scan.name]
