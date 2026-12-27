"""Pooled gradient rows leave out the blocks the derivation calls null (`onset.null_blocks`), each checked to measure as
a float64 cancellation (`validate._cancellations`), on the hyper-residual stack graph and on the traced mHC module."""
import math
from collections import Counter
from contextlib import contextmanager

import pytest
import torch

from tensor_engine import ADAM, onset, rule_memo, validate
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.frontend import trace
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.provenance import memoized, zero_set
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import NULL_RESIDUE

from tests.mhc_depth_cases import _FusedMHC

BASE = {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}
DEPTHS = (1, 2, 4)      # of a base depth of 2 blocks


@contextmanager
def memo(d):
    """The memo scopes `derive_for` opens, around the readings of ``d`` that `measure` repeats at every build (each
    otherwise recomputed, the float64 rerun's included)."""
    with memoized(zero_set(d)), rule_memo.scope():
        yield


def _conformance_graph():
    return conformance_graph(random_biases=True, eps=1e-6)


@pytest.fixture(scope="module")
def graph_derivation():
    """What `validate.measure` derives for the conformance graph at these counts, shared: the tests only read it."""
    graph = validate.at_measurement(_conformance_graph(), BASE, {"stream": 2}, batch=2, seq=4)
    return derive_for(graph, ADAM, init_independent_of=())


def _graph_measure(derivation):
    with memo(derivation):
        return validate.measure(_conformance_graph(), ADAM, "depth", DEPTHS, BASE, {"stream": 2}, batch=2, seq=4,
                                seeds=2, derivation=derivation)


def _spied(monkeypatch) -> dict:
    """Per pooled row, every block -> mean square map the executor hands `validate._live_blocks`, in call order."""
    calls, real = {}, validate._live_blocks

    def spy(key, by_block, flags, residues):
        calls.setdefault(key, []).append(dict(by_block))
        return real(key, by_block, flags, residues)

    monkeypatch.setattr(validate, "_live_blocks", spy)
    return calls


def _assert_pooled_live(d, data, ratios, calls, nulls, slices=frozenset()):
    """Each pooled value equals the mean of the blocks the derivation calls live (`onset.null_blocks`, the last flag
    standing for every later block), read off the recorded per-block values; the left-out blocks are the null check's.
    The calls run ratio by ratio, seed by seed; the float64 rerun's follow and are not read."""
    flags, left, differs = onset.null_blocks(d.graph, onset.zero_init_params(d)), set(), False
    for key, null in flags.items():
        recorded = iter(calls[key])
        for ratio in ratios:
            for value in data[ratio][key]:
                by_block = next(recorded)
                dead = {b for b in by_block if null[min(b, len(null) - 1)]}
                live = [v for b, v in by_block.items() if b not in dead]
                assert value == pytest.approx(sum(live) / len(live), rel=1e-12), (key, ratio, by_block)
                if dead and value != pytest.approx(sum(by_block.values()) / len(by_block)):
                    differs = True
                left |= {(*key, b) for b in dead}
    assert set(nulls.residues) == left | slices and differs, (set(nulls.residues) ^ (left | slices), differs)


def test_the_graph_executor_pools_exactly_the_derived_live_blocks_and_the_null_ones_measure_zero(monkeypatch,
                                                                                                graph_derivation):
    calls = _spied(monkeypatch)
    d, _, data, executed = _graph_measure(graph_derivation)
    _assert_pooled_live(d, data, DEPTHS, calls, executed.nulls)
    assert executed.nulls.seeds == (0,), executed.nulls       # the float64 rerun: the first seed
    assert all(residue <= NULL_RESIDUE for residue in executed.nulls.residues.values()), executed.nulls


def test_a_non_finite_block_is_rejected_before_pooling():
    """A NaN in a block called null raises, not pooled or read as a zero residue under a finite live scale."""
    with pytest.raises(UnsupportedMeasurementError, match="non-finite block"):
        validate._live_blocks(("param", "W"), {0: math.nan, 1: 1.0}, {("param", "W"): (True, False)}, {})


def test_a_live_block_called_null_fails(monkeypatch, graph_derivation):
    """Block 1 of W_pre (live) planted as null, block 0 (a real cancellation) as live: its float64 reading fires."""
    monkeypatch.setattr(validate, "null_blocks", lambda graph, zero: {("param", "W_pre"): (False, True)})
    with pytest.raises(ValueError, match=r"measure live.*'param', 'W_pre', 1\)"):
        _graph_measure(graph_derivation)


def _idx(_model):
    return (torch.randint(0, 64, (2, 8)),)


@pytest.fixture(scope="module")
def mhc():
    """The traced mHC module with its derivation and rules; the tests only read them."""
    torch.manual_seed(0)
    traced = trace(lambda **kw: _FusedMHC(**kw), _idx, None, {"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    return traced, d, parameterize(d, ADAM)


def _module_measure(mhc, axis: str, ratios):
    traced, d, rules = mhc
    torch.manual_seed(0)
    with memo(d):
        return validate._module_measure(
            lambda **kw: _FusedMHC(**kw), _idx, traced, d, rules, ADAM, axis, ratios, base_lr=1e-3,
            base_eps=validate.BASE_EPS, base_betas=validate.DEFAULT_BETAS, seeds=2, steps=1, device="cpu",
            stack_sizes={"depth": 2})


def _module_run(mhc):
    return mhc[1], _module_measure(mhc, "depth", (2, 4, 8))


def test_the_module_executor_pools_exactly_the_derived_live_blocks_and_the_null_ones_measure_zero(monkeypatch, mhc):
    calls, pooled, pooled_changes, real = _spied(monkeypatch), [], [], validate._change_rms

    def spy(key, changes, flags):
        found = real(key, changes, flags)
        pooled.append((key, len(changes), found))
        pooled_changes.append((key, list(changes), found))
        return found
    monkeypatch.setattr(validate, "_change_rms", spy)
    d, (data, executed, *_) = _module_run(mhc)
    # the gate chain's change rows pool the later blocks only (the live blocks' RMS), and the row slice they rest on
    # cancels at block 0 on the training backward
    changed = onset.null_changes(d.graph, lambda _: True, onset.zero_init_params(d)).flags
    slices = {(*key, b) for key, null in changed.items() if key[0] == "grad" for b in range(2) if null[min(b, 1)]}
    assert slices and {key for key, n, (_, count) in pooled if count < n} == {k for k in changed if k[0] == "delta"}
    for key, changes, (value, count) in pooled_changes:
        if key in changed:
            live = [float(x.double().pow(2).mean()) for b, x in enumerate(changes) if not changed[key][min(b, 1)]]
            assert count == len(live) and value == pytest.approx(math.sqrt(sum(live) / len(live)), rel=1e-6)
    _assert_pooled_live(d, data, (2, 4, 8), calls, executed.nulls, slices)
    assert executed.nulls.seeds == (0,), executed.nulls
    assert all(residue <= NULL_RESIDUE for residue in executed.nulls.residues.values()), executed.nulls


def _every_slice(stepper, positions, changed_null, residues):
    return frozenset(key[1] for key in changed_null if key[0] == "grad")


def test_a_row_slice_without_a_training_gradient_leaves_its_rows_unchecked_not_pooled(monkeypatch, mhc):
    """No recorded slice gradient (forced): the change rows resting on it are unchecked with why, none pooled."""
    monkeypatch.setattr(validate, "_slices_unrecorded", _every_slice)
    d, (data, _, unchecked, *_) = _module_run(mhc)
    rows = {k for k in onset.null_changes(d.graph, lambda _: True, onset.zero_init_params(d)).flags if k[0] == "delta"}
    assert rows and all("records no training gradient" in unchecked[k] for k in rows)
    assert not any(k in by_key for by_key in data.values() for k in rows)


def test_an_unrecorded_slice_unchecks_only_the_rows_resting_on_it():
    """A row whose null blocks rest on whole-parameter cancellations alone keeps them when another row's slice is
    unrecorded."""
    flags = {("delta", "on_slice"): (True, False), ("grad", "s"): (True, False), ("delta", "on_params"): (True, False)}
    unchecked = {}
    kept = validate._without_slices(flags, {"on_slice": frozenset({"s"}), "on_params": frozenset()}, frozenset({"s"}),
                                    "forced", unchecked)
    assert kept == {("delta", "on_params"): (True, False)} and set(unchecked) == {("delta", "on_slice")}


def test_a_row_slice_gradient_missing_after_an_earlier_pass_read_it_raises(monkeypatch, mhc):
    """Null blocks left out at one pass and not at a later one would mix in one row: it raises instead (forced)."""
    real, passes = validate._slices_unrecorded, []

    def once(*args):
        passes.append(None)
        return (real if len(passes) == 1 else _every_slice)(*args)
    monkeypatch.setattr(validate, "_slices_unrecorded", once)
    with pytest.raises(ValueError, match="recorded at an earlier pass"):
        _module_run(mhc)


def test_a_float32_omission_the_float64_rerun_does_not_check_refuses(monkeypatch, mhc):
    """The float32 run leaves null blocks out; its float64 rerun loses their slice's gradient (forced in the rerun
    alone), so it records no cancellation of them: the omission refuses, not accepted unchecked."""
    real = validate._slices_unrecorded
    monkeypatch.setattr(validate, "_slices_unrecorded", lambda *args: (
        _every_slice if torch.get_default_dtype() == torch.float64 else real)(*args))
    with pytest.raises(UnsupportedMeasurementError, match="float64 rerun records no cancellation"):
        _module_run(mhc)


def test_a_pooled_row_with_one_nonzero_seed_at_a_ratio_has_no_jackknife_slope(monkeypatch, graph_derivation):
    """A row pooling a varying block count (W_pre along depth) reads the seeds' mean square, jackknifed: one nonzero
    seed at a ratio leaves the jackknife without it a zero mean, so it refuses (forced: real seeds are never 0)."""
    real = validate.measure

    def zeroed(*args, **kwargs):
        d, rules, data, executed = real(*args, **kwargs)
        first = next(iter(data))
        assert ("param", "W_pre") in executed.varying
        data[first]["param", "W_pre"] = (0.0, *data[first]["param", "W_pre"][1:])
        return d, rules, data, executed

    monkeypatch.setattr(validate, "measure", zeroed)
    with pytest.raises(UnsupportedMeasurementError, match="param W_pre: one seed alone is nonzero at a ratio"):
        with memo(graph_derivation):
            validate.conformance(_conformance_graph(), ADAM, "depth", DEPTHS, BASE, {"stream": 2}, batch=2, seq=4,
                                 seeds=2, derivation=graph_derivation)


@pytest.fixture(scope="module")
def copies_derivation():
    return derive_for(_conformance_graph(), ADAM, init_independent_of=())


def _graph_copies(d, axis: str, ratios) -> dict:
    """Per row, the copies a `GraphModel` of the hyper-residual graph stores or records at each ratio along ``axis``:
    a parameter's stored layers (its gradient's and displacement's), a tensor's recorded layers, a parameter's own
    change's its uses' recorded layers."""
    rules, counts = parameterize(d, ADAM), {}
    for ratio in ratios:
        shape = Shape(BASE, validate._ratios(axis, ratio), {"stream": 2})
        model = GraphModel(d.graph, d, rules, shape)
        _, rec = model(None, record=True, inputs=validate._inputs(d.graph, shape, 2, 4))
        for name, xs in rec.items():
            for quantity in ("forward", "grad", "delta"):
                counts.setdefault((quantity, name), set()).add(len(xs))
        for key in model.params:
            name = key.rsplit("__", 1)[0]
            for quantity in ("param", "update"):
                counts.setdefault((quantity, name), set()).add(sum(k.rsplit("__", 1)[0] == name for k in model.params))
            counts.setdefault(("own", name), set()).add(sum(len(rec[op.output.name])
                                                            for op in validate.param_uses(d.graph, name)))
    return counts


@pytest.mark.parametrize("axis, ratios", [("depth", DEPTHS), ("width", (1, 2, 4))])
def test_the_graph_executor_reads_varying_exactly_the_rows_whose_executed_copies_vary(axis, ratios,
                                                                                     copies_derivation):
    """`Executed.varying` along each axis: the rows whose copies a model stores or records change across the ratios
    (along depth the block rows; along width none), less those read at their earliest layer only (one copy) and the
    damped rows (each its limiting unit's, `validate.limiting_unit`: no pool of copies)."""
    d, counts = copies_derivation, _graph_copies(copies_derivation, axis, ratios)
    with memo(d):
        *_, data, executed = validate.measure(d.graph, ADAM, axis, ratios, BASE, {"stream": 2}, batch=2, seq=4,
                                              seeds=2, derivation=d)
    earliest = executed.earliest
    expected = {key for key in data[ratios[0]] if key[0] != "damped" and len(counts[key]) > 1
                and not (key[0] in ("grad", "param", "update") and key[1] in earliest)}
    assert executed.varying == expected and (bool(expected) == (axis == "depth")), executed.varying ^ expected


@pytest.mark.parametrize("axis", ["depth", "width"])
def test_the_module_executor_reads_varying_exactly_the_parameters_whose_copies_vary(axis, mhc):
    """On the traced mHC module: a parameter row is read varying exactly when its torch copies per build change across
    the ratios (the blocks along depth; none along width); along width no row is."""
    traced = mhc[0]
    ratios = (2, 4, 8) if axis == "depth" else (1, 2, 4)
    data, executed, *_ = _module_measure(mhc, axis, ratios)
    copies = {}
    for ratio in ratios:
        sizes = {"width": 32, "depth": 2, axis: round({"width": 32, "depth": 1}[axis] * ratio)}
        per_name = Counter(traced.engine_name(name) for name, _ in _FusedMHC(**sizes).named_parameters())
        for name, count in per_name.items():
            copies.setdefault(name, set()).add(count)
    expected = {("param", name) for name, found in copies.items() if len(found) > 1} & set(data[ratios[0]])
    assert {key for key in executed.varying if key[0] == "param"} == expected
    assert bool(executed.varying) == bool(expected) == (axis == "depth")


def _everywhere(_):
    return True


def test_a_gate_whose_rows_the_loss_ignores_at_copies_changes_by_propagation_alone_there():
    """The read gate's and the mixing's parameters get no gradient in the first block of copies, so they take no step
    there: their change rows leave that block out (`onset.null_changes`); from distinct streams nothing is null, and
    tying them over depth (every block's gradient steps them) or a whole-matrix step leaves nothing null either."""
    names = {"W_pre", "S_pre", "A", "W_res", "S_res", "B", "read"}
    flags = onset.null_changes(conformance_graph(streams=4), _everywhere).flags
    assert {name for _, name in flags} == names and set(flags.values()) == {(True, False)}
    assert not onset.null_changes(conformance_graph(streams=4, copied=False), _everywhere).flags
    tied = conformance_graph(streams=4)
    tied.tie_depth("W_pre", "S_pre", "W_res", "S_res")
    assert not onset.null_changes(tied, _everywhere).flags


def _sliced_gate(variant: str | None = None):
    """The hyper-residual conformance graph with its read and write gates two halves of one projection's rows (mHC's
    fused coefficient projection). ``variant``: "overlapped", the branch also reads every row of it (live); "gain", a
    learned gain feeds the projection (live through the write gate's rows); "tied", a bias on the projection's rows
    before the slices is tied over depth (every block's gradient steps it); "cross", a second stream of copies whose
    read gate is the first's (as a decoder reads an encoder)."""
    from fractions import Fraction
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    from tensor_engine.objectives import CROSS_ENTROPY
    g = Graph()
    vocab, d, n, rows = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=4), g.dim("rows", base_size=8)
    X = g.stream(g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,)), "stream",
                 depth=Mono.of(depth=1))
    xh = g.norm(X, "xh", gain=False)
    proj = g.linear(g.gain(xh, "g", (d,)) if variant == "gain" else xh, rows, "W")
    if variant == "tied":
        proj = g.bias(proj, "b_rows")
    A = g.act(g.slice(proj, (n,), "pre", select={0: (Fraction(0), Fraction(1, 2))}), "sigmoid", name="A")
    C = g.act(g.slice(proj, (n,), "post", select={0: (Fraction(1, 2), Fraction(1))}), "sigmoid", name="C")
    B = g.sinkhorn(g.linear(xh, (n, n), "W_res"), n, n, "B")
    h = g.norm(g.mix(A, X, n, "read"), "ln")
    if variant == "overlapped":
        h = g.add(h, g.linear(proj, d, "all_rows"), "both")
    X = g.hyper_residual(X, B, C, g.linear(h, d, "W_down"), "res")
    if variant == "cross":
        start = g.linear(g.norm(g.mix(C, X, n, "enc_out"), "enc_ln"), d, "bridge")
        Y = g.stream(g.expand(start, (n, d), "dec_copies", new=(0,)), "dec", depth=Mono.of(depth=1))
        yh = g.norm(Y, "yh", gain=False)
        Cd = g.act(g.linear(yh, (n,), "W_dpost"), "sigmoid", name="Cd")
        Bd = g.sinkhorn(g.linear(yh, (n, n), "W_dres"), n, n, "Bd")
        X = g.hyper_residual(Y, Bd, Cd, g.linear(g.norm(g.mix(A, Y, n, "cross"), "lnd"), d, "W_ddown"), "dres")
        C = Cd
    g.loss(g.linear(g.norm(g.mix(C, X, n, "collapse"), "ln_f"), vocab, "head"), CROSS_ENTROPY)
    if variant == "tied":
        g.tie_depth("b_rows")
    return g


def test_negative_control_rows_another_live_reader_overlaps_are_not_null():
    """The gate's rows alone are ignored at the copies: null, and only where its optimizer moves no zero-gradient row.
    Not null: a live reader of every row overlapping them; a tensor the gate's change reaches beside a live parameter's
    own step (the read's norm gain); a live gain feeding the projection (its step reaches the rows through their input);
    a depth-tied bias on the projection's rows before the slices (every block's gradient steps it)."""
    assert {("delta", "pre"), ("grad", "pre"), ("delta", "read")} <= set(onset.null_changes(_sliced_gate(),
                                                                                            _everywhere).flags)
    assert ("delta", "ln") not in onset.null_changes(_sliced_gate(), _everywhere).flags
    assert ("delta", "pre") not in onset.null_changes(_sliced_gate(), lambda p: p != "W").flags
    for variant in ("overlapped", "gain", "tied"):
        assert ("delta", "pre") not in onset.null_changes(_sliced_gate(variant), _everywhere).flags, variant
    # a second stream reading the first's gate reads it at the first's last block, not at its own block 0
    cross = onset.null_changes(_sliced_gate("cross"), _everywhere).flags
    assert ("delta", "pre") in cross and ("delta", "cross") not in cross


def test_the_replicas_first_attention_gate_chain_reads_its_later_blocks_only():
    """DeepSeek-V4.1's enc.0.attn read gate (todo O21): block 0's streams are copies, so its pre rows of hc.fn take no
    step there; the gate use's change row reads block 1 alone."""
    from experiments.models.frontier import REPLICAS
    from tests.coverage_replica import _example_of
    replica = REPLICAS["deepseek_v41"]
    # check=False: the graph-equals-model check of this same trace is `coverage_replica.derived`'s
    graph = trace(replica.build, _example_of("deepseek_v41"), None, {"idx": "BT"}, axes=replica.trace_axes,
                  check=False).graph
    flags = onset.null_changes(graph, _everywhere).flags
    assert {name for kind, name in flags if kind == "delta"} == {"getitem_2", "mul", "enc.0.attn.hc.base_pre",
                                                                  "sigmoid", "add_1", "mix"}
    assert {name for kind, name in flags if kind == "grad"} == {"getitem_2"} and set(flags.values()) == {(True, False)}
