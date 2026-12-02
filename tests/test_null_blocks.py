"""Pooled gradient rows leave out the blocks the derivation calls null (`onset.null_blocks`), each checked to measure as
a float64 cancellation (`validate._cancellations`), on the hyper-residual stack graph and on the traced mHC module."""
import math
from collections import Counter

import pytest
import torch

from tensor_engine import ADAM, onset, validate
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.frontend import trace
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives.base import ANY
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import NULL_RESIDUE

from tests.test_mhc_depth import _FusedMHC

BASE = {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}
DEPTHS = (1, 2, 4)      # of a base depth of 2 blocks


def _graph_measure(**kwargs):
    graph = conformance_graph(random_biases=True, eps=1e-6)
    return validate.measure(graph, ADAM, "depth", DEPTHS, BASE, {"stream": 2}, batch=2, seq=4, seeds=2,
                            init_independent_of=(), **kwargs)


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


def test_the_graph_executor_pools_exactly_the_derived_live_blocks_and_the_null_ones_measure_zero(monkeypatch):
    calls = _spied(monkeypatch)
    d, _, data, executed = _graph_measure()
    _assert_pooled_live(d, data, DEPTHS, calls, executed.nulls)
    assert executed.nulls.seeds == (0,), executed.nulls       # the float64 rerun: the first seed
    assert all(residue <= NULL_RESIDUE for residue in executed.nulls.residues.values()), executed.nulls


def test_a_non_finite_block_is_rejected_before_pooling():
    """A NaN in a block called null raises, not pooled or read as a zero residue under a finite live scale."""
    with pytest.raises(UnsupportedMeasurementError, match="non-finite block"):
        validate._live_blocks(("param", "W"), {0: math.nan, 1: 1.0}, {("param", "W"): (True, False)}, {})


def test_a_live_block_called_null_fails(monkeypatch):
    """Block 1 of W_pre (live) planted as null, block 0 (a real cancellation) as live: its float64 reading fires."""
    monkeypatch.setattr(validate, "null_blocks", lambda graph, zero: {("param", "W_pre"): (False, True)})
    with pytest.raises(ValueError, match=r"measure live.*'param', 'W_pre', 1\)"):
        _graph_measure()


def _module_run():
    torch.manual_seed(0)
    traced = trace(lambda **kw: _FusedMHC(**kw), lambda m: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"},
                   axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    return d, validate._module_measure(
        lambda **kw: _FusedMHC(**kw), lambda m: (torch.randint(0, 64, (2, 8)),), traced, d, parameterize(d, ADAM),
        ADAM, "depth", (2, 4, 8), base_lr=1e-3, base_eps=validate.BASE_EPS, base_betas=validate.DEFAULT_BETAS,
        seeds=2, steps=1, device="cpu", stack_sizes={"depth": 2})


def test_the_module_executor_pools_exactly_the_derived_live_blocks_and_the_null_ones_measure_zero(monkeypatch):
    calls, pooled, pooled_changes, real = _spied(monkeypatch), [], [], validate._change_rms

    def spy(key, changes, flags):
        found = real(key, changes, flags)
        pooled.append((key, len(changes), found))
        pooled_changes.append((key, list(changes), found))
        return found
    monkeypatch.setattr(validate, "_change_rms", spy)
    d, (data, executed, *_) = _module_run()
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


def _every_slice(recorded):
    return frozenset(recorded)


def test_a_row_slice_without_a_training_gradient_leaves_its_rows_unchecked_not_pooled(monkeypatch):
    """No recorded slice gradient (forced): the change rows resting on it are unchecked with why, none pooled."""
    monkeypatch.setattr(validate, "_slices_unrecorded", _every_slice)
    d, (data, _, unchecked, *_) = _module_run()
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


def test_a_slice_no_kept_row_rests_on_is_dropped_and_left_unchecked(monkeypatch):
    """A row resting on slices s1 and s2, s1 unrecorded: the row and both slices are dropped, so s2 is neither read
    nor checked to cancel (no float64 rerun is forced for zero omissions); a slice a kept row rests on stays."""
    flags = {("delta", "both"): (True, False), ("grad", "s1"): (True, False), ("grad", "s2"): (True, False),
             ("delta", "own"): (True, False), ("grad", "s3"): (True, False)}
    rests = {"both": frozenset({"s1", "s2"}), "own": frozenset({"s3"})}
    grads = {"s1": [None, None], "s2": [torch.zeros(3), torch.ones(3)], "s3": [torch.zeros(3), torch.ones(3)]}

    def recorded(stepper, name, *position):
        xs = [torch.zeros(3, requires_grad=True) for _ in grads[name]]
        for x, g in zip(xs, grads[name]):
            x.grad = g
        return xs
    monkeypatch.setattr(validate, "_recorded_values", recorded)
    read, residues, unchecked = set(), {}, {}
    kept = validate._read_slices(None, dict.fromkeys(grads, ()), flags, rests, read, residues, unchecked)
    assert kept == {("delta", "own"): (True, False), ("grad", "s3"): (True, False)}
    assert read == {"s3"} and set(residues) == {("grad", "s3", 0)} and set(unchecked) == {("delta", "both")}


def test_a_slice_only_unmeasured_rows_rest_on_is_dropped_before_any_pass():
    """Change rows the run does not measure (unobservable, or no recorded position) keep no slice alive: their slice
    is never read nor checked to cancel; an unrecorded slice unchecks the measured rows resting on it."""
    null = (True, False)
    flags = {("delta", "hidden"): null, ("grad", "s1"): null, ("delta", "unplaced"): null, ("grad", "s4"): null,
             ("delta", "seen"): null, ("grad", "s2"): null, ("delta", "lost"): null, ("grad", "s3"): null,
             ("delta", "masked"): null, ("grad", "s5"): null}
    rests = {"hidden": frozenset({"s1"}), "unplaced": frozenset({"s4"}), "seen": frozenset({"s2"}),
             "lost": frozenset({"s3"}), "masked": frozenset({"s5"})}
    positions = dict.fromkeys(["hidden", "seen", "lost", "masked", "s1", "s2", "s4", "s5"], ())
    unchecked = {}
    kept = validate._measured_changes(flags, rests, positions, {("delta", "hidden"), ("grad", "s5")}, unchecked)
    assert kept == {("delta", "seen"): null, ("grad", "s2"): null}
    assert set(unchecked) == {("delta", "lost"), ("delta", "masked")}


def test_a_row_slice_gradient_missing_after_an_earlier_pass_read_it_raises(monkeypatch):
    """Null blocks left out at one pass and not at a later one would mix in one row: it raises instead (forced)."""
    real, passes = validate._slices_unrecorded, []

    def once(*args):
        passes.append(None)
        return (real if len(passes) == 1 else _every_slice)(*args)
    monkeypatch.setattr(validate, "_slices_unrecorded", once)
    with pytest.raises(ValueError, match="recorded at an earlier pass"):
        _module_run()


def test_a_float32_omission_the_float64_rerun_does_not_check_refuses(monkeypatch):
    """The float32 run leaves null blocks out; its float64 rerun loses their slice's gradient (forced in the rerun
    alone), so it records no cancellation of them: the omission refuses, not accepted unchecked."""
    real = validate._slices_unrecorded
    monkeypatch.setattr(validate, "_slices_unrecorded", lambda *args: (
        _every_slice if torch.get_default_dtype() == torch.float64 else real)(*args))
    with pytest.raises(UnsupportedMeasurementError, match="float64 rerun records no cancellation"):
        _module_run()


def test_a_pooled_row_with_one_nonzero_seed_at_a_ratio_has_no_jackknife_slope(monkeypatch):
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
        validate.conformance(conformance_graph(random_biases=True, eps=1e-6), ADAM, "depth", DEPTHS, BASE,
                             {"stream": 2}, batch=2, seq=4, seeds=2, init_independent_of=())


def _graph_copies(axis: str, ratios) -> dict:
    """Per row, the copies a `GraphModel` of the hyper-residual graph stores or records at each ratio along ``axis``:
    a parameter's stored layers (its gradient's and displacement's), a tensor's recorded layers, a parameter's own
    change's its uses' recorded layers."""
    graph = conformance_graph(random_biases=True, eps=1e-6)
    d = derive_for(graph, ADAM, init_independent_of=())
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
    return d, counts


@pytest.mark.parametrize("axis, ratios", [("depth", DEPTHS), ("width", (1, 2, 4))])
def test_the_graph_executor_reads_varying_exactly_the_rows_whose_executed_copies_vary(axis, ratios):
    """`Executed.varying` along each axis: the rows whose copies a model stores or records change across the ratios
    (along depth the block rows; along width none), less those read at their earliest layer only (one copy) and the
    damped rows (each its limiting unit's, `validate.limiting_unit`: no pool of copies)."""
    d, counts = _graph_copies(axis, ratios)
    *_, data, executed = validate.measure(d.graph, ADAM, axis, ratios, BASE, {"stream": 2}, batch=2, seq=4, seeds=2,
                                          derivation=d)
    earliest = executed.earliest
    expected = {key for key in data[ratios[0]] if key[0] != "damped" and len(counts[key]) > 1
                and not (key[0] in ("grad", "param", "update") and key[1] in earliest)}
    assert executed.varying == expected and (bool(expected) == (axis == "depth")), executed.varying ^ expected


@pytest.mark.parametrize("axis", ["depth", "width"])
def test_the_module_executor_reads_varying_exactly_the_parameters_whose_copies_vary(axis):
    """On the traced mHC module: a parameter row is read varying exactly when its torch copies per build change across
    the ratios (the blocks along depth; none along width); along width no row is."""
    traced = trace(lambda **kw: _FusedMHC(**kw), lambda m: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"},
                   axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    ratios = (2, 4, 8) if axis == "depth" else (1, 2, 4)
    data, executed, *_ = validate._module_measure(
        lambda **kw: _FusedMHC(**kw), lambda m: (torch.randint(0, 64, (2, 8)),), traced, d, parameterize(d, ADAM), ADAM,
        axis, ratios, base_lr=1e-3, base_eps=validate.BASE_EPS, base_betas=validate.DEFAULT_BETAS, seeds=2, steps=1,
        device="cpu", stack_sizes={"depth": 2})
    copies = {}
    for ratio in ratios:
        sizes = {"width": 32, "depth": 2, axis: round({"width": 32, "depth": 1}[axis] * ratio)}
        per_name = Counter(traced.engine_name(name) for name, _ in _FusedMHC(**sizes).named_parameters())
        for name, count in per_name.items():
            copies.setdefault(name, set()).add(count)
    expected = {("param", name) for name, found in copies.items() if len(found) > 1} & set(data[ratios[0]])
    assert {key for key in executed.varying if key[0] == "param"} == expected
    assert bool(executed.varying) == bool(expected) == (axis == "depth")


def test_coord_check_axes_reads_varying_exactly_the_modules_whose_block_count_varies():
    """`coord_check_axes.varying_copies`: a stacked module whose block count follows the depth ratio varies, a module
    outside the stack does not."""
    from experiments import coord_check_axes as c
    records = [{"ratio": r, "seed": s, "stacks": ["down"],
                "delta": {"head": 1.0, **{f"down.{i}.attn": 1.0 for i in range(r)}}} for r in (1, 2, 4) for s in (0, 1)]
    counts = {name: {sum(c.canonical(n, ["down"]) == name for n in record["delta"]) for record in records}
              for name in {c.canonical(n, ["down"]) for record in records for n in record["delta"]}}
    assert c.varying_copies(records, "delta") == {name for name, found in counts.items() if len(found) > 1} \
        == {"down.*.attn"}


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
    read gate is the first's (as a decoder reads an encoder); "cross_slice", the second stream's read gate a third of
    the first's projection rows, sliced inside its own block."""
    from fractions import Fraction
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    from tensor_engine.objectives import CROSS_ENTROPY
    g = Graph()
    parts = 3 if variant == "cross_slice" else 2
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=4)
    rows = g.dim("rows", base_size=4 * parts)
    X = g.stream(g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,)), "stream",
                 depth=Mono.of(depth=1))
    xh = g.norm(X, "xh", gain=False)
    proj = g.linear(g.gain(xh, "g", (d,)) if variant == "gain" else xh, rows, "W")
    if variant == "tied":
        proj = g.bias(proj, "b_rows")
    A = g.act(g.slice(proj, (n,), "pre", select={0: (Fraction(0), Fraction(1, parts))}), "sigmoid", name="A")
    C = g.act(g.slice(proj, (n,), "post", select={0: (Fraction(1, parts), Fraction(2, parts))}), "sigmoid", name="C")
    B = g.sinkhorn(g.linear(xh, (n, n), "W_res"), n, n, "B")
    h = g.norm(g.mix(A, X, n, "read"), "ln")
    if variant == "overlapped":
        h = g.add(h, g.linear(proj, d, "all_rows"), "both")
    X = g.hyper_residual(X, B, C, g.linear(h, d, "W_down"), "res")
    if variant in ("cross", "cross_slice"):
        start = g.linear(g.norm(g.mix(C, X, n, "enc_out"), "enc_ln"), d, "bridge")
        Y = g.stream(g.expand(start, (n, d), "dec_copies", new=(0,)), "dec", depth=Mono.of(depth=1))
        if variant == "cross_slice":
            A = g.act(g.slice(proj, (n,), "dpre", select={0: (Fraction(2, 3), Fraction(1))}), "sigmoid", name="Ad")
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


def test_negative_control_a_slice_of_another_streams_projection_is_not_null():
    """The second stream's read gate slices rows of the first stream's projection inside its own block: its gradient
    cancels at the second stream's block 0, but the rows are the first stream's last block's, stepped by the second
    stream's later blocks, so the slice and the rows reading it are live there (executed: those rows get a gradient);
    the first stream's own slices stay null."""
    graph = _sliced_gate("cross_slice")
    assert ANY in onset._block_invariances(graph, ())[0].kinds["dpre"]     # the slice's gradient cancels there
    found = onset.null_changes(graph, _everywhere)
    assert ("delta", "pre") in found.flags and found.rests["pre"] == {"pre"}
    assert not {key for key in found.flags if key[1] in ("dpre", "Ad", "cross")}, found.flags
    d = derive_for(graph, ADAM, init_independent_of=())
    shape = Shape({"vocab": 64, "d": 32, "n": 4, "rows": 12}, validate._ratios("depth", 1), {"stream": 2, "dec": 2})
    model = GraphModel(d.graph, d, parameterize(d, ADAM), shape)
    torch.manual_seed(0)
    logits, _ = model(None, inputs=validate._inputs(d.graph, shape, 2, 4))
    validate.mean_loss(d.graph, logits, torch.randint(0, 64, (2, 4)), 2).backward()
    # the third of W's rows the second stream's slice reads: every one of its blocks reads the first stream's last
    # block's copy (live), none an earlier block's
    grad = model.params[GraphModel.key("W", 1)].grad
    assert grad[8:].abs().max() > 1e-3 * grad.abs().max(), grad[8:]
    assert not model.params[GraphModel.key("W", 0)].grad[8:].any()


def test_the_replicas_first_attention_gate_chain_reads_its_later_blocks_only():
    """DeepSeek-V4.1's enc.0.attn read gate (todo O21): block 0's streams are copies, so its pre rows of hc.fn take no
    step there; the gate use's change row reads block 1 alone."""
    from experiments.models.frontier import REPLICAS
    from tests.coverage_replica import _example
    replica = REPLICAS["deepseek_v41"]
    graph = trace(replica.build, _example, None, {"idx": "BT"}, axes=replica.trace_axes).graph
    flags = onset.null_changes(graph, _everywhere).flags
    assert {name for kind, name in flags if kind == "delta"} == {"getitem_2", "mul", "enc.0.attn.hc.base_pre",
                                                                  "sigmoid", "add_1", "mix"}
    assert {name for kind, name in flags if kind == "grad"} == {"getitem_2"} and set(flags.values()) == {(True, False)}
