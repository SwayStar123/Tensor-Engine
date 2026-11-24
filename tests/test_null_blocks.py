"""Pooled gradient rows leave out the blocks the derivation calls null (`onset.null_blocks`), each checked to measure as
a float64 cancellation (`validate._cancellations`), on the hyper-residual stack graph and on the traced mHC module."""
from collections import Counter

import pytest
import torch

from tensor_engine import ADAM, onset, validate
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.frontend import trace
from tensor_engine.parameterization import parameterize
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


def _left_out(flags, rows, depths) -> set:
    """The (quantity, name, block) `validate._live_blocks` leaves out of the measured ``rows`` at ``depths``."""
    left: dict = {}
    for key in flags.keys() & set(rows):
        for L in depths:
            validate._live_blocks(key, dict.fromkeys(range(L), 1.0), flags, left)
    return set(left)


def test_the_graph_executor_leaves_out_exactly_the_derived_null_blocks_and_they_measure_zero():
    d, _, data, executed = _graph_measure()
    flags = onset.null_blocks(d.graph, onset.zero_init_params(d))
    assert set(executed.nulls) == _left_out(flags, data[1], (2, 4, 8)) and executed.nulls
    assert all(residue <= NULL_RESIDUE for residue in executed.nulls.values()), executed.nulls


def test_a_live_block_called_null_fails(monkeypatch):
    """Block 1 of W_pre (live) planted as null, block 0 (a real cancellation) as live: its float64 reading fires."""
    monkeypatch.setattr(validate, "null_blocks", lambda graph, zero: {("param", "W_pre"): (False, True)})
    with pytest.raises(ValueError, match=r"measure live.*'param', 'W_pre', 1\)"):
        _graph_measure()


def test_the_module_executor_leaves_out_exactly_the_derived_null_blocks_and_they_measure_zero():
    torch.manual_seed(0)
    traced = trace(lambda **kw: _FusedMHC(**kw), lambda m: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"},
                   axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    data, executed = validate._module_measure(
        lambda **kw: _FusedMHC(**kw), lambda m: (torch.randint(0, 64, (2, 8)),), traced, d, rules, ADAM, "depth",
        (2, 4, 8), base_lr=1e-3, base_eps=validate.BASE_EPS, base_betas=validate.DEFAULT_BETAS, seeds=2, steps=1,
        device="cpu", stack_sizes={"depth": 2})
    flags = onset.null_blocks(d.graph, onset.zero_init_params(d))
    assert set(executed.nulls) == _left_out(flags, data[2], (2, 4, 8)) and executed.nulls
    assert all(residue <= NULL_RESIDUE for residue in executed.nulls.values()), executed.nulls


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
    a parameter's stored layers, a tensor's recorded layers."""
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
            counts.setdefault(("param", key.rsplit("__", 1)[0]), set()).add(
                sum(k.rsplit("__", 1)[0] == key.rsplit("__", 1)[0] for k in model.params))
    return d, counts


@pytest.mark.parametrize("axis, ratios", [("depth", DEPTHS), ("width", (1, 2, 4))])
def test_the_graph_executor_reads_varying_exactly_the_rows_whose_executed_copies_vary(axis, ratios):
    """`Executed.varying` along each axis: the rows whose copies a model stores or records change across the ratios
    (along depth the block rows; along width none), less those read at their earliest layer only (one copy)."""
    d, counts = _graph_copies(axis, ratios)
    *_, data, executed = validate.measure(d.graph, ADAM, axis, ratios, BASE, {"stream": 2}, batch=2, seq=4, seeds=2,
                                          derivation=d)
    earliest = validate.earliest_layer(d.graph)
    expected = {key for key in data[ratios[0]] if len(counts[key]) > 1
                and not (key[0] in ("grad", "param") and key[1] in earliest)}
    assert executed.varying == expected and (bool(expected) == (axis == "depth")), executed.varying ^ expected


@pytest.mark.parametrize("axis", ["depth", "width"])
def test_the_module_executor_reads_varying_exactly_the_parameters_whose_copies_vary(axis):
    """On the traced mHC module: a parameter row is read varying exactly when its torch copies per build change across
    the ratios (the blocks along depth; none along width); along width no row is."""
    traced = trace(lambda **kw: _FusedMHC(**kw), lambda m: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"},
                   axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    ratios = (2, 4, 8) if axis == "depth" else (1, 2, 4)
    data, executed = validate._module_measure(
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
