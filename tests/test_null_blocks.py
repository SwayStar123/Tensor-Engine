"""Pooled gradient rows leave out the blocks the derivation calls null (`onset.null_blocks`), each checked to measure as
a float64 cancellation (`validate._cancellations`), on the hyper-residual stack graph and on the traced mHC module."""
import pytest
import torch

from tensor_engine import ADAM, onset, validate
from tensor_engine.frontend import trace
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.solve import derive_for
from tensor_engine.validate import NULL_RESIDUE

from tests.test_mhc_depth import _FusedMHC

BASE = {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}
DEPTHS = (1, 2, 4)      # of a base depth of 2 blocks


def _graph_measure(**kwargs):
    graph = conformance_graph(random_biases=True, eps=1e-6)
    return validate.measure(graph, ADAM, "depth", DEPTHS, BASE, {"stream": 2}, batch=2, seq=4, seeds=2,
                            init_independent_of=(), **kwargs)


def _left_out(flags, rows, depths) -> set:
    """The (quantity, name, block) the derivation calls null among the measured ``rows`` at ``depths``."""
    return {(*key, b) for key, null in flags.items() if key in rows
            for L in depths for b in range(L) if null[min(b, len(null) - 1)]}


def test_the_graph_executor_leaves_out_exactly_the_derived_null_blocks_and_they_measure_zero():
    d, _, data, executed = _graph_measure()
    flags = onset.null_blocks(d.graph, onset.zero_init_params(d))
    assert set(flags) == {("param", "W_pre"), ("param", "S_pre")} and all(null == (True, False) for null in flags.values())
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
    assert ("param", next(p for p in d.graph.params if p.endswith("alpha_pre"))) in flags
    assert set(executed.nulls) == _left_out(flags, data[2], (2, 4, 8)) and executed.nulls
    assert all(residue <= NULL_RESIDUE for residue in executed.nulls.values()), executed.nulls
