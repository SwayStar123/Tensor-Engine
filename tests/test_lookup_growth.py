"""A one-hot (column lookup) input whose dim grows with width: the engine's rules for it (`claims.LINEAR_LOOKUP`).

An embedding reads one weight column per token, so its rules do not depend on how large the vocabulary is: the init,
the learning rate, eps and the stability of a growing-vocabulary graph equal those of the same graph with a fixed
vocabulary, for every optimizer, and the executed network agrees (`validate.conformance`, measured in torch at several
widths). Before the fix a growing one-hot dim gave the embedding init n^-1/2 (the dense reading of a sum over V terms
of an O(1) input), which the executed lookup (one column, init std 1) contradicts: its forward scale vanished like
n^-1/2.
"""
from dataclasses import replace

import pytest
import torch

from tensor_engine import Law, Mono, derive_for, parameterize
from tensor_engine.calculus import ADAM, MUON, SGD
from tensor_engine.geometry import HYPERP
from tensor_engine.param_geometry import fixed_fan_in, param_geometry
from tensor_engine.validate import conformance, expected_quantities, measured

from tensor_engine.model_zoo.models import lookup_mlp

n, ONE = Mono.of(width=1), Mono()
BASE = {"vocab": 64, "hidden": 32, "out": 32, "ctx": 16}
# the embedding's per-step learning rate and eps, by optimizer (exponents in the width n): SGD moves the selected column
# by lr * (its gradient entry n^-1), Adam by lr, Muon's unit column has entries n^-1/2
EMBED = {"sgd": (n, None), "adam": (ONE, Mono.of(width=-1)), "muon": (Mono.of(width="1/2"), Mono.of(width="-1/2"))}


def _rules(graph, opt):
    d = derive_for(graph, opt)
    assert d.issues == []
    return d, parameterize(d, opt)


@pytest.mark.parametrize("opt", [SGD, ADAM, MUON], ids=lambda o: o.name)
def test_growing_one_hot_dim_derives_like_a_fixed_one(opt):
    """The whole parameterization (every parameter's multiplier, init std, lr, eps, weight decay) and every tensor's
    forward / change scale are those of the fixed vocabulary; the embedding's init is Theta(1), not n^-1/2. Only Muon's
    capture certificates differ: a growing vocabulary is not a fixed dictionary frame."""
    d_fixed, fixed = _rules(lookup_mlp(vocab_grows=False), opt)
    d_grows, grows = _rules(lookup_mlp(vocab_grows=True), opt)
    assert {k: replace(r, capture=None) for k, r in grows.items()} == {k: replace(r, capture=None) for k, r in fixed.items()}
    if opt is MUON:
        assert {r.capture.law for r in fixed.values()} == {Law.FRAME}
        assert {r.capture.law for r in grows.values()} == {Law.UNKNOWN}
    else:
        assert grows == fixed
    assert d_grows.forward == d_fixed.forward and d_grows.delta == d_fixed.delta
    lr, eps = EMBED[opt.name]
    assert grows["embed"].init_std == ONE and grows["embed"].lr == lr and grows["embed"].eps == eps
    assert d_grows.forward["embed"] == d_grows.delta["embed"] == ONE


@pytest.mark.parametrize("opt", [SGD, ADAM, MUON], ids=lambda o: o.name)
def test_growing_position_table_and_tied_head(opt):
    """A zero-init position-index table over a growing dim reads as one entry too (no n^-1/2 anywhere); a tied head
    makes the matrix a dense use as well, but the lookup's own init is still Theta(1)."""
    d, positions = _rules(lookup_mlp(positions=True), opt)
    _, plain = _rules(lookup_mlp(), opt)
    assert positions["embed"] == plain["embed"] and positions["pos_embed"].init_std is None
    assert positions["pos_embed"].lr == plain["embed"].lr
    assert d.forward["pos_embed"] == d.delta["pos_embed"] == ONE
    d, tied = _rules(lookup_mlp(tied=True), opt)
    assert tied["embed"].init_std == ONE and d.forward["embed"] == ONE


def test_lookup_only_geometry_reads_one_column():
    """A matrix all of whose uses are column lookups has fan-in 1 as an operator whatever the one-hot dim: HyperP keeps
    it off the sphere like a fixed-vocabulary embedding; a tied (also dense) use makes it an ordinary matrix."""
    for grows in (True, False):
        geo = param_geometry(lookup_mlp(vocab_grows=grows, positions=True))
        for name in ("embed", "pos_embed"):
            assert geo[name].lookup_only and geo[name].read_fan_in == ONE and fixed_fan_in(geo[name])
            assert geo[name].fan_in == (n if grows or name == "pos_embed" else ONE)
        graph = lookup_mlp(vocab_grows=grows)
        assert HYPERP.manifold_for(graph.params["embed"], param_geometry(graph)["embed"]) is None
        assert HYPERP.transform_for(graph.params["embed"], param_geometry(graph)["embed"]) == ADAM.transform
    tied = param_geometry(lookup_mlp(tied=True))["embed"]
    assert tied.input_norm == "ℓ1" and not tied.lookup_only and tied.read_fan_in == n
    assert not param_geometry(lookup_mlp())["W_h"].lookup_only


def _off(checks, tol, expected=()):
    return [str(c) for c in checks if c.exceeds(tol) and (c.quantity, c.name) not in expected]


@pytest.mark.parametrize("opt", [SGD, ADAM, MUON], ids=lambda o: o.name)
def test_executed_lookup_matches_the_derivation_as_vocab_grows(opt):
    """Conformance along width with a vocabulary growing like it (float32 torch, 2 x 4 positions): every forward / grad /
    delta slope within 0.15 of the engine's, the embedding's output and its change per step included. The one
    exception is the lookup matrix's own gradient RMS: the engine gives the entry scale on the selected column; the
    measurement is the RMS over the whole stored matrix, whose density is (positions / V), so it reads V^-1/2 lower
    (a convention of the quantity, asserted here, not a deviation)."""
    torch.set_num_threads(1)
    checks = conformance(lookup_mlp(positions=True), opt, "width", ratios=(1, 2, 4, 8, 16), base=BASE, batch=2, seq=4,
                         seeds=3)
    assert measured(checks) == expected_quantities(lookup_mlp(positions=True))
    by = {(c.quantity, c.name): c for c in checks}
    assert ("forward", "embed") in by and ("delta", "embed") in by and ("delta", "pos_embed") in by
    for name in ("embed", "pos_embed"):
        assert by[("param", name)].error == pytest.approx(-0.5, abs=0.1)
    assert _off(checks, 0.15, expected={("param", "embed"), ("param", "pos_embed")}) == []


def test_conformance_sees_the_dense_reading(monkeypatch):
    """The check can fire: reading the lookup as a dense sum over its fan-in (the old rule) puts the embedding's forward
    scale n^-1/2 off the engine's, in the executed network."""
    from tensor_engine.primitives import linear
    torch.set_num_threads(1)
    monkeypatch.setattr(linear, "_selects", lambda op: False)
    checks = conformance(lookup_mlp(), ADAM, "width", ratios=(1, 2, 4, 8, 16), base=BASE, batch=2, seq=4, seeds=3)
    assert measured(checks) == expected_quantities(lookup_mlp())
    by = {(c.quantity, c.name): c for c in checks}
    assert by[("forward", "embed")].error < -0.4


def test_the_lookup_encodings_are_one_list():
    """The geometry (torch-free) and the executor name the same inputs as column lookups."""
    from tensor_engine.graph import INPUT_ENCODINGS
    from tensor_engine.param_geometry import LOOKUP_ENCODINGS
    from tensor_engine.torch_ops import ENCODINGS
    assert set(ENCODINGS) == set(INPUT_ENCODINGS)
    assert {name for name, encoding in ENCODINGS.items() if encoding.selects} == set(LOOKUP_ENCODINGS)
