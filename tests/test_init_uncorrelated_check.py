"""`premise_checks.uncorrelated_coordinates`, `uncorrelated_writes` and `uncorrelated_copy_gradients` check their init
assumptions at the base build: under their nulls (independent sign-symmetric draws at the default models' executed
shapes) each fires at most at its level, they confirm the default models stating them on declared data, a planted
violation through the shipped path refutes exactly its sites, and what they cannot read is unmeasured."""
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, premise_checks, provenance
from tensor_engine.assumptions import UNCORRELATED_COPY_GRADIENTS, Rung
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import of
from tensor_engine.primitives.residual import UNCORRELATED_WRITES
from tensor_engine.provenance import UNCORRELATED_COORDINATES, zero_set
from tensor_engine.formats import BF16
from tensor_engine.precision.accumulation import op_errors
from tensor_engine.premise_checks import (ALTERNATIVE, _copy_sites, param_premises, sum_premises, copy_excess,
                                          excess_bounds, mean_test, uncorrelated_coordinates,
                                          uncorrelated_copy_gradients, uncorrelated_writes)
from tensor_engine.validate import ERROR_RATE, Outcome, ShippedModel
from tests.premise_fixtures import shipped, trial_refuted
from tests.derivation_grid import BASE, STACK

TRIALS = 200
CHECKS = (uncorrelated_coordinates, uncorrelated_writes, uncorrelated_copy_gradients)


def _within_level(refuted: int, trials: int = TRIALS, level: float = ERROR_RATE) -> bool:
    """At most the level, three binomial sds over it."""
    return refuted / trials <= level + 3 * math.sqrt(level * (1 - level) / trials)


def _sites(d, check) -> set[str]:
    """The sites ``check`` reads on derivation ``d``, as the engine states them."""
    if check is uncorrelated_coordinates:
        return {r.op for r in provenance.rotated_reads(d.graph, zero_set(d))}
    if check is uncorrelated_writes:
        return {op.output.name for op in sum_premises(d, UNCORRELATED_WRITES.check)}
    return set(param_premises(d, UNCORRELATED_COPY_GRADIENTS.check))


def _read_sites(d, check) -> set[str]:
    """Of ``_sites``, those ``check`` has something to read at: a copy check's parameters reading a CLT copy sum."""
    if check is uncorrelated_copy_gradients:
        return set().union(*(readers for _, readers in _copy_sites(d).values()))
    return _sites(d, check)


@pytest.fixture(scope="module")
def modern():
    return derive_for(M.deep_transformer(modern=True), ADAM)


@pytest.fixture(scope="module")
def normalized():
    return derive_for(M.deep_transformer(stream="normalized"), ADAM)


def test_each_base_build_part_is_checked_and_its_remainder_stated_beside_it(modern, normalized):
    for stated, check in ((UNCORRELATED_COORDINATES, uncorrelated_coordinates),
                          (UNCORRELATED_WRITES, uncorrelated_writes),
                          (UNCORRELATED_COPY_GRADIENTS, uncorrelated_copy_gradients)):
        assert stated.rung is Rung.CHECKABLE and stated.remainder.rung is Rung.STATED
        assert premise_checks.CHECKS[stated.check] is check
    names = [s.name for s in modern.stated]
    assert names.index(UNCORRELATED_COORDINATES.remainder.name) == names.index(UNCORRELATED_COORDINATES.name) + 1
    assert {UNCORRELATED_COPY_GRADIENTS, UNCORRELATED_COPY_GRADIENTS.remainder} <= set(modern.param_stated["q_norm"])
    # by the sums' precision records
    reported = [e.stated for op in sum_premises(normalized, UNCORRELATED_WRITES.check)
                for e in op_errors(normalized, op, BF16, "nearest") if UNCORRELATED_WRITES in e.stated]
    assert reported and all(s[s.index(UNCORRELATED_WRITES) + 1] == UNCORRELATED_WRITES.remainder for s in reported)


@dataclass(frozen=True)
class Replayed:
    """A model whose executions of every op are i.i.d. standard normal inputs of ``shape``, ``executions`` per seed
    (the default models' layers), ``edit`` applied to each execution's inputs."""
    derivation: object
    shape: tuple
    executions_per_seed: int = 2
    edit: Callable = lambda xs: xs

    def executions(self, ops, seed):
        g = torch.Generator().manual_seed(seed)
        return {op: [(self.edit([torch.randn(self.shape, generator=g, dtype=torch.float64) for _ in op.inputs]),
                      None, None) for _ in range(self.executions_per_seed)] for op in ops}

    def undeclared(self, op):
        return None


def _copied_pairs(xs):
    """Each even coordinate along the last axis copied into the odd one after it."""
    for x in xs:
        x[..., 1::2] = x[..., 0::2]
    return xs


def _aligned_write(xs):
    """The write: the stream plus as much noise."""
    stream, write = xs
    return [stream, stream + write]


@pytest.mark.parametrize("check, derivation, shape, edit", [
    (uncorrelated_coordinates, "modern", (4, 16, 2, 8), _copied_pairs),
    (uncorrelated_writes, "normalized", (4, 16, 16), _aligned_write),
], ids=["coordinates", "writes"])
def test_the_null_fires_at_most_at_the_level(check, derivation, shape, edit, request):
    """Independent standard normal inputs at the default model's executed shapes (q_rope, k_rope: batch 4, 16
    positions, 2 heads of 8; a stream and its write over 16 features; 2 layers): refuted at most at the level; copied
    coordinates, or a write aligned with its stream, refute every trial."""
    d = request.getfixturevalue(derivation)
    seeds = check.__kwdefaults__["seeds"]
    refuted = [trial_refuted(check(Replayed(d, shape), first_seed=seeds * t), _sites(d, check)) for t in range(TRIALS)]
    assert _within_level(sum(refuted))
    planted = [check(Replayed(d, shape, edit=edit), first_seed=seeds * t) for t in range(20)]
    assert all(set(r.refuted) == _sites(d, check) for r in planted)


def _copy_p(rng, common: float) -> float:
    """The copy test's p over 10 seeds of 2 executions, each two copies' gradients over 16 entries, i.i.d. standard
    normal, the second plus ``common`` times the first."""
    seeds = []
    for _ in range(10):
        grams = []
        for _ in range(2):
            g = rng.standard_normal((2, 16))
            g[1] += common * g[0]
            grams.append(g @ g.T)
        seeds.append(grams)
    return mean_test([copy_excess(g) for g in seeds], [excess_bounds(g) for g in seeds], [2 * (ALTERNATIVE - 1)] * 10,
                     2).p_value(ERROR_RATE)


def test_the_copy_null_fires_at_most_at_the_level():
    """Seeds' excesses over uncorrelated copies, i.i.d. Gaussian copies: the two-sided test refutes at most at the
    level; copies sharing a common part as large as their own (correlation 1/2),
    or opposed (-1/2), refute nearly always."""
    rng = np.random.default_rng(0)
    assert _within_level(sum(_copy_p(rng, 0.0) < ERROR_RATE for _ in range(TRIALS)))
    for common in (1.0, -1.0):
        assert sum(_copy_p(rng, common) < ERROR_RATE for _ in range(20)) >= 19


@pytest.mark.parametrize("graph, base, checks", [
    (lambda: M.deep_transformer(modern=True), BASE, (uncorrelated_coordinates, uncorrelated_copy_gradients)),
    (lambda: M.deep_transformer(stream="normalized"), BASE, (uncorrelated_writes, uncorrelated_copy_gradients)),
    (lambda: M.deep_transformer(kv_groups=True), BASE | {"kv_heads": 1}, (uncorrelated_copy_gradients,)),
], ids=["deep_modern", "deep_normalized", "deep_grouped"])
def test_the_default_models_confirm_on_declared_data(graph, base, checks):
    model = shipped(graph(), base, STACK, inputs_are_data=True)
    for check in CHECKS:
        found = check(model)
        sites, read = _sites(model.derivation, check), _read_sites(model.derivation, check)
        assert bool(read) is (check in checks) and set(found.premises) == sites
        assert set(found.margins) == read and found.outcomes == {
            site: Outcome.NOT_REJECTED if site in read else Outcome.UNMEASURED for site in sites}
        assert set(found.unmeasured.values()) <= {"it reads no sum over copies read as a CLT sum at init"}


def _copied_along_two() -> Graph:
    """q, k copied twice along a fixed dim and contracted over it (`tests/test_lineage.py`): the scores' operands read
    their coordinates along ``two`` as uncorrelated, which the copies are not."""
    g = Graph()
    vocab, d, half, two = g.dim("vocab"), g.dim("d", width=1), g.dim("half"), g.dim("two")
    x = g.linear(g.input("tokens", vocab), d, "embed")
    q, k = (g.expand(g.linear(x, half, f"W_{n}"), (half, two), n, new=(1,)) for n in "qk")
    scores = g.contract(q, k, over=(half, two), name="scores")
    g.loss(g.linear(g.attend(g.softmax(scores, "probs"), g.linear(x, d, "W_v"), "attn"), vocab, "head"))
    return g


def copied_coordinates() -> tuple:
    """(the coordinates check's reading of copied coordinates, the planted sites)."""
    model = shipped(_copied_along_two(), {"vocab": 32, "d": 16, "half": 8, "two": 2}, {}, inputs_are_data=True)
    return uncorrelated_coordinates(model), {"scores"}


def test_copied_coordinates_refute_exactly_their_contraction():
    found, sites = copied_coordinates()
    assert set(found.refuted) == sites and not found.unmeasured


STACK_BASE = {"in": 8, "d_model": 16, "d_ff": 16, "out": 8}


def _identity_init(monkeypatch, model, names):
    """The executed ``names`` drawn as identities (their shapes square): the branch reads the stream unmixed."""
    linear = type(of(next(op for op in model.derivation.graph.ops if op.output.name == names[0])))
    init = linear.init

    def identity(self, op, shape, scale, ctx):
        found = init(self, op, shape, scale, ctx)
        return torch.eye(*found.shape, dtype=found.dtype) if op.param.name in names else found
    monkeypatch.setattr(linear, "init", identity)


def normalized_stack() -> ShippedModel:
    return shipped(M.prenorm_mlp_stack(stream="normalized"), STACK_BASE, STACK, inputs_are_data=True)


def identity_writes(monkeypatch) -> ShippedModel:
    """`normalized_stack` with its branch maps identities, its write the normalised relu of its stream: aligned."""
    model = normalized_stack()
    _identity_init(monkeypatch, model, ("W_a", "W_b"))
    return model


def aligned_writes(monkeypatch) -> tuple:
    """(the writes check's reading of `identity_writes`, the planted sites)."""
    return uncorrelated_writes(identity_writes(monkeypatch)), {"res"}


def test_a_write_aligned_with_its_stream_refutes_and_the_random_one_confirms(monkeypatch):
    assert uncorrelated_writes(normalized_stack()).consistent
    found, sites = aligned_writes(monkeypatch)
    assert set(found.refuted) == sites and not found.unmeasured


def _differing_copies() -> Graph:
    """tok -> E -> W_c (a per-copy random projection into copies x n) -> gain w over n -> tanh -> W_out -> loss: w's
    gradient sums over copies a random weight separates and a readout reads (`tests/test_copy_sum.py`)."""
    g = Graph()
    n = g.dim("n", base_size=16)
    copies = g.dim("copies", width=1, base_size=4)
    x = g.linear(g.linear(g.input("tok", g.dim("vocab", base_size=8)), n, "E"), (copies, n), "W_c")
    x = g.act(g.gain(x, "w", (n,)), "tanh")
    g.loss(g.linear(x, g.dim("out", base_size=8), "W_out"))
    return g


def tied_copies_model(monkeypatch) -> ShippedModel:
    """`_differing_copies` with W_c's and W_out's copies drawn alike: every copy's gradient the same."""
    model = ShippedModel(derive_for(_differing_copies(), ADAM), ADAM, inputs_are_data=True)
    linear = type(of(next(op for op in model.derivation.graph.ops if op.output.name == "W_c")))
    init = linear.init
    copy_axis = {"W_c": 0, "W_out": 1}       # their shapes (copies, n, n), (out, copies, n)

    def tied(self, op, shape, scale, ctx):
        found = init(self, op, shape, scale, ctx)
        if (axis := copy_axis.get(op.param.name)) is None:
            return found
        return found.narrow(axis, 0, 1).expand_as(found).clone()
    monkeypatch.setattr(linear, "init", tied)
    return model


def tied_copies(monkeypatch) -> tuple:
    """(the copy check's reading of `tied_copies_model`, the planted sites)."""
    return uncorrelated_copy_gradients(tied_copies_model(monkeypatch)), {"w"}


def test_copies_with_a_common_gradient_refute(monkeypatch):
    found, sites = tied_copies(monkeypatch)
    assert set(found.refuted) == sites and not found.unmeasured


def test_undeclared_inputs_and_too_few_seeds_are_unmeasured_or_inconclusive(modern):
    model = ShippedModel(modern, ADAM, BASE, STACK)
    for check in (uncorrelated_coordinates, uncorrelated_copy_gradients):
        found = check(model)
        assert not found.margins and set(found.unmeasured) == _sites(modern, check)
    assert all("not declared" in why for why in uncorrelated_copy_gradients(model).unmeasured.values())
    with pytest.raises(ValueError, match="at least 1 seed"):
        uncorrelated_coordinates(model, seeds=0)
    one = uncorrelated_copy_gradients(ShippedModel(modern, ADAM, BASE, STACK, inputs_are_data=True), seeds=1)
    read = _read_sites(modern, uncorrelated_copy_gradients)
    assert set(one.inconclusive) == read and all(why.startswith("not rejected at power 0.00")
                                                 for why in one.inconclusive.values())
