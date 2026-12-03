"""`validate.uniform_ids` checks `assumptions.UNIFORM_IDS` on declared data: its collision tails are exact against
enumeration (uniform and grouped laws), Cantelli's bound beyond the work budget, the level exact at the operating
point, a Zipf law refutes exactly the lookups reading it, on the shipped model and on a user's module, and ids not
declared data are unmeasured."""
import itertools
import math
from collections import Counter, namedtuple
from fractions import Fraction
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F_

from tensor_engine import ADAM, derive, derive_for, parameterize, validate
from tensor_engine.assumptions import SPREAD_IDS, UNIFORM_IDS, DataLaw, Rung
from tensor_engine.frontend import trace
from tensor_engine.graph import ONE_HOT
from tensor_engine.model_zoo import models as M
from tensor_engine.validate import (ERROR_RATE, ShippedModel, UserModule, _cantelli, _collision_tail, _p_value,
                                    collision_p_value, uniform_ids)
from tests import bands
from tests.derivation_grid import BASE

TRIALS = 1000
VOCAB = 64


def _zipf_law(size: int) -> np.ndarray:
    law = np.arange(1, size + 1) ** -1.2
    return law / law.sum()


def test_the_assumption_is_checked_by_this_function():
    assert UNIFORM_IDS.rung is SPREAD_IDS.rung is Rung.CHECKABLE
    assert uniform_ids.checks == (UNIFORM_IDS.name, SPREAD_IDS.name)


def _enumerated(n: int, law: list) -> Counter:
    """The exact law of the collision count of ``n`` ids i.i.d. by ``law`` (probabilities per id), every vector."""
    found = Counter()
    for ids in itertools.product(range(len(law)), repeat=n):
        found[sum(a == b for a, b in itertools.combinations(ids, 2))] += math.prod(law[i] for i in ids)
    return found


def _tail(law: Counter, c: int) -> Fraction:
    return sum(m for value, m in law.items() if value >= c)


def _groups(law: list) -> list:
    return [(count, q) for q, count in Counter(q for q in law if q).items()]


F = Fraction
LAWS = [[F(1, 3)] * 3, [F(1, 2)] * 2, [F(1, 4)] * 4, [F(1, 2), F(1, 4), F(1, 4)], [F(1, 8), F(3, 8), F(1, 8), F(3, 8)],
        [F(1, 6), F(1, 2), 0, F(1, 3)]]


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("n", [2, 4, 5])
def test_exact_collision_tails_and_cantelli_against_enumeration(law, n):
    """Every threshold: the grouped-law tail equals the enumerated one, the enumerated mean and variance are Cantelli's,
    and its bound is at least the tail."""
    found, groups = _enumerated(n, law), _groups(law)
    s2, s3 = (sum(q ** k for q in law) for k in (2, 3))
    mean = sum(c * m for c, m in found.items())
    assert mean == math.comb(n, 2) * s2
    assert sum((c - mean) ** 2 * m for c, m in found.items()) == (
        math.comb(n, 2) * (s2 - s2 ** 2) + 6 * math.comb(n, 3) * (s3 - s2 ** 2))
    for c in range(1, math.comb(n, 2) + 1):
        assert _collision_tail(n, c, groups) == _tail(found, c) <= _cantelli(n, c, groups)


@pytest.mark.parametrize("n,size", [(0, 1), (1, 3), (4, 2), (6, 3), (7, 2)])
def test_public_p_values_are_the_tails_rounded_up_and_have_exact_level(n, size):
    """Every id vector: the public p-value is its exact tail rounded up, and P(p <= a) <= a at every attained a."""
    outcomes = list(itertools.product(range(size), repeat=n))
    counts = [sum(a == b for a, b in itertools.combinations(ids, 2)) for ids in outcomes]
    found = _enumerated(n, [Fraction(1, size)] * size)
    public = [collision_p_value(ids, size) for ids in outcomes]
    assert all(p.method == "exact tail" and float(_tail(found, c)) <= p <= np.nextafter(float(_tail(found, c)), 2)
               for p, c in zip(public, counts))
    for alpha in {*public, ERROR_RATE, 0.5}:
        assert Fraction(sum(p <= alpha for p in public), len(outcomes)) <= Fraction(alpha)


def test_all_equal_ids_have_the_exact_extreme_tail_and_reject():
    p = collision_p_value(np.zeros(48, dtype=int), VOCAB)
    assert p == float(Fraction(1, VOCAB ** 47)) < ERROR_RATE and p.method == "exact tail"
    law = np.array([0.5, 0.25, 0.25])
    assert collision_p_value(np.zeros(5, dtype=int), 3, law) == 0.5 ** 5 + 2 * 0.25 ** 5


def test_collision_count_pools_every_axis_and_is_invariant_to_id_labels():
    ids = np.array([[0, 1], [0, 2]])
    expected = float(Fraction(29, 32))
    assert collision_p_value(ids, 4) == collision_p_value(3 - ids.T, 4) == expected
    rows = np.array([[0, 1, 2], [0, 1, 2]])
    assert collision_p_value(rows, 8) < 1 == collision_p_value(rows[0], 8)


def test_a_law_is_read_as_the_rationals_its_floats_are():
    """A law uniform over 4 of 8 rows is the uniform law over 4 ids; its zero rows hold no id."""
    ids = np.array([0, 1, 1, 2, 3, 3, 3])
    law = np.array([0.25] * 4 + [0.0] * 4)
    assert collision_p_value(ids, 8, law) == collision_p_value(ids, 4)


def test_beyond_the_work_budget_the_p_value_is_cantelli_s_bound_and_undecided_above_the_level(monkeypatch):
    """Cantelli's bound has least 0: above the level the shipped model's ids are undecided, unmeasured, not a pass."""
    ids = np.array([0, 0, 0, 1, 1, 2])
    exact, reading = collision_p_value(ids, 3), uniform_ids(_shipped())
    assert reading.confirmed and reading.notes["embed"].endswith("(exact tail)")
    monkeypatch.setattr(validate, "COLLISION_WORK", 0)
    bound = collision_p_value(ids, 3)
    assert bound.method == "Cantelli bound" and bound == float(_cantelli(6, 4, [(3, Fraction(1, 3))])) > exact
    assert bound.least == 0 and exact.least <= exact <= math.nextafter(exact.least, 1), "an exact tail's is itself"
    assert dict(uniform_ids(_shipped()).unmeasured) == {"embed": (
        "tokens: undecided: p in [0, 1] (Cantelli bound) about the level 0.05, the exact tail past COLLISION_WORK = 0 "
        "word products")}


def test_the_extreme_tail_is_charged_to_the_work_budget(monkeypatch):
    """All one id, as `uniform_ids` reads every input's power: past the budget (0 here; or 100000 ids under a declared
    law of 50000 distinct weights, whose exact tail would take that many large powers) Cantelli's bound, not the
    exact tail computed outside it."""
    law = np.array([0.5, 0.25, 0.25])
    monkeypatch.setattr(validate, "COLLISION_WORK", 0)
    bound = collision_p_value(np.zeros(5, dtype=int), 3, law)
    assert bound.method == "Cantelli bound" and bound.least == 0 and bound >= 0.5 ** 5 + 2 * 0.25 ** 5
    monkeypatch.undo()
    big, works = _zipf_law(50_000), []
    assert len(set(big.tolist())) > 40_000
    monkeypatch.setattr(validate, "_power_work", lambda n, bases, real=validate._power_work: works.append(
        real(n, bases)) or works[-1])
    p = collision_p_value(np.zeros(100_000, dtype=int), 50_000, big)
    assert works[0] > validate.COLLISION_WORK and p.method == "Cantelli bound" and p < ERROR_RATE
    distinct = torch.tensor([[0, 1, 2]])           # all one id: exact tail 1/49 below the level 0.025, Cantelli's 1/19
    assert two_inputs(distinct, distinct, 7).confirmed
    monkeypatch.setattr(validate, "COLLISION_WORK", 0)
    assert two_inputs(distinct, distinct, 7).unmeasured["site"].startswith(
        "a: the sample may not reject: 3 ids all one id would have p 0.0526 (Cantelli bound), not below the level "
        "0.025")


def test_a_large_sample_is_bounded_not_refused():
    """100000 ids over 50000: far past the work budget, Cantelli's bound still rejects a Zipf law, not uniform ids."""
    big = 50_000
    law = np.arange(1, big + 1) ** -1.1
    skewed = np.random.default_rng(1).choice(big, 100_000, p=law / law.sum())
    uniform = np.random.default_rng(1).integers(0, big, 100_000)
    low, high = collision_p_value(skewed, big), collision_p_value(uniform, big)
    assert low.method == high.method == "Cantelli bound" and low < ERROR_RATE / 100 and high > ERROR_RATE


@pytest.mark.parametrize("ids,size", [([0], 0), ([-1], 3), ([3], 3), ([0.5], 3), ([np.nan], 3)])
def test_collision_null_rejects_invalid_ids(ids, size):
    with pytest.raises(ValueError, match="integers in a nonempty vocabulary"):
        collision_p_value(ids, size)
    assert collision_p_value([0, 1], 3) == 1


@pytest.mark.parametrize("ids,law", [([0, 1], [0.5, 0.5]), ([0, 1], [0.5, np.nan, 0.5]), ([0, 1], [0.5, -0.5, 1.0]),
                                     ([0, 1], [0.0, 1.0, 0.0]), ([], [0.0, 0.0, 0.0])])
def test_collision_null_rejects_invalid_laws(ids, law):
    """A law of another length, not finite, negative, zero on an id seen, or nowhere positive."""
    with pytest.raises(ValueError, match="positive on every id seen"):
        collision_p_value(ids, 3, law)
    assert collision_p_value([0, 1], 3, [0.5, 0.25, 0.25]) == 1


@pytest.mark.parametrize("size", [2 ** 62, 2 ** 64, 10 ** 30, 10 ** 400])
def test_a_huge_vocabulary_is_exact_and_an_infinite_one_refused(size):
    """1001 ids with one collision: P(C >= 1) = 1 - prod_i (1 - i / size), exactly, whatever the size's bits."""
    p = collision_p_value([0, *range(1000)], size)
    tail = 1 - Fraction(math.prod(size - i for i in range(1001)), size ** 1001)
    assert p.method == "exact tail" and p == _p_value(tail, "") >= tail
    with pytest.raises(ValueError, match="nonempty vocabulary"):
        collision_p_value([0], math.inf)


def test_the_collision_test_fires_on_uniform_ids_at_its_exact_level():
    """Independent uniform draws at the operating point (48 ids over 64): the false-fire rate is within its binomial
    band (`bands.z`) of the test's exact level, the tail at the least count whose tail is at most the level."""
    groups = [(VOCAB, Fraction(1, VOCAB))]
    level = next(t for c in itertools.count(1) if (t := _collision_tail(48, c, groups)) <= Fraction(ERROR_RATE))
    rng = np.random.default_rng(1)
    fired = sum(collision_p_value(rng.integers(0, VOCAB, 48), VOCAB) <= ERROR_RATE for _ in range(TRIALS))
    assert abs(fired / TRIALS - level) <= bands.z() * math.sqrt(level * (1 - level) / TRIALS)


def test_the_collision_test_fires_on_skewed_ids():
    ids = np.random.default_rng(2).choice(VOCAB, 48, p=_zipf_law(VOCAB))
    assert collision_p_value(ids, VOCAB) < ERROR_RATE / 10


def _shipped(data=None, declared=True):
    return ShippedModel(derive_for(M.transformer(), ADAM), ADAM, BASE, {}, data=data, inputs_are_data=declared)


def test_declared_uniform_tokens_confirm_and_a_zipf_law_refutes_the_lookup():
    found = uniform_ids(_shipped())
    assert found.confirmed and list(found.margins) == ["embed"] and len(found.margins["embed"]) == 1
    zipf = uniform_ids(_shipped(DataLaw(tokens=tuple(map(float, _zipf_law(BASE["vocab"]))))))
    assert zipf.refuted == ("embed",) and not zipf.unmeasured


def test_ids_not_declared_data_are_unmeasured():
    found = uniform_ids(_shipped(declared=False))
    assert found.unmeasured == {"embed": "ids are not declared data"} and not found.margins and not found.confirmed


def test_an_input_that_is_not_one_hot_is_unmeasured():
    shipped = _shipped()

    class Replayed:
        derivation, inputs_are_data = shipped.derivation, True

        @staticmethod
        def executions(ops, seed):
            return {op: [([torch.full((2, 4, 32), 0.5)], None, None)] for op in ops}
    found = uniform_ids(Replayed(), seeds=1)
    assert found.unmeasured == {"embed": "the executed one-hot input is not one-hot"} and not found.confirmed


class Lookup(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, width)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, tokens):
        return self.out(self.embed(tokens))


def _module(example, declared=True):
    traced = trace(Lookup, example, (16, 32), {"tokens": "BT"})
    d = derive(traced.graph)
    return UserModule(Lookup, example, traced, d, parameterize(d, ADAM), inputs_are_data=declared)


def _uniform(model):
    return (torch.randint(0, VOCAB, (4, 16)),)


def _zipf(model):
    return (torch.multinomial(torch.as_tensor(_zipf_law(VOCAB)), 64, replacement=True).view(4, 16),)


def test_the_module_check_reads_the_ids_its_embedding_executes():
    """The ids are read at the integer FX node the lookup's one-hot input encodes (`Traced.integer_inputs`)."""
    assert uniform_ids(_module(_uniform)).confirmed
    skewed = uniform_ids(_module(_zipf))
    assert skewed.refuted == ("embed.weight",) and not skewed.unmeasured
    assert uniform_ids(_module(_uniform, declared=False)).unmeasured == {"embed.weight": "ids are not declared data"}


FIXED = torch.randint(0, VOCAB, (4, 16), generator=torch.Generator().manual_seed(123))


def test_a_batch_repeated_over_seeds_is_one_draw():
    """A fixed example batch (uniform ids drawn once) is read at every seed: tested once, it confirms."""
    assert uniform_ids(_module(lambda model: (FIXED.clone(),))).confirmed


def test_a_sample_that_cannot_reject_is_unmeasured():
    """One id, at every seed: no outcome has a collision, so no p falls below the level."""
    found = uniform_ids(_module(lambda model: (torch.zeros(1, 1, dtype=torch.long),)))
    assert found.unmeasured["embed.weight"].startswith("embed_ids: the sample cannot reject: 1 ids")
    assert not found.margins


Input = namedtuple("Input", "name encoding dims ids")
TwoIds = namedtuple("TwoIds", "output inputs")
SITE = TwoIds(Input("site", None, (), None), (Input("a", ONE_HOT, ("v",), None), Input("b", ONE_HOT, ("v",), None)))
# uniform ids, all one id, and one id (a sample that cannot reject)
OUTCOMES = {"confirmed": torch.randint(0, VOCAB, (1, 64), generator=torch.Generator().manual_seed(0)),
            "refuted": torch.zeros(1, 64, dtype=torch.long), "undecided": torch.zeros(1, 1, dtype=torch.long)}


def two_inputs(first: torch.Tensor, second: torch.Tensor, size: int = VOCAB):
    """`uniform_ids` of one op reading two id inputs over ``size`` ids, executed as ``first`` and ``second``."""
    class Executed:
        derivation, inputs_are_data = None, True

        @staticmethod
        def executions(ops, seed):
            return {SITE: [([F_.one_hot(ids, size).float() for ids in (first, second)], None, None)]}
    with mock.patch.object(validate, "_lookup_reads", lambda d: {SITE: [0, 1]}):
        return uniform_ids(Executed())


@pytest.mark.parametrize("first,second", list(itertools.product(OUTCOMES, repeat=2)))
def test_an_op_s_inputs_combine_refuted_over_undecided_over_confirmed(first, second):
    """A refuting input refutes its op whatever the other reads, an unread one noted beside it; else an undecided
    input leaves it unmeasured, each unread input named; else it is confirmed."""
    found, kinds = two_inputs(OUTCOMES[first], OUTCOMES[second]), (first, second)
    unread = [t for t, kind in zip("ab", kinds) if kind == "undecided"]
    if "refuted" in kinds:
        assert found.refuted == ("site",) and not found.unmeasured
        assert [t for t in "ab" if f"{t} unread: the sample cannot reject" in found.notes["site"]] == unread
    elif unread:
        assert not found.margins and [t for t in "ab" if f"{t}: the sample cannot reject" in found.unmeasured[
            "site"]] == unread
    else:
        assert found.confirmed


class Hashed(nn.Module):
    """Tokens looked up directly and at ``tokens % modulus``."""
    modulus = 4

    def __init__(self, width):
        super().__init__()
        self.embed, self.hashed = nn.Embedding(VOCAB, width), nn.Embedding(VOCAB, width)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, tokens):
        return self.out(self.embed(tokens) + self.hashed(tokens % self.modulus))


def test_computed_ids_are_checked_by_their_maps_law_through_either_adapter():
    """t % 4: the module's own ids and the shipped model's draws confirm against the map's law."""
    traced = trace(Hashed, _uniform, (16, 32), {"tokens": "BT"})
    d = derive(traced.graph)
    assert uniform_ids(UserModule(Hashed, _uniform, traced, d, parameterize(d, ADAM), inputs_are_data=True)).confirmed
    assert uniform_ids(ShippedModel(d, ADAM, inputs_are_data=True)).confirmed


def test_an_id_the_map_never_reaches_refutes_outright():
    """The module's t % 4 ids read 4 rows on (rows 4..7, never reached): refuted, whatever the sample's power."""
    traced = trace(Hashed, _uniform, (16, 32), {"tokens": "BT"})
    d = derive(traced.graph)
    user = UserModule(Hashed, _uniform, traced, d, parameterize(d, ADAM), inputs_are_data=True)

    class Shifted:
        derivation, inputs_are_data, dim_size = d, True, user.dim_size

        @staticmethod
        def executions(ops, seed):
            runs = user.executions(ops, seed)
            return {op: [([x.roll(4, -1) if t.ids is not None else x for t, x in zip(op.inputs, inputs)], *rest)
                         for inputs, *rest in found] for op, found in runs.items()}
    found = uniform_ids(Shifted(), seeds=1)
    assert found.refuted == ("hashed.weight",) and not found.unmeasured
