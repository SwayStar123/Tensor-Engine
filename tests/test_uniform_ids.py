"""`validate.uniform_ids` checks `assumptions.UNIFORM_IDS` on declared data: its collision tails are exact against
enumeration, drawn beyond the budget (false-fire rate at the level at the operating point), a Zipf law refutes exactly
the lookups reading it, on the shipped model and on a user's module, and ids not declared data are unmeasured."""
import itertools
import math
from collections import Counter
from contextlib import nullcontext
from fractions import Fraction

import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, derive, derive_for, parameterize, validate
from tensor_engine.assumptions import SPREAD_IDS, UNIFORM_IDS, DataLaw, Rung
from tensor_engine.frontend import trace
from tensor_engine.model_zoo import models as M
from tensor_engine.validate import (ERROR_RATE, ShippedModel, UserModule, _exact_collision_tail, _TooLarge,
                                    collision_p_value, uniform_ids)
from tests.derivation_grid import BASE
from tests.null_level import level_excess

TRIALS = 1000
VOCAB = 64


def _zipf_law(size: int) -> np.ndarray:
    law = np.arange(1, size + 1) ** -1.2
    return law / law.sum()


def test_the_assumption_is_checked_by_this_function():
    assert UNIFORM_IDS.rung is SPREAD_IDS.rung is Rung.CHECKABLE
    assert uniform_ids.checks == (UNIFORM_IDS.name, SPREAD_IDS.name)


def _enumerated(n: int, size: int) -> tuple[list, list, Counter]:
    """Every id vector of ``n`` ids over ``size``, its collision count, and the law of the counts."""
    outcomes = list(itertools.product(range(size), repeat=n))
    counts = [sum(a == b for a, b in itertools.combinations(ids, 2)) for ids in outcomes]
    return outcomes, counts, Counter(counts)


@pytest.mark.parametrize("n,size", [(0, 1), (1, 3), (4, 2), (6, 3), (7, 2)])
def test_exact_collision_tails_and_calibration_against_enumerated_uniform_ids(n, size):
    outcomes, counts, law = _enumerated(n, size)
    tails = {c: Fraction(sum(ways for value, ways in law.items() if value >= c), len(outcomes)) for c in law}
    p_values = [_exact_collision_tail(np.array(ids, dtype=int), size) for ids in outcomes]
    assert p_values == [tails[c] for c in counts]
    for alpha in {*tails.values(), Fraction(str(ERROR_RATE)), Fraction(1, 2)}:
        assert Fraction(sum(p <= alpha for p in p_values), len(outcomes)) <= alpha
    wrong = [p / 2 for p in p_values]
    alpha = min(p_values) / 2
    assert Fraction(sum(p <= alpha for p in wrong), len(outcomes)) > alpha
    public = [collision_p_value(ids, size) for ids in outcomes]
    assert all(q >= p and q == pytest.approx(float(p), rel=1e-12) for q, p in zip(public, p_values))


def test_all_equal_ids_have_the_exact_extreme_tail_and_reject():
    ids = np.zeros(48, dtype=int)
    p = _exact_collision_tail(ids, VOCAB)
    assert p == Fraction(1, VOCAB ** 47) < Fraction(str(ERROR_RATE))


def test_collision_count_pools_every_axis_and_is_invariant_to_id_labels():
    ids = np.array([[0, 1], [0, 2]])
    expected = Fraction(29, 32)
    assert _exact_collision_tail(ids, 4) == expected
    assert _exact_collision_tail(3 - ids.T, 4) == expected
    rows = np.array([[0, 1, 2], [0, 1, 2]])
    assert collision_p_value(rows, 8) < 1 == collision_p_value(rows[0], 8)


def _tails(n, size):
    outcomes, _, law = _enumerated(n, size)
    return [(Fraction(sum(w for v, w in law.items() if v >= c), len(outcomes)), Fraction(law[c], len(outcomes)))
            for c in law]


@pytest.mark.parametrize("n,size,draws", [(4, 2, 9), (6, 3, 9), (6, 3, 40), (7, 2, 25)])
def test_the_rule_one_plus_k_over_one_plus_n_has_exact_level_under_the_binomial_law_of_k(n, size, draws):
    assert level_excess(_tails(n, size), draws) <= 0


def test_the_uncorrected_rule_breaks_the_level():
    assert level_excess(_tails(6, 3), 9, corrected=False) > 0


@pytest.mark.parametrize("n,size", [(6, 3), (7, 2)])
def test_beyond_the_exact_budget_the_drawn_p_value_matches_the_exact_tail(n, size, monkeypatch):
    outcomes, counts, law = _enumerated(n, size)
    draws = 20000
    monkeypatch.setattr(validate, "EXACT_NULL_WORK", 0)
    for count in sorted(law)[:-1]:
        ids = np.array(outcomes[counts.index(count)])
        q = float(Fraction(sum(w for v, w in law.items() if v >= count), len(outcomes)))
        with pytest.raises(_TooLarge) if count else nullcontext():
            _exact_collision_tail(ids, size)
        p = collision_p_value(ids, size, draws=draws)
        assert abs(p - q) <= 4 * math.sqrt(q * (1 - q) / draws) + 1 / draws


def test_a_large_sample_is_drawn_not_refused(monkeypatch):
    big = 50_000
    law = np.arange(1, big + 1) ** -1.1
    skewed = np.random.default_rng(1).choice(big, 100_000, p=law / law.sum())
    uniform = np.random.default_rng(1).integers(0, big, 100_000)
    assert collision_p_value(skewed, big, draws=999) == 1 / 1000 and collision_p_value(uniform, big, draws=999) > ERROR_RATE


@pytest.mark.parametrize("ids,size", [([0], 0), ([-1], 3), ([3], 3), ([0.5], 3), ([np.nan], 3)])
def test_collision_null_rejects_invalid_ids(ids, size):
    with pytest.raises(ValueError, match="integers in a nonempty vocabulary"):
        collision_p_value(ids, size)
    assert collision_p_value([0, 1], 3) == 1


def test_a_huge_vocabulary_is_exact_and_an_infinite_one_refused():
    p = collision_p_value([0, 0], 10 ** 400)
    assert p.method == "exact tail" and p == float(np.finfo(float).tiny)
    with pytest.raises(ValueError, match="nonempty vocabulary"):
        collision_p_value([0], math.inf)


def test_a_p_value_names_its_method(monkeypatch):
    assert collision_p_value([0, 1, 1], 4).method == "exact tail"
    monkeypatch.setattr(validate, "EXACT_NULL_WORK", 0)
    assert collision_p_value([0, 1, 1], 4, draws=99).method == "seed-0 draw of 99"
    assert collision_p_value([0, 1, 1], 4, law=np.full(4, 0.25)).method == f"seed-0 draw of {validate.NULL_DRAWS}"


def test_the_collision_test_fires_on_uniform_ids_at_the_level():
    """Independent uniform draws at the operating point (48 ids over 64, exact tails): the false-fire rate is within
    three binomial sds of the level (or below it: the count is discrete), and the detector is live."""
    rng = np.random.default_rng(1)
    fired = sum(collision_p_value(rng.integers(0, VOCAB, 48), VOCAB) <= ERROR_RATE for _ in range(TRIALS))
    sd = math.sqrt(ERROR_RATE * (1 - ERROR_RATE) / TRIALS)
    assert ERROR_RATE / 2 <= fired / TRIALS <= ERROR_RATE + 3 * sd


def test_the_drawn_collision_test_fires_at_the_level_and_is_live(monkeypatch):
    """The same operating point read by the drawn path (budget 0, 999 draws, seed 0): the false-fire rate over the
    trials is within three binomial sds of the level."""
    monkeypatch.setattr(validate, "EXACT_NULL_WORK", 0)
    rng = np.random.default_rng(1)
    fired = sum(collision_p_value(rng.integers(0, VOCAB, 48), VOCAB, draws=999) <= ERROR_RATE for _ in range(TRIALS))
    sd = math.sqrt(ERROR_RATE * (1 - ERROR_RATE) / TRIALS)
    assert ERROR_RATE / 2 <= fired / TRIALS <= ERROR_RATE + 3 * sd
    skewed = np.random.default_rng(2).choice(VOCAB, 48, p=_zipf_law(VOCAB))
    assert collision_p_value(skewed, VOCAB, draws=999) < ERROR_RATE / 10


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
    assert found.unmeasured["embed.weight"].startswith("the sample cannot reject: 1 ids") and not found.margins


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
