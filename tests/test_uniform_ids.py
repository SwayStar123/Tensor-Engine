"""`premise_checks.uniform_ids` checks `assumptions.UNIFORM_IDS` on declared data: its collision test fires at the
level on uniform ids drawn i.i.d., as overlapping windows of one stream, or deduplicated, a Zipf law refutes exactly
the lookups reading it, on the shipped model and on a user's module, one draw is inconclusive, and ids not declared data
are unmeasured."""
import math

import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, derive, parameterize
from tensor_engine.assumptions import UNIFORM_IDS, DataLaw, Rung
from tensor_engine.frontend import trace
from tensor_engine.model_zoo import models as M
from tensor_engine.premise_checks import CHECKS, POWER, collision_test, uniform_ids
from tensor_engine.validate import ERROR_RATE, Outcome, UserModule, _repeats
from tests.premise_fixtures import p_value, shipped
from tests.derivation_grid import BASE

TRIALS = 200
VOCAB = 64


def _zipf_law(size: int) -> np.ndarray:
    law = np.arange(1, size + 1) ** -1.2
    return law / law.sum()


def test_the_assumption_is_checked_by_this_function():
    assert UNIFORM_IDS.rung is Rung.CHECKABLE and CHECKS[UNIFORM_IDS.check] is uniform_ids


def _iid(rng):
    return [rng.integers(0, VOCAB, (4, 16)) for _ in range(3)], VOCAB


def _windows(rng):
    """Each draw 4 overlapping windows of 16 over one uniform stream of 22 ids: its positions share ids."""
    out = []
    for _ in range(3):
        stream = rng.integers(0, VOCAB, 22)
        out.append(np.stack([stream[2 * b:2 * b + 16] for b in range(4)]))
    return out, VOCAB


def _deduplicated(rng):
    """8 draws of 2 ids over 6, a draw repeating a kept one dropped as `uniform_ids` drops it: repeats are common."""
    kept = []
    for _ in range(8):
        ids = rng.integers(0, 6, (1, 2))
        if not _repeats(ids, kept):
            kept.append(ids)
    return kept, 6


@pytest.mark.parametrize("draw", [_iid, _windows, _deduplicated], ids=["iid", "windows", "deduplicated"])
def test_the_collision_test_fires_at_the_level_however_the_draws_are_sampled(draw):
    """Independent draws (at the operating point, 3 batches of 64 ids over 64): the false-fire rate is within three
    binomial sds of the level (or below it: the count is discrete), whatever dependence a draw holds within itself and
    with repeats deduplicated."""
    rng = np.random.default_rng(1)
    fired = sum(p_value(collision_test(*draw(rng)), ERROR_RATE) < ERROR_RATE for _ in range(TRIALS))
    assert fired / TRIALS <= ERROR_RATE + 3 * math.sqrt(ERROR_RATE * (1 - ERROR_RATE) / TRIALS)


def test_the_collision_test_fires_on_skewed_ids_and_is_powered_at_the_operating_point():
    """Zipf ids refute; uniform ones at the operating point reach the power floor; one draw has no power."""
    rng = np.random.default_rng(2)
    skewed = [rng.choice(VOCAB, (4, 16), p=_zipf_law(VOCAB)) for _ in range(3)]
    assert p_value(collision_test(skewed, VOCAB), ERROR_RATE) < ERROR_RATE / 10
    assert collision_test(_iid(rng)[0], VOCAB).power(ERROR_RATE) >= POWER
    assert collision_test([rng.integers(0, VOCAB, (4, 16))], VOCAB).power(ERROR_RATE) == 0


def _shipped(data=None, declared=True):
    return shipped(M.transformer(), BASE, {}, data=data, inputs_are_data=declared)


def test_declared_uniform_tokens_confirm_and_a_zipf_law_refutes_the_lookup():
    found = uniform_ids(_shipped())
    assert found.consistent and list(found.margins) == ["embed"] and len(found.margins["embed"]) == 1
    zipf = uniform_ids(_shipped(DataLaw(tokens=tuple(map(float, _zipf_law(BASE["vocab"]))))))
    assert zipf.refuted == ("embed",) and not zipf.unmeasured


def test_ids_not_declared_data_are_unmeasured():
    found = uniform_ids(_shipped(declared=False))
    assert found.unmeasured == {"embed": "ids are not declared data"} and not found.margins and not found.consistent


def test_an_input_that_is_not_one_hot_is_unmeasured():
    shipped = _shipped()

    class Replayed:
        derivation, inputs_are_data = shipped.derivation, True

        @staticmethod
        def executions(ops, seed):
            return {op: [([torch.full((2, 4, 32), 0.5)], None, None)] for op in ops}
    found = uniform_ids(Replayed(), seeds=1)
    assert found.unmeasured == {"embed": "the executed one-hot input is not one-hot"} and not found.consistent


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
    assert uniform_ids(_module(_uniform)).consistent
    skewed = uniform_ids(_module(_zipf))
    assert skewed.refuted == ("embed.weight",) and not skewed.unmeasured
    assert uniform_ids(_module(_uniform, declared=False)).unmeasured == {"embed.weight": "ids are not declared data"}


FIXED = torch.randint(0, VOCAB, (4, 16), generator=torch.Generator().manual_seed(123))


def test_one_draw_is_inconclusive():
    """A fixed example batch read at every seed is one draw, as is one id at every seed: no other draw to collide
    with, so no power."""
    for example in (lambda model: (FIXED.clone(),), lambda model: (torch.zeros(1, 1, dtype=torch.long),)):
        found = uniform_ids(_module(example))
        assert not found.refuted and set(found.inconclusive) == {"embed.weight"}
        assert found.inconclusive["embed.weight"].startswith("not rejected at power 0.00")


def _windowed(offset: int):
    """Each seed's batch 4 windows of 16 over one uniform stream, ``offset`` apart: within a draw positions repeat."""
    def example(model):
        stream = torch.randint(0, VOCAB, (3 * offset + 16,))
        return (torch.stack([stream[offset * b:offset * b + 16] for b in range(4)]),)
    return example


def test_overlapping_windows_of_a_uniform_stream_are_not_refuted():
    """Windows overlapping by 4 are read (not rejected); by 14, fewer distinct ids leave the test below its power."""
    found = uniform_ids(_module(_windowed(12)))
    assert found.outcomes == {"embed.weight": Outcome.NOT_REJECTED}
    assert uniform_ids(_module(_windowed(2))).outcomes == {"embed.weight": Outcome.INCONCLUSIVE}
