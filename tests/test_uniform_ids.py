"""`validate.uniform_ids` checks `assumptions.UNIFORM_IDS` on declared data: its collision test fires on uniform ids at
the level, a Zipf law refutes exactly the lookups reading it, on the shipped model and on a user's module, and ids
not declared data are unmeasured."""
import math

import numpy as np
import torch
from torch import nn

from tensor_engine import ADAM, derive, derive_for, parameterize
from tensor_engine.assumptions import SPREAD_IDS, UNIFORM_IDS, DataLaw, Rung
from tensor_engine.frontend import trace
from tensor_engine.model_zoo import models as M
from tensor_engine.validate import ERROR_RATE, ShippedModel, UserModule, collision_p_value, uniform_ids
from tests.derivation_grid import BASE
import pytest

pytestmark = pytest.mark.on_change("tensor_engine/validate.py", "tensor_engine/assumptions.py")

TRIALS = 1000
VOCAB = 64


def _zipf_law(size: int) -> np.ndarray:
    law = np.arange(1, size + 1) ** -1.2
    return law / law.sum()


def test_the_assumption_is_checked_by_this_function():
    assert UNIFORM_IDS.rung is SPREAD_IDS.rung is Rung.CHECKABLE
    assert uniform_ids.checks == (UNIFORM_IDS.name, SPREAD_IDS.name)


def test_the_collision_test_fires_on_uniform_ids_at_the_level():
    """Independent uniform draws at the operating point (48 ids over 64): the false-fire rate is within three binomial
    sds of the level (or below it: the count is discrete), and the detector is live."""
    rng = np.random.default_rng(1)
    fired = sum(collision_p_value(rng.integers(0, VOCAB, 48), VOCAB, draws=2000) <= ERROR_RATE for _ in range(TRIALS))
    sd = math.sqrt(ERROR_RATE * (1 - ERROR_RATE) / TRIALS)
    assert ERROR_RATE / 2 <= fired / TRIALS <= ERROR_RATE + 3 * sd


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
