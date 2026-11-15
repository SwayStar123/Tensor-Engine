"""Every failure of the public derivation path over the zoo models and the fuzzer's graphs is a typed refusal with a
reason (`errors.REFUSALS`): a bug (a raw NotImplementedError, KeyError, IndexError ...) fails here."""
import inspect
import random

import pytest

from experiments.fuzz.graphs import OPTIMIZERS, SWEEP_OPTIMIZERS, build, random_recipe
from tensor_engine import derive_for, parameterize
from tensor_engine.errors import REFUSALS
from tensor_engine.model_zoo import models

REQUIRED = {"dropout_stack": {"alpha": 0}, "prenorm_tanh_stack": {"alpha": 0}, "topk_moe": {"growing_experts": True}}
ZOO = {name: fn for name, fn in inspect.getmembers(models, inspect.isfunction) if fn.__module__ == models.__name__}
FUZZ_SEEDS = range(40)
EVERY_OPTIMIZER = tuple(OPTIMIZERS.values())


def refusal_or_none(graph, optimizer):
    """The typed refusal the public path raises on ``graph`` under ``optimizer``, None if it derives and parameterizes."""
    try:
        parameterize(derive_for(graph, optimizer), optimizer)
    except Exception as error:
        assert isinstance(error, REFUSALS), f"{type(error).__name__}: {error}"
        assert str(error).strip(), f"{type(error).__name__} refuses without a reason"
        return error
    return None


@pytest.mark.parametrize("optimizer", EVERY_OPTIMIZER, ids=lambda o: o.name)
@pytest.mark.parametrize("name", sorted(ZOO))
def test_zoo_models_derive_or_refuse_with_a_reason(name, optimizer):
    built = ZOO[name](**REQUIRED.get(name, {}))
    refusal_or_none(built[0] if isinstance(built, tuple) else built, optimizer)    # slow_stream also returns its scales


@pytest.mark.parametrize("optimizer", SWEEP_OPTIMIZERS, ids=lambda o: o.name)
@pytest.mark.parametrize("seed", FUZZ_SEEDS)
def test_fuzz_graphs_derive_or_refuse_with_a_reason(seed, optimizer):
    refusal_or_none(build(random_recipe(random.Random(seed))), optimizer)
