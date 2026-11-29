"""The coverage map's conformance misses on the zoo Llama and the P420 vitmoe case (`tests/known_misses.py`):
at fixed seeds each run fires exactly its listed checks."""
import pytest
import torch

from tensor_engine import ADAM, derive_for, parameterize, trace
from tensor_engine.model_zoo import torch_models as zoo
from tensor_engine.validate import SMALL_SIZES, STACK_RATIOS, fired, module_conformance
from tests.known_misses import listed
from tests.vitmoe_model import CHANNELS, IMAGE, Model


def _fired(build, example, layouts, axes, axis, ratios, seeds=8, first_seed=0):
    traced = trace(build, example, None, layouts, axes=axes)
    derivation = derive_for(traced.graph, ADAM)
    result = module_conformance(build, example, traced, derivation, parameterize(derivation, ADAM), ADAM, ratios,
                                seeds=seeds, first_seed=first_seed, allow_unobservable=True)
    return {tuple(line.split()[:2]) for line in fired(result[axis], SMALL_SIZES)}


def test_the_zoo_llama_misses_its_grouped_query_score_change_along_width():
    # 11 seeds decide wo's first-step alignment premise (8 leave it undecided, its own row undetermined)
    found = _fired(lambda width: zoo.Llama(width, n_layer=1, block_size=8),
                   lambda model: (torch.randint(0, 64, (2, 8)),), {"idx": "BT"}, {"width": (32, 64)}, "width",
                   (1, 2, 4), seeds=11)
    assert found == set(listed("zoo llama score width"))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="findings 2026-11-29 (vitmoe along depth): the patch rows measure L^+0.27 against "
                   "#442's unread-position L^-1/2 and moe.up's gradient L^0 against L^-1, beyond the listed misses; theory "
                   "first, the known list only shrinks")
def test_vitmoe_misses_three_classes_own_steps_along_depth():
    found = _fired(lambda depth: Model(width=32, depth=depth, experts=4),
                   lambda model: (torch.randn(2, CHANNELS, IMAGE, IMAGE),), {"image": "BCHW"}, {"depth": (1, 2)},
                   "depth", STACK_RATIOS)
    assert found == set(listed("vitmoe depth steps"))
