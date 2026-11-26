"""`validate.measure_signals_batched`: the seed-vectorised executor equals `measure_signals` seed by seed."""
from tensor_engine.objectives import CROSS_ENTROPY
import functools

import numpy as np
import pytest

from tensor_engine import ADAM, Graph, derive_for
from tensor_engine.assumptions import DataLaw
from tensor_engine.validate import measure_signals, measure_signals_batched
from tests.step_constants_cases import SIGNAL_CASES, SKEWED_TARGETS, _attention_graph

SEEDS = [0, 3, 1801, 10_007, int(np.random.SeedSequence(0).generate_state(1, np.uint64)[0])]     # 64-bit, hashed


@functools.cache
def _derived(case):
    graph = _attention_graph(**SIGNAL_CASES[case][0])
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    return graph, dict(derivation=derivation)


LAWS = {"iid": None, "skewed": DataLaw(tokens=(0.4, 0.3, 0.2, 0.1), targets=SKEWED_TARGETS.targets),
        "skewed_targets": SKEWED_TARGETS}
# the mask file's kinds of case at i.i.d. and token-skewed laws, and every (case, law) `step_constants_cases` batches
CASES = [(case, law) for case in ("causal_4q_6k", "window3_6q_4k", "zero_slot_cross_4q_6k", "lookup", "two_layer",
                                  "key_bias") for law in ("iid", "skewed")] + [
    *((case, "iid") for case in ("T4", "T8", "unmasked", "head32")),
    *((case, "skewed_targets") for case in ("T4", "T8", "T16", "T4_w32", "causal_4q_6k"))]


@pytest.mark.parametrize("case, law", [pytest.param(case, law, id=f"{case}-{law}") for case, law in CASES])
def test_each_seed_of_the_batch_is_the_single_seed_pass(case, law):
    """Seed i of the batch has `measure_signals`'s outputs at seed i (same names, layers and shapes): its parameters,
    inputs and targets are the same draws (a different draw would move the signals at O(1)), and the batched arithmetic
    stays within float64 round-off of the per-seed one (bitwise equal on Linux x86-64 torch 2.14). Equality per seed
    implies equality in distribution."""
    _, base, seq, data = *SIGNAL_CASES[case], LAWS[law]
    graph, derived = _derived(case)
    batched = measure_signals_batched(graph, ADAM, base, {}, batch=4, seq=seq, seeds=SEEDS, data=data, **derived)
    for i, seed in enumerate(SEEDS):
        single = measure_signals(graph, ADAM, base, {}, batch=4, seq=seq, seed=seed, data=data, **derived)
        assert single.keys() == batched.keys()
        for name, layers in single.items():
            assert len(layers) == len(batched[name]), name
            for one, many in zip(layers, batched[name]):
                assert many.shape == (len(SEEDS), *one.shape), name
                assert np.abs(many[i] - one).max() <= 64 * np.finfo(np.float64).eps * np.abs(one).max(), name
    assert any(layers for layers in batched.values())


def test_a_forward_that_draws_raises():
    """A dropout mask drawn inside the vectorised forward would not be the per-seed draw: vmap refuses it."""
    g = Graph()
    width, classes = g.dim("width"), g.dim("classes")
    hidden = g.dropout(g.linear(g.input("x", width, encoding="dense"), width, "W_1"), 0.1)
    g.loss(g.linear(hidden, classes, "W_out"), CROSS_ENTROPY)
    with pytest.raises(RuntimeError, match="randomness"):
        measure_signals_batched(g, ADAM, {"width": 8, "classes": 4}, {}, batch=4, seq=4, seeds=[0, 1])


def test_a_measurement_seeds_the_cpu_generator_only(monkeypatch):
    """`measure_signals` and its batched form seed torch's CPU generator alone, so a caller's CUDA draws are not
    reseeded (`torch.manual_seed` would reseed every device's)."""
    import torch
    from tests.step_constants_cases import _selection_graph
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: pytest.fail("CUDA generators reseeded"))
    graph, base = _selection_graph([0, 1, 2, 3]), {"in": 8, "width": 8, "classes": 4}
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    measure_signals(graph, ADAM, base, {}, batch=4, seq=4, seed=1, derivation=derivation)
    measure_signals_batched(graph, ADAM, base, {}, batch=4, seq=4, seeds=[1, 2], derivation=derivation)
