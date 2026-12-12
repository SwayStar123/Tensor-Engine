from contextlib import ExitStack

import pytest
import torch

from experiments import half_depth_scores as experiment
from tensor_engine import ADAM, Mono, derive_for
from tensor_engine.model_zoo.models import deep_transformer

GRAPH = deep_transformer(stream="normalized", branch_scale=Mono.of(depth="-1/2"))
DEPTH = 9   # L^(1/4) is not a power of two, so the gauge's rescaling is not exact in floating point by accident


@pytest.fixture(autouse=True)
def small_float64(monkeypatch):
    monkeypatch.setattr(experiment, "BASE", {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 16})
    saved = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(saved)


def test_gain_split_is_a_gauge_of_the_trained_function():
    """Moving L^-1/4 from the q gain to the k gain (the engine transforms init, lr, eps and weight decay) leaves the
    logits after Adam steps with weight decay unchanged; unit gains, which change the product, do not."""
    quarter = Mono.of(depth="-1/4")
    q, k = (op.param.name for op in experiment.gain_ops(GRAPH))
    logits = [experiment.train(GRAPH, derive_for(GRAPH, ADAM, init=init), DEPTH, 0, 3, base_weight_decay=0.1)
              for init in (None, {q: quarter, k: quarter}, {q: Mono.of(), k: Mono.of()})]
    assert (logits[0] - logits[1]).abs().max() < 1e-12
    assert (logits[0] - logits[2]).abs().max() > 1e-2


LAYERS = 4


def path_keys(model) -> list[str]:
    return [model._key(op, layer) for op in experiment.score_path(GRAPH) if op.param is not None
            for layer in range(LAYERS)]


def test_own_change_isolates_the_score_path():
    """The own change is zero at init and nonzero after steps, and zero when only the score path's parameters are
    reset to their step-0 values, while the drift (rerun minus init) is not: it sees the score path's parameters only."""
    own, reset, drift, init = [], [], [], []

    def change(record, rerun):
        return (torch.stack(record["probs"]) - torch.stack(rerun["probs"])).abs().max().item()

    def observe(model, inputs, start):
        record, rerun = experiment.measure(model, inputs, start)
        own.append(change(record, rerun))
        if not init:
            init.append(torch.stack(record["probs"]))
        with ExitStack() as stack:
            for key in path_keys(model):
                stack.enter_context(experiment.parameter(model, key, start[key]))
            record, rerun = experiment.measure(model, inputs, start)
        reset.append(change(record, rerun))
        drift.append((torch.stack(rerun["probs"]) - init[0]).abs().max().item())

    experiment.train(GRAPH, derive_for(GRAPH, ADAM), LAYERS, 0, 2, observe=observe)
    assert own[0] == 0.0 and all(value > 1e-4 for value in own[1:])
    assert reset == [0.0] * 3
    assert drift[0] == 0.0 and all(value > 1e-4 for value in drift[1:])
