"""First-step function-space constants of y = W2 relu(W1 x) under a squared error against execution
(`validate.measure_first_step`, float64, hashed seeds): the cross term between the two layers' changes, both driven by
the same loss gradient (`StepConstants.function_space`), and the sign step's size over entries of zero mass (a ReLU
output's columns, the backward signal behind ReLU', `step_constants.zero_mass`)."""
import functools
import math

import numpy as np
import pytest

from tensor_engine import ADAM, SGD, Graph, derive_for
from tensor_engine.assumptions import DataLaw
from tensor_engine.objectives import MSE
from tensor_engine.validate import measure_first_step
from tests.step_constants_cases import hashed_seeds, predict, sampling_sds

SEED_BLOCK = 47                     # `hashed_seeds` block of this file
BASE = {"width": 256, "in": 64, "classes": 10}
DATA = DataLaw(gaussian_target_rms=1.0)
GROUPS = {"both": ["W1", "W2"], "W1": ["W1"], "W2": ["W2"]}
OPTIMIZERS = {"sgd": SGD, "adam": ADAM}
SEEDS = 400
FRO_SEEDS = 100                     # per batch of the sign step's size, whose seed spread is ~0.1 %
# allowances on top of the seeds' k SE: the function-space RMS reads ratios of expectations (stated
# `first_step_coherence_ratios`) and its logit moment the full width n behind ReLU', not the effective n (E f'^2)^2 /
# E f'^4 = n / 2 (not derived): SGD within 8 % of execution at this width, W1 (behind ReLU' twice) 10 %, Adam 4 %; a sign
# step's size is exact
RMS_BUDGET = {("sgd", "both"): 0.08, ("sgd", "W1"): 0.10, ("sgd", "W2"): 0.08,
              ("adam", "both"): 0.04, ("adam", "W1"): 0.04, ("adam", "W2"): 0.04}
FRO_BUDGET = 0.01


def _mlp(bias: bool = False) -> Graph:
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("width", width=1), "W1")
    h = g.act(g.bias(h, "b", dims=h.dims, zero_init=True) if bias else h, "relu", name="act")
    g.loss(g.linear(h, g.dim("classes"), "W2"), MSE)
    return g


@functools.cache
def _measured(optimizer: str, batch: int = 1, seeds: int = SEEDS, bias: bool = False):
    g = _mlp(bias)
    derivation = derive_for(g, OPTIMIZERS[optimizer], init_independent_of=("depth",))
    return [measure_first_step(g, OPTIMIZERS[optimizer], BASE, {}, batch=batch, seq=1, seed=s, derivation=derivation,
                               data=DATA, groups=GROUPS)
            for s in hashed_seeds(seeds, SEED_BLOCK)]


def _root_mean_square(values) -> tuple[float, float]:
    """sqrt of the mean of squared per-seed readings, and its delta-method standard error."""
    sq = np.square(np.asarray(values, dtype=float))
    mean = float(sq.mean())
    return math.sqrt(mean), float(sq.std(ddof=1)) / math.sqrt(len(sq)) / (2 * math.sqrt(mean))


def _within(predicted: dict, measured: dict, budget: dict, seeds: int = SEEDS) -> list:
    k = sampling_sds(seeds, len(predicted))
    failures = []
    for key, value in predicted.items():
        root, se = measured[key]
        if k * se / root > budget[key]:
            failures.append((key, "underpowered: raise the seeds"))
        elif abs(value / root - 1) > budget[key] + k * se / root:
            failures.append((key, "off", value / root))
    return failures


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_the_function_space_rms_of_each_group_and_both_layers(optimizer):
    """Both layers together: the cross term 2 E <df_2, df_1> > 0 is a third of E|df|^2 here; without it SGD's RMS reads
    0.81 of execution. Adam's W2 alone read sqrt 2 high from its sign step's size."""
    sc = predict(_mlp(), OPTIMIZERS[optimizer], BASE, {}, 1, 1, data=DATA)
    predicted = {(optimizer, name): sc.function_space(set(params))["rms"] for name, params in GROUPS.items()}
    measured = {(optimizer, name): _root_mean_square([m.rms[name] for m in _measured(optimizer)]) for name in GROUPS}
    assert not _within(predicted, measured, RMS_BUDGET)


@pytest.mark.parametrize("batch", [1, 2, 16])
def test_the_sign_step_counts_the_entries_of_zero_mass(batch):
    """||Sign G||_F^2 = Sum_ij P(G_ij != 0) = Sum_ij 1 - (1 - (1 - q_delta)(1 - q_x))^K over K uses, ReLU zeroing half
    of W2's columns and half of W1's rows at each use (at one use sqrt 2 high when either zero mass was dropped; at 16
    uses 1/sqrt 2 low when a row's zeros were read as one use's; a bias, of constant input, likewise)."""
    sc = predict(_mlp(bias=True), ADAM, BASE, {}, batch, 1, data=DATA)
    predicted = {key: sc.params[key].step_fro for key in (("W1", 0), ("b", 0), ("W2", 0))}
    measured = {key: _root_mean_square([m.step_fro[key] for m in _measured("adam", batch, FRO_SEEDS, bias=True)])
                for key in predicted}
    assert not _within(predicted, measured, dict.fromkeys(predicted, FRO_BUDGET), FRO_SEEDS)
