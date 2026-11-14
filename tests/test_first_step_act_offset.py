"""`Act.first_step` on a shifted input against the executed path: a sigmoid gate sigmoid(W_a x + 4) (a decay gate's bias
toward long memory) multiplying values, read out (`validate.measure_first_step`, float64, hashed seeds). The gate's
moments and backward factor are read over its input's law N(mean, var), the mean the offset derives (`Stat.along`)."""
import functools

import pytest

from tensor_engine import ADAM, SGD, Graph, derive_for
from tensor_engine.graph import DENSE
from tensor_engine.primitives import act
from tensor_engine.validate import measure_first_step
from tests.step_constants_cases import assert_gains_within, hashed_seeds, predict

BASE = {"d": 128, "heads": 8, "dv": 8, "hv": 64, "classes": 16}
BATCH, SEQ, SEEDS = 4, 16, 48
SEED_BLOCK = 21                     # `hashed_seeds` block of this file
OFFSET = 4.0
# the model error of a gain: the readout's logit-following share of the output gradient, which gradient independence
# drops (measured 4% low under Adam, 7% under SGD on the readout; the gate's map within 5%)
GAIN_BUDGET = 0.10
OPTIMIZERS = {"adam": ADAM, "sgd": SGD}


def gate():
    """v times sigmoid(W_a x + OFFSET) per head, each map of its own pre-normed input."""
    g = Graph()
    d, heads, dv = g.dim("d", width=1), g.dim("heads", width=1), g.dim("dv")

    def source(name):
        return g.norm(g.input(f"x_{name}", d, encoding=DENSE), f"n_{name}", gain=False)
    a = g.act(g.offset(g.linear(source("a"), (heads,), "W_a"), "o", value=OFFSET), "sigmoid", "decay")
    v = g.linear(source("v"), (heads, dv), "W_v")
    y = g.mul(g.expand(a, (heads, dv), "ea", new=(1,)), v, "gated")
    g.loss(g.linear(g.reshape(y, (g.dim("hv", width=1),), "merge"), g.dim("classes"), "W_out"))
    return g


@functools.cache
def measured(optimizer):
    g = gate()
    derivation = derive_for(g, OPTIMIZERS[optimizer], init_independent_of=("depth",))
    return [measure_first_step(g, OPTIMIZERS[optimizer], BASE, {}, batch=BATCH, seq=SEQ, seed=s, derivation=derivation)
            for s in hashed_seeds(SEEDS, SEED_BLOCK)]


def within_budget(optimizer):
    sc = predict(gate(), OPTIMIZERS[optimizer], BASE, {}, BATCH, SEQ)
    assert_gains_within(sc, measured(optimizer), lambda key: True, lambda key: GAIN_BUDGET)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_a_shifted_gate_matches_the_executed_first_step(optimizer):
    within_budget(optimizer)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_the_gain_gate_catches_the_gate_read_at_a_zero_mean_input(optimizer, monkeypatch):
    """Mutant: the gate's input read as zero-mean of its RMS (the rule before it read the mean): W_a's gain 3.3x
    (Adam) and 10x (SGD) the measurement, the others' 0.4-0.6x."""
    monkeypatch.setattr(act, "_input_mean", lambda op, x, sc: 0.0)
    with pytest.raises(AssertionError, match="off"):
        within_budget(optimizer)
