"""A first step's function-space constants (`StepConstants.function_space`) and sign-step sizes against the shipped
execution (`validate.measure_first_step`, float64, hashed seeds) on y = W2 f(W1 x) under a squared error, the blind
check's model (`experiments/blind_step_constants.py`, exact closed forms at widths 256-4096) at a cheap size.

* Layers driven by the same loss gradient add coherently: E |dy_1 + dy_2|^2 exceeds E |dy_1|^2 + E |dy_2|^2 by
  2 E <dy_1, dy_2>, a readout's (identity Jacobian) included. Read as the paired cross share
  1 - (E |dy_1|^2 + E |dy_2|^2) / E |dy_1 + dy_2|^2 over the same seeds, whose sampling error is far below the
  per-group RMS's.
  Two readouts writing disjoint logits do not overlap (within the W2 RMS budget; the overlap would add 22%).
* A sign step has one unit entry per nonzero gradient entry: E ||sign G||_F^2 = Sum P(G_ij != 0), which an atom at 0 of
  the input (relu, dropout) or of the backward signal (relu', the dropout mask) lowers.

Budget: the cross share within 15% (relative; the readings' finite-width model error at this size is 5%) and the step
norms within 2% (exact in expectation, the root's Jensen gap below 0.5% here), the W2 function-space RMS within 10%,
each plus the sampling margin (`sampling_sds`; the cross share's standard error by a fixed-seed bootstrap)."""
import math

import numpy as np
import pytest

from tensor_engine import ADAM, SGD, Graph, derive_for
from tensor_engine.assumptions import DataLaw
from tensor_engine.objectives import MSE
from tensor_engine.validate import measure_first_step
from tests.step_constants_cases import hashed_seeds, predict, sampling_sds

BASE = {"width": 128, "in": 32, "classes": 10}
DATA = DataLaw(gaussian_target_rms=1.0)
SEEDS = 200
SEED_BLOCK = 9      # `hashed_seeds` block, distinct from the other first-step tests'
GROUPS = {"both": ["W1", "W2"], "W1": ["W1"], "W2": ["W2"]}


def _graph(between: str) -> Graph:
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("width", width=1), "W1")
    h = g.dropout(h, 0.25, "drop") if between == "dropout" else g.act(h, "relu" if between == "heads" else between,
                                                                          name="act")
    if between == "heads":      # two readouts writing disjoint halves of the logits
        half = g.dim("half")
        g.loss(g.concat([g.linear(h, half, "W2"), g.linear(h, half, "W3")], (g.dim("classes"),), "cat"), MSE)
    else:
        g.loss(g.linear(h, g.dim("classes"), "W2"), MSE)
    return g


def _run(between, optimizer, groups=GROUPS):
    g = _graph(between)
    base = {**BASE, "half": BASE["classes"] // 2} if between == "heads" else BASE
    sc = predict(g, optimizer, base, {"width": 1.0}, 1, 1, data=DATA)
    d = derive_for(g, optimizer, init_independent_of=("depth",))
    ms = [measure_first_step(g, optimizer, base, {"width": 1.0}, batch=1, seq=1, seed=s, data=DATA, derivation=d,
                             groups=groups) for s in hashed_seeds(SEEDS, SEED_BLOCK)]
    return sc, ms


def _within(predicted, measured, se, tolerance, comparisons):
    k = sampling_sds(SEEDS, comparisons)
    assert k * se < tolerance, ("underpowered: raise the seeds", k * se, tolerance)
    assert abs(predicted / measured - 1) <= tolerance + k * se, (predicted, measured, se)


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_layers_stepped_together_add_their_aligned_changes_coherently(optimizer):
    sc, ms = _run("relu", optimizer)
    rms = {k: np.array([m.rms[k] ** 2 for m in ms]) for k in GROUPS}

    def share(i):
        return 1 - (rms["W1"][i].mean() + rms["W2"][i].mean()) / rms["both"][i].mean()
    rng = np.random.default_rng(0)
    se = float(np.std([share(rng.integers(0, SEEDS, SEEDS)) for _ in range(1000)]))
    measured = share(np.arange(SEEDS))
    engine = {k: sc.function_space(set(names))["rms"] ** 2 for k, names in GROUPS.items()}
    _within(1 - (engine["W1"] + engine["W2"]) / engine["both"], measured, se / measured, 0.15, 1)


@pytest.mark.parametrize("between", ["relu", "dropout"])
def test_a_sign_step_has_one_unit_entry_per_nonzero_gradient_entry(between):
    sc, ms = _run(between, ADAM)
    for key, p in sc.params.items():
        values = np.array([m.step_fro[key] for m in ms])
        _within(p.step_fro, values.mean(), values.std() / math.sqrt(SEEDS) / values.mean(), 0.02, len(sc.params) + 1)
    values = np.array([m.rms["W2"] ** 2 for m in ms])
    se = values.std() / math.sqrt(SEEDS) / values.mean() / 2
    _within(sc.function_space({"W2"})["rms"], math.sqrt(values.mean()), se, 0.10, len(sc.params) + 1)


def test_readouts_of_disjoint_logits_add_no_overlap():
    sc, ms = _run("heads", SGD, {"heads": ["W2", "W3"]})
    values = np.array([m.rms["heads"] ** 2 for m in ms])
    se = values.std() / math.sqrt(SEEDS) / values.mean() / 2
    _within(sc.function_space({"W2", "W3"})["rms"], math.sqrt(values.mean()), se, 0.10, 1)
