"""First-step gains against float64 execution (`validate.measure_first_step`): a graph with two loss inputs
(`step_constants` composing their summed cotangents, each loss input on its own targets), and a readout over more
classes than uses."""
import numpy as np
import pytest

from tensor_engine import ADAM, SGD, derive_for, parameterize
from tensor_engine.assumptions import SUMMED_LOSS_COTANGENTS, DataLaw
from tensor_engine.objectives import MSE
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of, measure_first_step
from tests.first_step_mhc_cases import BATCH, SEQ, SEEDS, _misses
from tests.step_constants_cases import LOOKUP_READOUT_BASE, TWO_HEADS_BASE, hashed_seeds, lookup_readout, two_heads

SEED_BLOCK = 11
DATA = DataLaw(gaussian_target_rms=1.0)
CASES = {"disjoint": (False, None), "shared": (True, None), "shared_mse": (True, MSE)}


@pytest.mark.parametrize("name, optimizer", [("adam", ADAM), ("sgd", SGD)])
@pytest.mark.parametrize("case", CASES)
def test_two_loss_inputs_first_step_gains_match_execution(case, name, optimizer):
    """Every parameter's predicted gain within its budget of the measured one (`first_step_mhc_cases._misses`); the
    summed-cotangent assumption stated exactly where the two losses' cotangents meet (a shared trunk). At these logits
    (RMS 0.63) the population overlap that assumption drops is under 1% of W_h's gain (the review's estimate, not
    measured): the test does not validate it."""
    shared, second = CASES[case]
    graph = two_heads(shared) if second is None else two_heads(shared, second)
    derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
    model = GraphModel(graph, derivation, parameterize(derivation, optimizer),
                       Shape(TWO_HEADS_BASE, _ratios_of({"width": 1}), {}))
    predicted = step_constants(model, optimizer, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS, data=DATA)
    runs = [measure_first_step(graph, optimizer, TWO_HEADS_BASE, {"width": 1}, batch=BATCH, seq=SEQ, seed=seed,
                               derivation=derivation, data=DATA).gain
            for seed in hashed_seeds(SEEDS, SEED_BLOCK)]
    measured = {key: np.array([run[key] for run in runs]) for key in runs[0]}
    assert measured.keys() == predicted.params.keys()
    assert not _misses(case, name, predicted, measured=measured)
    assert (SUMMED_LOSS_COTANGENTS in predicted.rules_stated) == shared


@pytest.mark.xfail(strict=True, reason="findings 2026-12-13 'The readout's sign gain misreads a one-hot cotangent summed "
                   "over few uses' (todo O17 (j)): predicted / measured 1.32 at V = 64, K = 8")
def test_a_readout_over_more_classes_than_uses_first_step_gain_matches_execution():
    """Adam's readout gain with V = 64 classes over K = 8 uses: its gradient's row scale is a binomial mixture over the
    row's targets, which the rule reads from moments."""
    graph = lookup_readout()
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM),
                       Shape(LOOKUP_READOUT_BASE, _ratios_of({"width": 1}), {}))
    predicted = step_constants(model, ADAM, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)
    runs = [measure_first_step(graph, ADAM, LOOKUP_READOUT_BASE, {"width": 1}, batch=BATCH, seq=SEQ, seed=seed,
                               derivation=derivation).gain
            for seed in hashed_seeds(SEEDS, 7)]
    assert not _misses("lookup_readout", "adam", predicted, measured={key: np.array([run[key] for run in runs])
                                                                      for key in runs[0]})
