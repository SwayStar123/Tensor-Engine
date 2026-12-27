"""The loss gradient's target mean summed coherently over a linear chain's uses at random logits
(`step_constants.Population`, `Linear._population`): the first-step gains against execution (`validate.measure_first_step`,
float64, hashed seeds), and without it."""
import functools

import pytest

from tensor_engine import ADAM, MUON, SGD, Graph, derive_for
from tensor_engine.assumptions import TARGET_MEAN_COHERENCE
from tensor_engine.graph import DENSE
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.linear import Linear
from tensor_engine.step_constants import FirstStepRefused
from tensor_engine.validate import measure_first_step
from tests.first_step_graphs import BATCH, SEQ
from tests.step_constants_cases import assert_gains_within, hashed_seeds, predict

SEED_BLOCK = 31                     # `hashed_seeds` block of this file
OPTIMIZERS = {"adam": ADAM, "sgd": SGD}
# allowances on top of the seeds' k SE (`assert_gains_within`): SGD 3 % (each map within 1.5 % at 300 seeds, findings
# 2026-12-13); Adam the 15 % model error the step constants allow an MLP's sign gains (`step_constants` docstring)
BUDGETS, SEEDS = {"adam": 0.15, "sgd": 0.03}, {"adam": 120, "sgd": 960}
BASE = {"feats": 16, "classes": 8, "d0": 32, "d1": 32}


def _chain(maps: int) -> Graph:
    """x -> W_0 -> ... -> W_out over ``maps`` Gaussian maps at the default readout (logit RMS 1)."""
    g = Graph()
    h = g.input("x", g.dim("feats"), encoding=DENSE)
    for i in range(maps - 1):
        h = g.linear(h, g.dim(f"d{i}", width=1), f"W_{i}")
    g.loss(g.linear(h, g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g


@functools.cache
def _measured(optimizer: str, maps: int):
    g = _chain(maps)
    derivation = derive_for(g, OPTIMIZERS[optimizer], init_independent_of=("depth",))
    return [measure_first_step(g, OPTIMIZERS[optimizer], BASE, {}, batch=BATCH, seq=SEQ, seed=s, derivation=derivation,
                               groups={"all": list(g.params)})
            for s in hashed_seeds(SEEDS[optimizer], SEED_BLOCK)]


@pytest.mark.parametrize("maps", (1, 2, 3))
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_a_linear_chain_at_random_logits_sums_its_target_mean_over_the_uses(optimizer, maps):
    """Every map's gain within its budget, the target mean's coherent part stated (without it SGD's read 0.66-0.69 of
    the measurement at two maps)."""
    sc = predict(_chain(maps), OPTIMIZERS[optimizer], BASE, {}, BATCH, SEQ)
    assert TARGET_MEAN_COHERENCE in sc.stated
    assert_gains_within(sc, _measured(optimizer, maps), lambda key: True, lambda key: BUDGETS[optimizer])


@pytest.mark.parametrize("optimizer, off", (("sgd", ("W_0", "W_out")), ("adam", ("W_out",))))
def test_the_gain_gate_catches_the_target_mean_read_independent(monkeypatch, optimizer, off):
    """Mutant: no coherent part: the gains leave their band."""
    measured = _measured(optimizer, 2)
    monkeypatch.setattr(Linear, "_population", lambda *args: 0.0)
    with pytest.raises(AssertionError) as caught:
        assert_gains_within(predict(_chain(2), OPTIMIZERS[optimizer], BASE, {}, BATCH, SEQ), measured,
                            lambda key: True, lambda key: BUDGETS[optimizer])
    assert all(f"('{name}', 0), 'off'" in str(caught.value) for name in off)


def test_a_spectral_step_on_the_coherent_target_mean_is_refused():
    """Muon reads its draw's i.i.d. entries, not the coherent part's low rank (`coherent_mean`)."""
    with pytest.raises(FirstStepRefused, match="rank at most the classes'"):
        predict(_chain(2), MUON, BASE, {}, BATCH, SEQ)
