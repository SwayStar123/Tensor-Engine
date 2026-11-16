"""The exponents `claims/adam_sde_limit.py` proves for the executed Adam step are the ones `sde.schedule` derives."""
import pytest

from tensor_engine.calculus import Elementwise
from tensor_engine.claims import ADAM_SDE_LIMIT_CLASSES, ADAM_SDE_LIMIT_DECAY
from tensor_engine.exponents import Mono
from tensor_engine.sde import TrainingScale, schedule

HORIZON = Mono.of(batch=1, tokens=-1)      # h = B/D = 1/K


@pytest.mark.parametrize("memory", ["fixed", "hybrid", "slow"])
def test_schedule_matches_the_proved_exponents(memory):
    """The claims hold at a frozen parameter and the weak force for every memory class (any beta schedule with beta2 >=
    bmin > 0): `sde.schedule` derives the same exponents and, under the default Gaussian innovations, cites them."""
    # base betas (1/2, 1/2): fixed memory's filter factor sqrt(3) keeps its state noise dominated (A/sigma 0.87)
    exps = schedule(Elementwise(memory_class=memory), TrainingScale.weak_force(), betas=(0.5, 0.5))
    assert exps.lr == ADAM_SDE_LIMIT_CLASSES.exponent(horizon=HORIZON)[0] == Mono.of(batch="1/2", tokens="-1/2")
    assert exps.weight_decay_decoupled == ADAM_SDE_LIMIT_DECAY.exponent(horizon=HORIZON)[0] == HORIZON
    (cited,) = [item for item in exps.assumes if item.name == "iid Gaussian innovations, frozen parameter"]
    assert ADAM_SDE_LIMIT_CLASSES.name in cited.statement and ADAM_SDE_LIMIT_DECAY.name in cited.statement


def test_adam_reads_the_limit_claims():
    names = {claim.name for claim in Elementwise().response_claims}
    assert {claim.name for claim in (ADAM_SDE_LIMIT_CLASSES, ADAM_SDE_LIMIT_DECAY)} <= names
    assert "adam_sde_limit_column_sums" in names
