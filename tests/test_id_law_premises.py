"""The token-id premises: `FIXED_ID_LAW` states a lookup's per-row constants hold while the sweep keeps one id law
(checked by `validate.fixed_id_law` on the declared laws), `ROW_MEMORY` that a lookup's batch and duration factors
and statistics follow the dense law, `ROW_STEP_HITS` that its per-step gradient does (checked by `validate.row_memory`
and `validate.row_step_hits` from the declared law); each is attached only where it is read, and the three readers
of a lookup's batch law agree."""
from fractions import Fraction

import numpy as np
import pytest

from tensor_engine import ADAM, LION, SGD, derive_for, parameterize
from tensor_engine.assumptions import FIXED_ID_LAW, ROW_MEMORY, ROW_STEP_HITS, UNIFORM_GROWTH, DataLaw, Rung
from tensor_engine.compounding import exponents
from tensor_engine.model_zoo import models as M
from tensor_engine.precision.range import Kind, Regime, stored_tensors
from tensor_engine.sde import TrainingScale
from tensor_engine.validate import ShippedModel, SweepRun, fixed_id_law, row_memory, row_step_hits

VOCAB = 64
TRAINING = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))


def _zipf(size: int, s: float = 1.2) -> DataLaw:
    law = np.arange(1, size + 1) ** -s
    return DataLaw(tokens=tuple(map(float, law / law.sum())))


UNIFORM, ZIPF = DataLaw(tokens=(1 / VOCAB,) * VOCAB), _zipf(VOCAB)


def test_each_premise_is_checked_by_its_function():
    assert FIXED_ID_LAW.rung is ROW_MEMORY.rung is ROW_STEP_HITS.rung is Rung.CHECKABLE
    assert fixed_id_law.checks == (FIXED_ID_LAW.name,) and row_memory.checks == (ROW_MEMORY.name,)
    assert row_step_hits.checks == (ROW_STEP_HITS.name,)


def test_a_fixed_table_states_the_fixed_law_and_a_growing_one_the_uniform_growth():
    fixed, grows = derive_for(M.lookup_mlp(vocab_grows=False), ADAM), derive_for(M.lookup_mlp(vocab_grows=True), ADAM)
    assert FIXED_ID_LAW in fixed.stated and UNIFORM_GROWTH not in fixed.stated
    assert UNIFORM_GROWTH in grows.stated and FIXED_ID_LAW not in grows.stated


def _transformer():
    return ShippedModel(derive_for(M.transformer(), ADAM), ADAM)


def test_the_fixed_law_check_confirms_one_law_and_refutes_two():
    d = _transformer()
    same = fixed_id_law(d, {"base": ZIPF, "wide": ZIPF})
    assert same.confirmed and list(same.margins) == ["embed"]
    mixed = fixed_id_law(d, {"base": ZIPF, "wide": UNIFORM})
    assert mixed.refuted == ("embed",) and "wide" in mixed.failures["embed"]


def test_an_undeclared_token_law_leaves_the_fixed_law_unmeasured():
    found = fixed_id_law(_transformer(), {"base": ZIPF, "wide": DataLaw()})
    assert found.unmeasured == {"embed": "no token law declared at wide"} and not found.margins
    assert fixed_id_law(_transformer()).unmeasured == {"embed": "the sweep's token laws are not declared"}


def test_the_fixed_law_check_needs_two_sizes():
    with pytest.raises(ValueError, match="at least 2 sizes"):
        fixed_id_law(_transformer(), {"base": ZIPF})


def _memory(law, runs, optimizer=ADAM, positions=False, check=row_memory):
    d = derive_for(M.lookup_mlp(vocab_grows=False, positions=positions), optimizer)
    return check(ShippedModel(d, optimizer, data=law), runs)


def test_row_memory_margins_are_the_least_read_rows_expected_hits():
    """Zipf 1.2 over 64 ids: one margin per run, the fewer of the memory's and the run's hits of the rarest row."""
    p = min(ZIPF.tokens)
    found = _memory(ZIPF, (SweepRun(512, 0.95, 10 ** 6), SweepRun(128, 0.95, 10 ** 6)))
    assert found.margins["embed"] == pytest.approx((512 * p / 0.05, 128 * p / 0.05))
    assert found.confirmed


def test_row_memory_fires_on_a_rare_row_and_on_a_short_run():
    rare = _memory(ZIPF, (SweepRun(8, 0.5, 10 ** 6),))
    assert rare.refuted == ("embed",) and "normalising statistic's memory" in rare.failures["embed"]
    short = _memory(UNIFORM, (SweepRun(4096, 0.999, 16),))
    assert short.refuted == ("embed",) and "the run" in short.failures["embed"]


def test_only_a_step_linear_in_the_gradient_drops_the_memory_term():
    """SGD adds a rare row's hits as they come; Lion's sign of its momentum needs many hits per momentum memory, as
    Adam's v does."""
    run = (SweepRun(8, 0.5, 10 ** 6),)
    sgd = _memory(ZIPF, run, SGD)
    assert sgd.margins["embed"] == pytest.approx((10 ** 6 * min(ZIPF.tokens),)) and sgd.confirmed
    assert _memory(ZIPF, run, LION).refuted == _memory(ZIPF, run).refuted == ("embed",)


def test_row_memory_without_a_declared_law_or_runs_is_unmeasured():
    assert _memory(DataLaw(), (SweepRun(8, 0.5, 10),)).unmeasured == {"embed": "no token law declared"}
    assert _memory(ZIPF, ()).unmeasured == {"embed": "no run declared"}


def test_a_position_table_states_no_row_memory():
    """Every example reads every position row: its batch law is the dense one without the premise."""
    d = derive_for(M.lookup_mlp(vocab_grows=False, positions=True), ADAM)
    rules = parameterize(d, ADAM, training=TRAINING)
    assert ROW_MEMORY in rules["embed"].assumes and ROW_MEMORY not in rules["pos_embed"].assumes
    assert set(_memory(ZIPF, (SweepRun(4096, 0.9, 10 ** 6),), positions=True).margins) == {"embed"}


@pytest.mark.parametrize("grows", [False, True], ids=["fixed", "growing"])
def test_parameterize_compounding_and_range_agree_on_a_lookups_batch_law(grows):
    """All three read the token table at the dense batch law: its lr's batch and token factors are the hidden layer's
    and its v's clock is parameterize's, under `ROW_MEMORY`; range's per-step gradient times compounding's clock is
    compounding's flush gradient, under `ROW_STEP_HITS`; without training none states either premise."""
    d = derive_for(M.lookup_mlp(vocab_grows=grows), ADAM)
    rules = parameterize(d, ADAM, training=TRAINING)
    embed, hidden = rules["embed"], rules["W_h"]
    assert ROW_MEMORY in embed.assumes and ROW_MEMORY not in hidden.assumes
    assert all(embed.lr.get(axis) == hidden.lr.get(axis) != 0 for axis in ("batch", "tokens"))
    assert not {ROW_MEMORY, ROW_STEP_HITS} & set(parameterize(d, ADAM)["embed"].assumes)
    compounded = exponents(d, ADAM, training=TRAINING)["embed"]
    assert compounded.freeze == embed.one_minus_beta2 and ROW_STEP_HITS in compounded.assumes
    stored, stated = stored_tensors(d, ADAM, training=TRAINING)
    gradient = next(t for t in stored if t.param == "embed" and t.kind is Kind.GRADIENT and t.regime is Regime.TRAINED)
    assert compounded.flush == gradient.rms + compounded.freeze * Fraction(1, 2)
    assert gradient.rms.get("batch") == Fraction(-1, 2) and ROW_STEP_HITS in gradient.assumes
    assert ROW_MEMORY not in gradient.assumes and {ROW_MEMORY, ROW_STEP_HITS} <= set(stated)
    v = [t for t in stored if t.param == "embed" and t.kind is Kind.SECOND_MOMENT]
    assert v and all(ROW_MEMORY in t.assumes and ROW_STEP_HITS not in t.assumes for t in v)
    step = next(t for t in stored if t.param == "embed" and t.kind is Kind.UPDATE)
    assert {ROW_MEMORY, ROW_STEP_HITS} <= set(step.assumes)


def test_row_step_hits_reads_one_step_whatever_the_optimizer():
    """The stored per-step gradient needs many hits per step, step_tokens p, for SGD as for Adam; the memory does not
    help (`ROW_MEMORY` holds at both runs)."""
    runs = (SweepRun(4096, 0.999, 10 ** 9), SweepRun(64, 0.999, 10 ** 9))
    p = min(ZIPF.tokens)
    for optimizer in (SGD, ADAM):
        found = _memory(ZIPF, runs, optimizer, check=row_step_hits)
        assert found.margins["embed"] == pytest.approx((4096 * p, 64 * p))
        assert found.refuted == ("embed",) and "one step" in found.failures["embed"]
        assert _memory(ZIPF, runs, optimizer).confirmed
