"""A change row sums one part per stepped class (`validate.class_meetings`): where a part sits below the row, where it
meets the leading parts rests on their classes' base constants, so the row is undetermined, not compared; a first
step reads its built shares at the init gradient (`validate.FIRST_STEP_GRADIENT`)."""
from functools import cache

from tensor_engine import ADAM, derive_for
from tensor_engine.assumptions import GradientScale
from tensor_engine.model_zoo import models
from tensor_engine.validate import class_meetings, conformance, first_step_reading

RATIOS = (1, 2, 4)


@cache
def _derivation():
    return derive_for(models.topk_moe(False), ADAM)


def test_a_first_step_reads_the_gates_input_change_at_the_init_gradients_built_share():
    """In training the gate's input change is built through its transpose at a width-flat share, so the upstream
    classes' parts of the gate's change tie its own (not met); a first step reads the init gradient, whose share falls
    as n^-1/2, so those parts sit half a power below the gate's own (met, naming them)."""
    d = _derivation()
    assert first_step_reading(d, ADAM)[1].assumptions.gradient_scale == GradientScale.INIT
    assert ("delta", "gate") not in class_meetings(d, "width", RATIOS)
    met = class_meetings(d, "width", RATIOS, ADAM)["delta", "gate"]
    assert all(f"{name} (" in met for name in ("embed", "ln")) and "gate (" not in met, met


def test_a_row_with_a_part_below_it_is_undetermined_not_lost():
    """Measured, the first step's gate row is undetermined for its class parts, not compared, with no `Unresolved`
    kind (no run at other sizes reads it, so its coverage is not lost); the embedding's row, which only its own class
    moves, is compared."""
    kwargs = dict(ratios=(2, 4, 8), base={"vocab": 16, "d_model": 16, "ff": 16, "experts": 1, "topk": 1}, seeds=4)
    checks = {(c.quantity, c.name): c for c in conformance(models.topk_moe(False), ADAM, "width", **kwargs)}
    met, own = checks["delta", "gate"], checks["delta", "embed"]
    assert met.undetermined.startswith("its class parts meet at no derived size along width") and not met.unresolved
    assert own.undetermined is None
