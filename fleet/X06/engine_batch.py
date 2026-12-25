"""F200-X06: the engine's batch exponents at a fixed number of examples, matched horizon (as tests' `_schedule`)."""
import sys

sys.path.insert(0, ".")
import tensor_engine as te
from tensor_engine.calculus import Elementwise, Identity
from tests import references as ref
from tests.test_optimizer_references import QUANTITIES, SCALE

CASES = {
    "sgd_plain": lambda: Identity(memory_class="fixed"),
    "rmsprop_eps_in_root": lambda: Elementwise(power=2),
    "ademamix": lambda: te.ADEMAMIX.transform,
    "normuon": lambda: te.NORMUON.transform,
    "adafactor": lambda: te.ADAFACTOR.transform,
    "adam_mini": lambda: te.ADAM_MINI.transform,
    "mars": lambda: te.MARS.transform,
}
for name, build in CASES.items():
    try:
        result = ref.at_matched_horizon(build(), SCALE)
        print(name, {q: str(getattr(result, q)) for q in QUANTITIES})
    except Exception as error:
        print(name, "REFUSED", type(error).__name__, str(error)[:300])
