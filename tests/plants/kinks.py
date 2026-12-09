"""Plants of the kink check (`kinks.check_kinks`): an undeclared jump and a declared kink without one."""
from __future__ import annotations

import torch

from tensor_engine import kinks
from tests.plants import Plant

PLANTS = {
    "tensor_engine.kinks:check_kinks": (
        Plant(lambda: kinks.check_kinks(torch.relu, ()), lambda: kinks.check_kinks(torch.relu, (0.0,))),
        Plant(lambda: kinks.check_kinks(lambda x: torch.relu(x - 1 / 3), (0.0,)),       # off the scanned grid
              lambda: kinks.check_kinks(lambda x: torch.relu(x - 1 / 3), (1 / 3,))),
        Plant(lambda: kinks.check_kinks(torch.tanh, (0.0,)), lambda: kinks.check_kinks(torch.tanh, ()))),
}
