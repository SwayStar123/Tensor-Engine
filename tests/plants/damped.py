"""Plants of the eps recorder (`tensor_engine.damped`) and the optimizer checking each step's recorded uses of eps
against its transform's declared damped quantities (`torch_optim.EngineOptimizer._keep_damped`)."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from tensor_engine import ADAM, MUON, Mono
from tensor_engine.assumptions import CANCELLATION_RESOLUTION
from tensor_engine.damped import REUSED, Recording, consumed, recording
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import cancelled
from tests.plants import guards
from tests.plants.refusals_6 import _group


def _recorded(operand: torch.Tensor, quantity="planted", rows: bool = False) -> Recording:
    with recording() as found:
        consumed(1e-8, quantity, operand, rows=rows)
    return found


def _row_size(stored_rows: int):
    """The first row's size of a row-keyed use on a ``stored_rows`` x 4 operand (one row: no row coordinates)."""
    ((_, sizes),) = _recorded(torch.ones(stored_rows, 4), rows=True).events
    return sizes.size(slice(0, 1))


DAMPED = ADAM.transform.damping[0]
SIZES = _recorded(torch.ones(3, 4), DAMPED).events[0][1]


def _kept(events, transform=ADAM.transform):
    """`_keep_damped` of one Adam group's step whose recorded uses are ``events``, its transform ``transform``."""
    optimizer = EngineOptimizer([_group()], record_damping=True)
    group = {**optimizer.param_groups[0], "transform": transform}
    return optimizer._keep_damped(group, group["params"][0], Recording(events=list(events)))


TWICE = SimpleNamespace(damping=(DAMPED, DAMPED), shifted_quantities=())     # one quantity declared twice

def _cancelled(remainder: Mono):
    """`cancelled` of a parameter stating `CANCELLATION_RESOLUTION`, its eps sized at n^-1/2, whose gradient's
    remainder reads ``remainder``."""
    sized = Mono.of(width="-1/2")
    d = SimpleNamespace(param_stated={"w": (CANCELLATION_RESOLUTION,)},
                        params={"w": SimpleNamespace(eps_gradient=sized, grad=sized, cancels=False, remainder=None)})
    grads = SimpleNamespace(params={"w": SimpleNamespace(cancels=True, remainder=remainder)})
    return cancelled(d, grads, "w")


PLANTS = {
    "tensor_engine.damped:Sizes.size": guards(_row_size, (2,), [(1,)]),
    "tensor_engine.damped:consumed": guards(lambda quantity: _recorded(torch.ones(3, 4), quantity), ("planted",),
                                            [(None,)]),
    "tensor_engine.validate:cancelled": guards(_cancelled, (Mono.of(width="-3/2"),), [(Mono.of(width="-1/2"),)]),
    "tensor_engine.torch_optim:EngineOptimizer._keep_damped": guards(
        _kept, ([(DAMPED, SIZES)],), [
            ([(DAMPED, SIZES)], TWICE), ([(MUON.transform.damping[0], SIZES)],), ([],),
            ([(DAMPED, SIZES), (DAMPED, REUSED)],), ([(DAMPED, REUSED)],)], UnsupportedMeasurementError),
}
