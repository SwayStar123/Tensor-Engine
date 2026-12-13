"""One step of the onset recurrence in the core, for the tests of its step rule."""
from tensor_engine import core, onset


def step_order(optimizer, param, geometry, mu, g, sized_by, eps_at, history=None):
    """The update order the core's `round` reads at gradient ``g`` after ``history``, the largest earlier gradient; an
    update above ``mu`` is read off the refusal that names it."""
    step = core.TimeParam(onset._time_step(optimizer, param, geometry, mu, sized_by, eps_at), 1, False, None)
    seen = {} if history is None else {("p", c): history for c in (0, 1)}
    state = core.TimeState(f"0 {core._orders(seen)} 0 0 0 0 0")
    try:
        after = core.time_round({"p": step}, 1, {} if g is None else {("p", c): g for c in (0, 1)}, (), state)
    except core.TimeOverstep as over:
        return over.updates[("p", 0)]
    return after.update.get(("p", 0))
