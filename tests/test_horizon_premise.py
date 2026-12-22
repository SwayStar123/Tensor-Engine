"""`onset.LOGARITHMIC_HORIZON` (the rules claim the training-scale limit; where onset's recurrence converges short of a
steady order, its horizon is stated) and `onset.change_through` (a later step's change rows read at the recurrence's
order there, not the steady one)."""
from fractions import Fraction
from functools import cache

import pytest

from tensor_engine import SGD, derive_for, parameterize, validate
from tensor_engine.model_zoo.models import mlp, readout_into_stack
from tensor_engine.onset import LOGARITHMIC_HORIZON, change_through, orders


def _horizons(rules) -> dict[str, tuple[str, ...]]:
    """By rule resting on the horizon, the deficits it states."""
    return {name: s.reasons for name, rule in rules.items() for s in rule.assumes if s.name == LOGARITHMIC_HORIZON.name}


@cache
def _stack():
    return derive_for(readout_into_stack(), SGD)


def test_a_change_onset_leaves_short_of_its_steady_order_states_its_horizon():
    """Plant: readout_stack under SGD converges to a fixed point a deficit below its steady orders (the zero-init
    writer's stream read at its init order). Every parameter reached rests on the horizon, each deficit the
    recurrence's own (steady over fixed point), and no other."""
    d = _stack()
    out, found = orders(d, SGD), _horizons(parameterize(d, SGD))
    short = {name for name in out.steady["update"] if out.first("update", name) is None}
    assert out.converged and short and found.keys() == short
    for name in short:
        deficit = out.steady["update"][name] - out.at("update", name, len(out.update))
        assert f"update of {name} short by {deficit}" in found[name]
    assert sum(s.name == LOGARITHMIC_HORIZON.name for s in d.stated) == 1


@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
def test_a_model_steady_at_a_fixed_step_gains_no_horizon(optimizer):
    """Clean: an MLP reaches every steady order at a fixed step."""
    from tensor_engine import ADAM
    opt = {"sgd": SGD, "adam": ADAM}[optimizer]
    d = derive_for(mlp(), opt)
    assert orders(d, opt).converged and not _horizons(parameterize(d, opt))


def test_the_release_dense_model_gains_no_horizon():
    """Clean: the release dense Llama has every stated tensor steady by step 2 (the DeepSeek and Kimi replicas'
    derivation goldens, `tests/golden/derivation/replica_*`, state none either)."""
    from experiments.release_models import release
    model = release("llama dense", cpu=True)
    assert model.rules and not _horizons(model.rules)


def test_conformance_past_step_one_reads_the_recurrence_at_the_measured_step():
    """A later step's change row is compared with onset's order through that step (`change_through`), which on
    readout_stack lies below the steady `Derivation.delta`."""
    ratios = (1, 2, 4)
    base = {"a": 16, "b": 16, "f": 16, "in": 16, "out": 16}
    d, rules, data, executed = validate.measure(readout_into_stack(), SGD, "outer", ratios, base, {"mid": 2}, batch=2,
                                                seq=1, seeds=2, step=3)
    checks = validate.compare(d.graph, d, "outer", ratios, data, rules, executed=executed)
    ray = {"outer": Fraction(1)}
    moved = 0
    for check in checks:
        if check.quantity == "delta" and not check.undetermined:
            order = change_through(d, SGD, check.name, 3).at(ray)
            assert check.engine == pytest.approx(float(order), abs=1e-9)
            moved += order != d.delta[check.name].at(ray)
    assert moved
