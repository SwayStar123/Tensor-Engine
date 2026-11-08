"""A tied head's own logit and other logits at init, measured at finite width against `Derivation.own_fractions`."""
import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Assumptions, derive_for, parameterize
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
from tests.tp_models import diluted_tied_head

pytestmark = pytest.mark.slow
BASE = {"vocab": 8, "d": 16}
RATIOS = (4, 16, 64, 256)
SEEDS = range(6)
BATCH, POSITIONS = 32, 32


def _fit(logs, ratios):
    return np.polyfit(np.log(ratios), logs, 1)[0]


def _measure(graph, derivation):
    """Per seed, log(own logit mean) and log(other logits RMS) at each width ratio."""
    rules = parameterize(derivation, ADAM)
    own, other = [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        tokens = torch.randint(BASE["vocab"], (BATCH, POSITIONS))
        is_own = torch.nn.functional.one_hot(tokens, BASE["vocab"]).bool()
        mine, rest = [], []
        for r in RATIOS:
            model = GraphModel(graph, derivation, rules, Shape(BASE, AxisRatios({"width": r}), {}))
            with torch.no_grad():
                logits = model(tokens)[0][0].double()
            mine.append(logits[is_own].mean().abs().log().item())   # E[own logit] is the coherent mean: no CLT remainder
            rest.append(logits[~is_own].pow(2).mean().sqrt().log().item())
        own.append(mine)
        other.append(rest)
    return np.array(own), np.array(other)


def _stat(logs):
    """Slope over the widest three ratios, its standard error over seeds, and its drift from the narrowest three
    (a bound on the finite-size bias still shrinking)."""
    wide = np.array([_fit(row[1:], RATIOS[1:]) for row in logs])
    narrow = np.array([_fit(row[:-1], RATIOS[:-1]) for row in logs])
    return wide.mean(), wide.std(ddof=1) / np.sqrt(len(wide)), abs(wide.mean() - narrow.mean())


CASES = {"default": None, "stability_only": Assumptions(desiderata=())}


@pytest.fixture(scope="module")
def measured():
    graph = diluted_tied_head()
    out = {}
    for name, assumptions in CASES.items():
        d = derive_for(graph, ADAM) if assumptions is None else derive_for(graph, ADAM, assumptions)
        f = d.own_fractions["head"]
        own, other = _measure(graph, d)
        out[name] = {"own": (f.coherent.get("width"), *_stat(own)), "other": (f.remainder.get("width"), *_stat(other))}
    return out


def _agrees(predicted, mean, se, drift):
    return abs(mean - float(predicted)) <= 3 * se + drift


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("stat", ("own", "other"))
def test_slope_matches_own_fraction(measured, name, stat):
    predicted, *rest = measured[name][stat]
    assert _agrees(predicted, *rest), (name, stat, float(predicted), rest)


@pytest.mark.parametrize("stat", ("own", "other"))
def test_slope_rejects_other_derivation(measured, stat):
    """The detector fires where the derivations differ."""
    for name, rival in (("default", "stability_only"), ("stability_only", "default")):
        predicted = measured[rival][stat][0]
        if predicted != measured[name][stat][0]:
            assert not _agrees(predicted, *measured[name][stat][1:]), (name, stat, float(predicted), measured[name][stat])
