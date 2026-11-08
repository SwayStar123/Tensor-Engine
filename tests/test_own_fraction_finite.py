"""A tied head's own logit and other logits at init, measured at finite width against `Derivation.own_fractions`."""
import numpy as np
import pytest
from scipy.optimize import curve_fit
import torch

from tensor_engine import ADAM, Assumptions, derive_for, parameterize
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
from tests.tp_models import diluted_tied_head

pytestmark = pytest.mark.slow
BASE = {"vocab": 32, "d": 16}
RATIOS = np.array([2, 4, 8, 16, 32, 64, 128, 256])
SEEDS = range(6)
BATCH, POSITIONS = 32, 32
CASES = {"default": None, "stability_only": Assumptions(desiderata=())}


def _measure(graph, derivation):
    """Per seed, log(mean own logit) and log(RMS other logits) at each width ratio."""
    rules = parameterize(derivation, ADAM)
    own, other = [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        tokens = torch.randint(BASE["vocab"], (BATCH, POSITIONS))
        is_own = torch.nn.functional.one_hot(tokens, BASE["vocab"]).bool()
        mine, rest = [], []
        for r in RATIOS:
            model = GraphModel(graph, derivation, rules, Shape(BASE, AxisRatios({"width": int(r)}), {}))
            with torch.no_grad():
                logits = model(tokens)[0][0].double()
            # No token mixing: the own logit takes one value per token. Its remainder has mean zero, so the mean over
            # tokens estimates the coherent mean C (noise ~ R / sqrt(V)).
            mine.append(logits[is_own].mean().log().item())
            rest.append(logits[~is_own].pow(2).mean().sqrt().log().item())
        own.append(mine)
        other.append(rest)
    return np.array(own), np.array(other)


def _slope(logs, e=None):
    """Per-seed slope of log y over log r (``e``: beside the final norm's divisor, log y = a + b log r
    - log(1 + c r**(2e)) / 2, the divisor B sqrt(1 + u) with u ~ fraction^2); its mean and standard error over seeds."""
    def fit(row):
        if e is None:
            return np.polyfit(np.log(RATIOS), row, 1)[0]
        model = lambda r, a, b, c: a + b * np.log(r) - np.log1p(c * r ** (2 * e)) / 2
        return curve_fit(model, RATIOS, row, p0=(row[-1], 0.0, 1.0), bounds=((-np.inf, -np.inf, 0), np.inf))[0][1]
    slopes = np.array([fit(row) for row in logs])
    return slopes.mean(), slopes.std(ddof=1) / np.sqrt(len(slopes))


@pytest.fixture(scope="module")
def measured():
    graph = diluted_tied_head()
    out = {}
    for name, assumptions in CASES.items():
        d = derive_for(graph, ADAM) if assumptions is None else derive_for(graph, ADAM, assumptions)
        f = d.own_fractions["head"]
        own, other = _measure(graph, d)
        out[name] = {"own": (float(f.coherent.get("width")), *_slope(own, float(f.fraction.get("width")))),
                     "other": (float(f.remainder.get("width")), *_slope(other))}
    return out


def _agrees(predicted, mean, se):
    return abs(mean - predicted) <= 3 * se


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("stat", ("own", "other"))
def test_slope_matches_own_fraction(measured, name, stat):
    predicted, mean, se = measured[name][stat]
    assert _agrees(predicted, mean, se), (name, stat, predicted, mean, se)


@pytest.mark.parametrize("stat", ("own", "other"))
def test_slope_rejects_other_derivation(measured, stat):
    """The detector fires where the derivations differ."""
    for name, rival in (("default", "stability_only"), ("stability_only", "default")):
        predicted = measured[rival][stat][0]
        if predicted != measured[name][stat][0]:
            assert not _agrees(predicted, *measured[name][stat][1:]), (name, stat, predicted, measured[name][stat])
