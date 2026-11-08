"""A tied head's own logit and other logits at init, measured at finite size against `Derivation.own_fractions`.

The own logit's fit form (`_slope`'s divisor term) was chosen on seeds 0-5 after a plain and a first-order fit failed
there; the tests read held-out seeds (`SEEDS`)."""
import numpy as np
import pytest
from scipy.optimize import curve_fit
import torch

from tensor_engine import ADAM, Assumptions, derive_for, parameterize
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
from tests.tp_models import diluted_tied_head, tied_depth_writes

pytestmark = pytest.mark.slow
BASE = {"vocab": 32, "d": 16}
RATIOS = np.array([2, 4, 8, 16, 32, 64, 128, 256])
SEEDS = range(1000, 1006)
BATCH, POSITIONS = 32, 32
CASES = {"default": None, "stability_only": Assumptions(desiderata=())}


def _measure(graph, derivation, ratios=RATIOS, axes=("width",), base=BASE, base_depth=None):
    """Per seed, log(mean own logit) and log(RMS other logits) at each of ``ratios`` of ``axes`` (grown together)."""
    rules = parameterize(derivation, ADAM)
    own, other = [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        tokens = torch.randint(base["vocab"], (BATCH, POSITIONS))
        is_own = torch.nn.functional.one_hot(tokens, base["vocab"]).bool()
        mine, rest = [], []
        for r in ratios:
            model = GraphModel(graph, derivation, rules,
                               Shape(base, AxisRatios({axis: int(r) for axis in axes}), base_depth or {}))
            with torch.no_grad():
                logits = model(tokens)[0][0].double()
            # No token mixing: the own logit takes one value per token. Its remainder has mean zero, so the mean over
            # tokens estimates the coherent mean C (noise ~ R / sqrt(V)).
            mine.append(logits[is_own].mean().log().item())
            rest.append(logits[~is_own].pow(2).mean().sqrt().log().item())
        own.append(mine)
        other.append(rest)
    return np.array(own), np.array(other)


def _slope(logs, e=None, ratios=RATIOS):
    """Per-seed slope of log y over log r; its mean and standard error over seeds. ``e``: beside the final norm's
    divisor, an approximation: rms(s)^2 = B^2 + E^2 for a block output B independent of the own part E, so
    1 / rms(s) = (1 / B) (1 + u)^(-1/2) with u = E^2 / B^2 = c r^(2e) (``e``: the own fraction's exponent), the log of
    the mean read as the mean of the log; log y = a + b log r - log(1 + c r^(2e)) / 2."""
    def fit(row):
        if e is None:
            return np.polyfit(np.log(ratios), row, 1)[0]
        model = lambda r, a, b, c: a + b * np.log(r) - np.log1p(c * r ** (2 * e)) / 2
        return curve_fit(model, ratios, row, p0=(row[-1], 0.0, 1.0), bounds=((-np.inf, -np.inf, 0), np.inf))[0][1]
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
        assert predicted != measured[name][stat][0]
        assert not _agrees(predicted, *measured[name][stat][1:]), (name, stat, predicted, measured[name][stat])


# (rows looked up before the stream and in each block both: its own logit carries (L + 1) / L, a finite-size factor
# the exponent does not; `test_claims_linear` checks its exponents)
DEPTH_WRITES = {"same_rows": {}, "copy_per_block": {"in_block": True}}


@pytest.fixture(scope="module")
def depth_written():
    """`tests.tp_models.tied_depth_writes` grown along width = depth = r, by `DEPTH_WRITES` name: (the own logit's mean
    slope and its standard error, the coherent term's exponent on that ray)."""
    ratios, out = np.array([4, 8, 16, 32, 64]), {}
    for name, variant in DEPTH_WRITES.items():
        graph = tied_depth_writes(**variant)
        d = derive_for(graph, ADAM)
        coherent = d.own_fractions["head"].coherent
        own, _ = _measure(graph, d, ratios, ("width", "depth"), {**BASE, "feat": BASE["vocab"]}, {"st": 1})
        out[name] = (*_slope(own, ratios=ratios), float(coherent.get("width") + coherent.get("depth")))
    return out


@pytest.mark.parametrize("name", DEPTH_WRITES)
def test_own_rows_written_over_depth_follow_the_coherent_term(depth_written, name):
    """Blocks writing the same rows: the head reads L aligned copies; a copy per block: one. The own logit's mean
    follows the coherent term on the ray, and rejects every other variant's that differs."""
    mean, se, predicted = depth_written[name]
    assert _agrees(predicted, mean, se), (predicted, mean, se)
    rivals = {other[2] for other in depth_written.values()} - {predicted}
    assert rivals
    assert not any(_agrees(rival, mean, se) for rival in rivals), (rivals, mean, se)
