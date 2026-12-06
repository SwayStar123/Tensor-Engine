"""Rows written in every block of a stream (`tests.test_claims_linear._gated_writes`), measured at init on the ray
width = depth = r against the derivation: a plain or constant-gain write adds coherently (L), a per-block
sign-symmetric gate makes it a CLT sum (sqrt L). The mean-zero cases are derived under the pure upstream-first order
(`ORDER`), where their rows sit at their maximal init and attain the stream: the non-lazy desideratum lowers them below
it (L^-1 per block), where RMS(r) no longer tells the two readings apart.

Measured: RMS of the stream after the last block (``r``) and of its component along the token's rows (the projection
of ``r`` on ``embed``). The fit form of RMS(r) (`_slope`'s correction term) was chosen on seeds 0-5 after a plain
log-log fit rejected the derived slope there (plain: -0.017 +- 0.0025, the varying writes' sqrt L sum still decaying;
master: 0.456 +- 0.0035, the stream start beneath); the tests read held-out seeds (`SEEDS`). The band is 3 standard
errors of the mean per-seed slope (seeds 0-5: 0.004-0.036 for RMS(r), 0.004-0.052 for the rows' component)."""
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import curve_fit
import torch

from tensor_engine import ADAM, Assumptions, Mono, parameterize, roles, rules
from tensor_engine.solve import Infeasible
from tensor_engine.exponents import AxisRatios
from tensor_engine.torch_model import GraphModel, Shape
from tests.cached import cache
from tests.test_claims_linear import ORDER, _gated_writes, _random_gain, _scalar_gate

pytestmark = pytest.mark.slow
BASE = {"vocab": 32, "d": 16, "feat": 32, "one": 1}
RATIOS = np.array([4, 8, 16, 32, 64])
SEEDS = range(1000, 1006)
BATCH, POSITIONS = 16, 16
DRAWS = 8
MASTER = Mono.of(depth=Fraction(-1, 2))     # master's sigma(embed): the writes read whole as a CLT sum
CASES = {"plain": (lambda g, rows: rows, None),
         "constant_gain": (lambda g, rows: g.gain(rows, "gated", dims=(), param_name="gate"), {"gate": Mono()}),
         "random_gain": (_random_gain, {"gate": Mono()}),
         "random_scalar_gate": (_scalar_gate, {"Wg": Mono()})}
MEAN_ZERO = ("random_gain", "random_scalar_gate")      # derived under `ORDER` (module docstring)


def _ray(m: Mono) -> float:
    return float(m.get("width") + m.get("depth"))


def _terms(d, shift=Mono()):
    """On the ray, the derived exponents of r's parts: the stream start, the rows' sum over the blocks (coherent, or a
    CLT sum where the engine shows the writes mean zero), the varying writes' CLT sum; ``shift``: the rows' init
    changed by that factor."""
    depth = d.graph.tensors["r"].producer.attrs["depth"]
    clt = rules.init_gain(depth)
    rows = d.forward["embed"] + shift + (clt if "r" in roles.mean_zero_writes(d.graph) else depth)
    return {"start": _ray(d.forward["U"]), "rows": _ray(rows), "varying": _ray(d.forward["W"] + clt)}


def _measure(d, rule_set):
    """Per seed, log RMS(r) and log RMS of r's component along the token's rows at each ratio. A gain whose traced law
    is "normal" draws its entries at init (`Gain.init`): its models are built `DRAWS` times, the mean squares over
    them."""
    draws = DRAWS if d.graph.init_laws.get("gate") == "normal" else 1
    total, along = [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        tokens = torch.randint(BASE["vocab"], (BATCH, POSITIONS))
        t, a = [], []
        for r in RATIOS:
            sq = sq_along = 0.0
            for _ in range(draws):
                model = GraphModel(d.graph, d, rule_set, Shape(BASE, AxisRatios({"width": int(r), "depth": int(r)}),
                                                               {"st": 1}))
                with torch.no_grad():
                    recorded = model(tokens, record=True)[1]
                s, e = recorded["r"][-1].double(), recorded["embed"][0].double()
                del model, recorded
                sq += s.pow(2).mean().item() / draws
                sq_along += ((s * e).sum(-1) / e.norm(dim=-1)).pow(2).mean().div(s.shape[-1]).item() / draws
                del s, e
            t.append(np.log(sq) / 2)
            a.append(np.log(sq_along) / 2)
        total.append(t)
        along.append(a)
    return np.array(total), np.array(along)


def _slope(logs, gap=None):
    """Per-seed slope of log y over log r; its mean and standard error over seeds. ``gap``: r's next part sits that
    exponent below its leading one, an independent part: log y = a + b log r + log(1 + c r^(2 gap)) / 2."""
    def fit(row):
        if gap is None:
            return np.polyfit(np.log(RATIOS), row, 1)[0]
        model = lambda r, a, b, c: a + b * np.log(r) + np.log1p(c * r ** (2 * gap)) / 2
        return curve_fit(model, RATIOS, row, p0=(row[0], 0.0, 1.0), bounds=((-np.inf, -np.inf, 0), np.inf))[0][1]
    slopes = np.array([fit(row) for row in logs])
    return slopes.mean(), slopes.std(ddof=1) / np.sqrt(len(slopes))


def _case(d, rule_set, shift=Mono()):
    """(predicted r, rival r, predicted rows, rival rows, measured r, measured rows); the rival reads the rows' writes
    the other way (coherent for mean-zero writes, CLT otherwise)."""
    terms = _terms(d, shift)
    depth = d.graph.tensors["r"].producer.attrs["depth"]
    swap = _ray(depth) - _ray(rules.init_gain(depth))
    rival_rows = terms["rows"] + (swap if "r" in roles.mean_zero_writes(d.graph) else -swap)
    leading = max(terms.values())
    lower = [v for v in terms.values() if v < leading]
    gap = max(lower) - leading if lower else None
    total, along = _measure(d, rule_set)
    return (leading, max(terms["start"], terms["varying"], rival_rows), terms["rows"], rival_rows,
            _slope(total, gap), _slope(along))


@cache
def _plain_setup():
    d = _gated_writes(*CASES["plain"])
    return d, parameterize(d, ADAM)


@pytest.fixture(scope="module")
def measured():
    out = {}
    for name, (gate, init) in CASES.items():
        if name == "plain":
            d, rule_set = _plain_setup()
        else:
            d = _gated_writes(gate, init, ORDER if name in MEAN_ZERO else Assumptions())
            rule_set = parameterize(d, ADAM)
        assert max(_terms(d).values()) == _ray(d.forward["r"])
        out[name] = _case(d, rule_set)
    d, rule_set = _plain_setup()
    shift = MASTER - d.params["embed"].sigma
    out["master"] = _case(d, {**rule_set, "embed": replace(rule_set["embed"],
                                                           init_std=rule_set["embed"].init_std + shift)}, shift)
    return out


def _agrees(predicted, mean, se):
    return abs(mean - predicted) <= 3 * se


def test_master_init_is_refused():
    """Pinning master's sigma(embed) leaves no stable parameterization: the coherent rows outgrow the stream. The
    master case is built from the derived rules with that one init changed."""
    with pytest.raises(Infeasible):
        _gated_writes(CASES["plain"][0], {"embed": MASTER})


@pytest.mark.parametrize("name", ("plain", "constant_gain"))
def test_coherent_writes_match_the_derivation_and_reject_the_clt_reading(measured, name):
    predicted, _, rows, rival_rows, (mean, se), (rows_mean, rows_se) = measured[name]
    assert _agrees(predicted, mean, se), (name, predicted, mean, se)
    assert _agrees(rows, rows_mean, rows_se), (name, rows, rows_mean, rows_se)
    assert not _agrees(rival_rows, rows_mean, rows_se), (name, rival_rows, rows_mean, rows_se)


def test_master_stream_grows_coherently(measured):
    """At master's sigma(embed) the rows add coherently: r grows as the derived rows' sum (+1/2 on the ray), rejecting
    master's unit stream (the derivation's r)."""
    predicted, _, rows, _, (mean, se), (rows_mean, rows_se) = measured["master"]
    unit = _ray(_plain_setup()[0].forward["r"])
    assert predicted == rows != unit
    assert _agrees(predicted, mean, se), (predicted, mean, se)
    assert _agrees(rows, rows_mean, rows_se), (rows, rows_mean, rows_se)
    assert not _agrees(unit, mean, se), (unit, mean, se)
    assert not _agrees(unit, rows_mean, rows_se), (unit, rows_mean, rows_se)


@pytest.mark.parametrize("name", MEAN_ZERO)
def test_mean_zero_writes_match_the_derivation_and_reject_the_coherent_reading(measured, name):
    predicted, rival, rows, rival_rows, (mean, se), (rows_mean, rows_se) = measured[name]
    assert rival != predicted and rival_rows != rows
    assert _agrees(predicted, mean, se), (name, predicted, mean, se)
    assert _agrees(rows, rows_mean, rows_se), (name, rows, rows_mean, rows_se)
    assert not _agrees(rival, mean, se), (name, rival, mean, se)
    assert not _agrees(rival_rows, rows_mean, rows_se), (name, rival_rows, rows_mean, rows_se)
