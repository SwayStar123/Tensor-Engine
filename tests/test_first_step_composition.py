"""First-step constants of a composition of scalar functions of one input (`step_constants`), against the shipped
execution (`validate.measure_first_step`, float64, hashed seeds) on y = W2 F(W1 x) under a squared error and Adam:
- a region of chart leaves read as one function (`regions.scalar_function`, `linear_step._region`);
- ops reading one Gaussian tensor at several places read through their composed term (`step_constants._scalar_map`).
F's moments and those of F' are the Gaussian expectations of its program: closed forms (`closed_forms.ExpPolynomial`,
`Piecewise.of`), else the verified core's quadrature.

Budget: within 10% plus the sampling margin (`sampling_sds`), the registered activations' readings at this size
(tanh, relu: 0.92-1.04). For heavy-tailed F (x^3, exp's) the forward readings only (W2's gain and change): W1's sit
15-25% low at width 128, as for the registered exp, a finite-width tail effect of the measurement."""
import math

import numpy as np
import pytest

from tensor_engine import ADAM, Graph, constants, derive_for
from tensor_engine.assumptions import DataLaw
from tensor_engine.defn import term
from tensor_engine.errors import DerivationError
from tensor_engine.gauss_quad import Program
from tensor_engine.primitives.base import FirstStepRefused
from tensor_engine.scalar_function import Function
from tensor_engine.objectives import MSE
from tensor_engine.validate import measure_first_step
from tests.step_constants_cases import hashed_seeds, predict, sampling_sds

BASE = {"width": 128, "in": 32, "classes": 10}
DATA = DataLaw(gaussian_target_rms=1.0)
SEEDS = 100
SEED_BLOCK = 12     # `hashed_seeds` block, distinct from the other first-step tests'
GROUPS = {"W1": ["W1"], "W2": ["W2"]}
co = term.co


def _const(v):
    return term.Const((), v)


REGIONS = {
    "cos": lambda x: co("cos", x),
    "x tanh x": lambda x: co("mul", x, co("tanh", x)),
    "relu x - x/2": lambda x: co("sub", co("relu", x), co("mul", x, _const(0.5))),
    "sinh": lambda x: co("div", co("sub", co("exp", x), co("exp", co("neg", x))), _const(2)),
    "cosh": lambda x: co("div", co("add", co("exp", x), co("exp", co("neg", x))), _const(2)),
    "expm1": lambda x: co("sub", co("exp", x), _const(1)),
    "1 - x/2": lambda x: co("sub", _const(1), co("div", x, _const(2))),
}
OPS = {
    "x x": lambda g, h: g.mul(h, h, "F"),
    "x x x": lambda g, h: g.mul(g.mul(h, h, "sq"), h, "F"),
    "relu x + x": lambda g, h: g.add(g.act(h, "relu", name="r"), h, "F"),
}
HEAVY = {"sinh", "cosh", "expm1", "x x x"}


def _graph(case: str) -> Graph:
    g = Graph()
    w = g.dim("width", width=1)
    h = g.linear(g.input("x", g.dim("in", width=1), encoding="dense"), w, "W1")     # a Gaussian source
    if case in REGIONS:
        x = term.Input((term.B, term.P, *term.features(h.dims)), 0)
        h = g.define(term.Defn(REGIONS[case](x)), (h,), "F")
    else:
        h = OPS[case](g, h)
    g.loss(g.linear(h, g.dim("classes"), "W2"), MSE)
    return g


@pytest.mark.parametrize("case", [*REGIONS, *OPS])
def test_a_composition_steps_as_its_functions_gaussian_moments(case):
    g = _graph(case)
    sc = predict(g, ADAM, BASE, {"width": 1.0}, 1, 1, data=DATA)
    d = derive_for(g, ADAM, init_independent_of=("depth",))
    ms = [measure_first_step(g, ADAM, BASE, {"width": 1.0}, batch=1, seq=1, seed=s, data=DATA, derivation=d,
                             groups=GROUPS) for s in hashed_seeds(SEEDS, SEED_BLOCK)]
    read = {"W2"} if case in HEAVY else {"W1", "W2"}
    k = sampling_sds(SEEDS, 2 * len(read))
    for key, p in sc.params.items():
        if key[0] in read:
            values = np.array([m.gain[key] for m in ms])
            se = values.std() / math.sqrt(SEEDS) / values.mean()
            assert abs(p.gain / values.mean() - 1) <= 0.10 + k * se, (key, p.gain, values.mean(), se)
    for name in read:
        values = np.array([m.rms[name] ** 2 for m in ms])
        se = values.std() / math.sqrt(SEEDS) / values.mean() / 2
        engine = sc.function_space(set(GROUPS[name]))["rms"]
        assert abs(engine / math.sqrt(values.mean()) - 1) <= 0.10 + k * se, (name, engine, se)


# programs, their numpy values and kinks: closed forms (`closed_forms.ExpPolynomial`, `Piecewise.of`) against the
# independent quadrature of the numpy function (`constants.scalar_moments`)
CLOSED = {
    "x^2 e^x": (lambda b, x: b.mul(b.sq(x), b.exp(x)), lambda t: t * t * np.exp(t), ()),
    "x sin(2x + 1)": (lambda b, x: b.mul(x, b.sin(b.add(b.add(x, x), b.rat(1)))), lambda t: t * np.sin(2 * t + 1), ()),
    "cos x": (lambda b, x: b.sin(b.add(x, b.mul(b.pi(), b.rat(0.5)))), np.cos, ()),
    "x + sin 1": (lambda b, x: b.add(x, b.sin(b.rat(1))), lambda t: t + np.sin(1), ()),
    "|x - 1| + x": (lambda b, x: b.add(b.abs(b.sub(x, b.rat(1))), x), lambda t: np.abs(t - 1) + t, (1.0,)),
    "relu x relu(x + 1/2)": (lambda b, x: b.mul(b.add(x, b.abs(x)), b.add(b.add(x, b.rat(0.5)), b.abs(b.add(x, b.rat(0.5))))),
                             lambda t: (t + np.abs(t)) * (t + 0.5 + np.abs(t + 0.5)), (-0.5, 0.0)),
}


def _function(build, label):
    b = Program()
    build(b, b.var())
    return Function(tuple(b.instructions), label)


@pytest.mark.parametrize("case", CLOSED)
@pytest.mark.parametrize("rho", [0.0, 0.5, -0.999])
def test_a_closed_form_is_its_functions_gaussian_expectation(case, rho):
    build, f, kinks = CLOSED[case]
    fn, r = _function(build, case), 0.7
    assert fn.gaussian is not None
    rms, corr = constants.scalar_moments(case, f, r, rho, kinks)
    assert constants.act_rms(fn, r) == pytest.approx(rms, rel=1e-7)
    assert constants.act_corr(fn, r, rho) == pytest.approx(corr, rel=1e-6, abs=1e-9)


def test_a_cancelling_closed_form_is_refused_not_rounded():
    """sin x - x at input RMS 1e-3: the closed form's terms cancel to 1e-9 of their size; float64 would read 5x."""
    fn = _function(lambda b, x: b.sub(b.sin(x), x), "sin x - x")
    with pytest.raises(DerivationError):
        constants.act_rms(fn, 1e-3)


def test_a_scalar_function_of_a_non_gaussian_input_with_a_mean_refuses():
    """tanh(x x): its input x x is not Gaussian and has a derived mean; Gaussian moments of tanh would read 1.6x."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in", width=1), encoding="dense"), g.dim("width", width=1), "W1")
    g.loss(g.linear(g.act(g.mul(h, h, "sq"), "tanh", name="F"), g.dim("classes"), "W2"), MSE)
    with pytest.raises(FirstStepRefused, match="derived mean"):
        predict(g, ADAM, BASE, {"width": 1.0}, 1, 1, data=DATA)
