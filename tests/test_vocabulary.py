"""A declared id growth (`DataLaw.id_growth`): its Rényi exponent against the Zipf law's exact finite sums, every row
reader as a reading of it, and the lookup coefficients, premises and refusals that read it."""
from fractions import Fraction as F

import numpy as np
import pytest

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, parameterize
from tensor_engine.assumptions import FIXED_ID_LAW, UNIFORM_GROWTH, DataLaw, Rung, declared_growth
from tensor_engine.claims.vocabulary import ZIPF_RENYI_EXPONENT
from tensor_engine.errors import DerivationError
from tensor_engine.id_growth import UNIFORM, IdGrowth
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.overlap import fields
from tensor_engine.param_geometry import lookup_growth
from tensor_engine.rulelang.vocabulary import read_share

EXPONENTS = (F(0), F(1, 4), F(1, 2), F(3, 4), F(1), F(3, 2))
THETAS = (F(-1, 2), F(-1, 3), F(-1, 4), F(1, 3), F(1, 2), F(1), F(2))
SIZES = (10 ** 3, 10 ** 6)
ROUNDING = 1e-9     # float sums of up to 10^6 terms; the bracket is attained with equality at s = 0


def _renyi(size: int, s: F, theta: F) -> float:
    law = np.arange(1, size + 1, dtype=np.float64) ** -float(s)
    return float(((law / law.sum()) ** float(1 + theta)).sum())


def _table(growth: IdGrowth | None, rates: dict):
    """A token table read by ``seq`` uses per example, the vocabulary on its own axis, projected on ``rates``."""
    g = Graph(uses=Mono.of(batch=1, seq=1))
    vocab, d = g.dim("vocab", vocab=1, base_size=256), g.dim("d", width=1, base_size=64)
    data = None if growth is None else DataLaw(tokens=growth.law(256), id_growth=growth)
    x = g.norm(g.linear(g.input("tokens", vocab, data=data), d, "embed"), "ln")
    g.loss(g.linear(g.act(g.linear(x, d, "W"), "relu", name="h"), g.dim("out", base_size=8), "head"), CROSS_ENTROPY)
    return g.along({axis: F(rate) for axis, rate in rates.items()})


def _bracket(s: F, theta: F) -> tuple[float, float]:
    """claims.ZIPF_RENYI_EXPONENT's constants: the Rényi sum times V^tau lies between them at every size."""
    power, order = float(1 + theta), float(s * (1 + theta))
    if s > 1:
        return (float(s - 1) / float(s)) ** power, 1.0
    return float(1 - s) ** power, 1 / (1 - order) if order < 1 else order / (order - 1)


@pytest.mark.parametrize("s", EXPONENTS, ids=str)
def test_tau_is_the_zipf_laws_renyi_exponent(s):
    """The law's exact sums against `IdGrowth.tau` and `IdGrowth.log`: inside claims.ZIPF_RENYI_EXPONENT's two-sided
    bracket where it gives constants (theta > 0 off the critical points); elsewhere (negative theta, the critical
    points) the sum over V^-tau (ln V)^log moves by less than 2^1/2 over a 1000-fold table, where one power of ln V
    off moves it 2-fold and a quarter exponent off 5.6-fold."""
    growth = IdGrowth(s)
    for theta in THETAS:
        scaled = [_renyi(size, s, theta) * size ** float(growth.tau(theta)) / np.log(size) ** float(growth.log(theta))
                  for size in SIZES]
        if theta > 0 and not growth.critical(theta):
            low, high = _bracket(s, theta)
            assert all(low * (1 - ROUNDING) <= x <= high * (1 + ROUNDING) for x in scaled), (s, theta, scaled)
        else:
            assert 2 ** -0.5 < scaled[1] / scaled[0] < 2 ** 0.5, (s, theta, scaled)


@pytest.mark.parametrize("s", EXPONENTS, ids=str)
def test_every_row_reader_reads_tau(s):
    """The top and rarest rows' shares are tau's slopes at +-infinity, the typical row's its subdifferential at 0 (an
    interval exactly at s = 1), the collision its value at 1; tau is concave, min(theta, (1 + theta)(1 - s)_+) from 0."""
    growth, far, near = IdGrowth(s), F(10 ** 6), F(1, 10 ** 6)
    assert growth.top == -(growth.tau(far + 1) - growth.tau(far))
    assert growth.rarest == -(growth.tau(near - 1 + near) - growth.tau(near - 1)) / near
    right, left = -growth.tau(near) / near, growth.tau(-near) / near
    assert growth.typical == (left, right) and (left != right) == (s == 1)
    assert growth.collision == -growth.tau(1) and growth.table_rms == (growth.collision - 1) / 2
    assert growth.rarest_deficit == -s
    for theta in THETAS:
        assert 2 * growth.tau(theta) >= growth.tau(theta - F(1, 4)) + growth.tau(theta + F(1, 4))
        assert theta < 0 or growth.tau(theta) == min(theta, (1 + theta) * max(1 - s, 0))


def test_uniform_growth_is_the_zero_exponent_and_zipf_breaks_it_where_the_premise_says():
    """tau(theta) = theta at s = 0 only; the top row leaves 1 / V at every s > 0 by V^min(s, 1), the typical row at
    s >= 1, the collision past s = 1/2 (at 1/2 by ln V)."""
    assert UNIFORM == IdGrowth() and all(UNIFORM.tau(theta) == theta for theta in THETAS)
    uniform = (UNIFORM.top, UNIFORM.typical, UNIFORM.collision)
    assert uniform == (-1, (-1, -1), -1)
    for s in EXPONENTS[1:]:
        growth = IdGrowth(s)
        assert growth.top - UNIFORM.top == min(s, 1)
        assert (growth.typical == UNIFORM.typical) == (s < 1)
        assert (growth.collision == UNIFORM.collision) == (s <= F(1, 2))
        assert growth.critical(1) == (s in (F(1, 2), F(1)))
    assert "s > 0" in UNIFORM_GROWTH.statement and ZIPF_RENYI_EXPONENT.name.upper() in UNIFORM_GROWTH.statement


@pytest.mark.parametrize("s", EXPONENTS, ids=str)
@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_a_growing_table_reads_its_declared_growth(optimizer, s):
    """Uses outgrowing the vocabulary: a read row's share is the top row's, so the row's gradient, SGD's lr and Adam's
    eps carry it; Adam's lr does not. The rule rests on the declared growth, irreducible, never on uniform growth."""
    growth = IdGrowth(s)
    graph = _table(growth, {"vocab": 1, "seq": 2})
    lookup = next(op for op in graph.ops if op.param is not None and op.param.name == "embed")
    share = Mono.of(t=growth.top)
    assert read_share(lookup) == share
    declared, uniform = (parameterize(derive_for(g, optimizer), optimizer)["embed"]
                         for g in (graph, _table(None, {"vocab": 1, "seq": 2})))
    moved = share - Mono.of(t=UNIFORM.top)
    if optimizer is SGD:
        assert declared.lr == uniform.lr - moved and declared.eps is None
    else:
        assert declared.lr == uniform.lr and declared.eps == uniform.eps + moved
    assert declared.init_std == uniform.init_std
    premise = UNIFORM_GROWTH if s == 0 else declared_growth(growth)
    assert premise in declared.assumes and (UNIFORM_GROWTH in declared.assumes) == (s == 0)
    assert s == 0 or (premise.rung is Rung.IRREDUCIBLE and f"s = {s}" in premise.statement)


def test_one_use_per_example_reads_no_growth():
    """A read row holds at least its one use (`claims.LINEAR_LOOKUP_ROWS`'s floor): at fixed uses no growth moves a
    coefficient, and a fixed table states the fixed law whatever growth is declared."""
    rules = [parameterize(derive_for(_table(growth, {"vocab": 1}), ADAM), ADAM) for growth in (None, IdGrowth(F(1, 2)))]
    coefficients = [{name: (r.init_std, r.lr, r.eps, r.weight_decay) for name, r in found.items()} for found in rules]
    assert coefficients[0] == coefficients[1]
    fixed = parameterize(derive_for(_table(IdGrowth(F(1, 2)), {"width": 1}), ADAM), ADAM)["embed"]
    assert FIXED_ID_LAW in fixed.assumes and not any(a.name == "id growth" for a in fixed.assumes)


@pytest.mark.parametrize("s", EXPONENTS, ids=str)
def test_the_collision_floor_reads_the_declared_growth(s):
    """The core's overlap decision is fed the growth's collision exponent of the ids' size (`overlap.fields`)."""
    graph = _table(IdGrowth(s), {"vocab": 1})
    lookup = next(op for op in graph.ops if op.param is not None and op.param.name == "embed")
    from tensor_engine.rulecheck_fields import opt
    assert fields(lookup)["ovc"] == opt(Mono.of(t=IdGrowth(s).collision), None)


def test_a_growth_is_declared_for_token_ids_only():
    g, growth = Graph(), IdGrowth(F(1, 2))
    data = DataLaw(tokens=growth.law(8), id_growth=growth)
    with pytest.raises(ValueError, match="one-hot ids"):
        g.input("x", g.dim("features", width=1), encoding="dense", data=data)
    with pytest.raises(ValueError, match="nonnegative"):
        IdGrowth(F(-1, 2))
    with pytest.raises(ValueError, match="no token law"):       # an undeclared token law is read uniform
        DataLaw(id_growth=growth)
    tokens = g.input("tokens", g.dim("vocab", width=1), data=data)
    assert lookup_growth(tokens) == growth
    tokens.ids = object()       # computed ids' rows are read uniform over the reached rows
    with pytest.raises(DerivationError, match="computed ids"):
        lookup_growth(tokens)
