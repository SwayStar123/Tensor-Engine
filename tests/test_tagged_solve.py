"""The final solve as tagged LPs (`tensor_engine.tagged_solve`): the shadow build is the solve's LP with each sign
gain's exact shift, every release survives a re-derivation at its contract's vertices, and a premise whose failure
moves a coefficient stays charged."""
import math
import statistics
from fractions import Fraction
from types import SimpleNamespace

import torch

from tensor_engine import ADAM, Graph, MultiplierFree, derive_for, parameterize, solve, tagged_solve, torch_ops
from tensor_engine.assumptions import Assumptions
from tensor_engine.claims.core import shifted
from tensor_engine.exponents import Var, mono_max
from tensor_engine.model_zoo import models as M
from tensor_engine.objectives import MSE
from tensor_engine.premise_tags import axis_pair
from tensor_engine.rules import SIGN_PREMISES
from tests import bands

NO_DESIDERATA = Assumptions(desiderata=())
COHERENCE = SIGN_PREMISES[0]


def wide(depth: int, act: str = "relu", zero_first: bool = False) -> Graph:
    """Input (fixed) -> ``depth`` hidden layers (width) -> a width-sized MSE output: no use with fan_in > fan_out, so
    no built share binds."""
    g = Graph()
    d_in, n = g.dim("in"), g.dim("hidden", width=1)
    h = g.input("x", d_in)
    for i in range(depth):
        h = g.act(g.linear(h, n, f"W{i}", zero_init=zero_first and not i), act)
    g.loss(g.linear(h, n, "W_out"), MSE)
    return g


def form(kind: str, name: str) -> tuple:
    return ((Var(kind, name), Fraction(1)),)


def test_the_shadow_build_stripped_is_the_solve_and_carries_each_gain_on_its_own_tag():
    d = derive_for(wide(2), ADAM, NO_DESIDERATA)
    (axis,) = tagged_solve.tagged_lps(d)
    (lp,) = axis.lps
    assert len(lp.rows) == len(d.traced.rows) and axis.traced.mode == "order"
    shifted_vars = {lp.names[i] for row in lp.rows if row.shifts for i in row.form}
    assert {"mu[W1]", "mu[W_out]"} <= shifted_vars
    assert {tag for row in lp.rows for tag in row.shifts} == {f"{tagged_solve.FORMAL}sign gain {i}" for i in range(3)}


def test_a_row_reading_a_gain_positively_shifts_its_bound_down_and_the_rederivation_agrees():
    """mu + gain + ... - D <= 0 is form . x <= -const: the gain's θ is -1 on the bound, so W_out's lr rises by the
    gain's fall at the contract's low end (-1/2 along width)."""
    d = derive_for(wide(1), ADAM, NO_DESIDERATA)
    (axis,) = tagged_solve.tagged_lps(d)
    (lp,) = axis.lps
    mu = lp.names.index("mu[W_out]")
    shifts = {shift for row in lp.rows if row.form.get(mu, 0) > 0 for shift in row.shifts.values()}
    tag = next(tag for row in lp.rows if row.form.get(mu, 0) > 0 for tag in row.shifts)
    assert shifts == {-1} and lp.contracts[tag].lo == Fraction(-1, 2) and lp.contracts[tag].hi == 0
    with shifted(vertex("lo")):
        moved = derive_for(wide(1), ADAM, NO_DESIDERATA)
    assert moved.params["W_out"].mu.get("width") - d.params["W_out"].mu.get("width") == -1 * lp.contracts[tag].lo


def test_a_gain_reaches_another_op_s_row_through_an_exact_form():
    """A zero-init W0's grown forward (its update gain) is tanh's exact input: the row tanh's rule emits carries W0's
    tag. Attributing a row to the rule call that emitted it (`solve.RowLog`) names tanh, which reads no gain: the
    planted fault the value-carried tags avoid."""
    d = derive_for(wide(1, "tanh", zero_first=True), ADAM, NO_DESIDERATA)
    traced = d.traced
    keys = tagged_solve._shadow(traced, traced.inputs[1], None)
    tags = {key: f"{tagged_solve.FORMAL}sign gain {i}" for i, key in enumerate(keys[0].keys)}
    rows = tagged_solve._shadow(traced, traced.inputs[1], tags)[1]
    gain = axis_pair(tags[next(key for key in tags if key[0] == "W0")])[0]
    index = next(i for i, (expr, why) in enumerate(rows) if why.startswith("input of act")
                 and gain in expr.const.axes)
    graph, a, known, zero, grown, structure = traced.inputs
    with solve.row_log(lambda op, direction, xs, dxs, p, ctx: SimpleNamespace(op=op, ctx=ctx)) as log:
        built = solve.build(graph, a, known, zero, grown, False, structure)
    attributed = log.builds[id(built.rows)][1][index][0]
    assert attributed.param is None and attributed.output.name == "tanh(W0)"


def test_an_untagged_gain_reading_refuses(monkeypatch):
    d = derive_for(wide(1), ADAM, NO_DESIDERATA)
    monkeypatch.setattr("tensor_engine.rules.premise_tags.read", lambda key, terms, failure: terms)
    assert tagged_solve._tagged(d, d.traced).endswith(
        " readings of ['sign_update_coherence'] but 0 through `premise_tags.read`")


def vertex(end: str):
    """Every whole sign gain at its contract's ``end`` ([fan_in / 2, fan_in]); a part shifted alike."""
    def shift(claim, inputs, terms):
        if claim.name != "sign_update_coherence":
            return terms
        target = inputs["fan_in"] * (Fraction(1, 2) if end == "lo" else 1)
        return [term + (target - mono_max(terms)) for term in terms]
    return shift


def test_a_released_coefficient_stays_at_every_contract_vertex_and_the_lr_moves():
    for depth in (1, 2, 3):
        d = derive_for(wide(depth), ADAM, NO_DESIDERATA)
        released = {(name, kind) for name in d.params for kind in ("sigma", "mu")
                    if tagged_solve.released(d, form(kind, name))[0]}
        assert depth == 3 or released
        for end in ("lo", "hi"):
            with shifted(vertex(end)):
                moved = derive_for(wide(depth), ADAM, NO_DESIDERATA)
            for name, kind in released:
                assert getattr(moved.params[name], kind) == getattr(d.params[name], kind), (depth, end, name, kind)
        with shifted(vertex("lo")):
            low = derive_for(wide(depth), ADAM, NO_DESIDERATA)
        assert low.params["W_out"].mu != d.params["W_out"].mu and ("W_out", "mu") not in released


def test_the_value_part_drops_only_released_premises_and_says_why():
    d = derive_for(wide(2), ADAM, NO_DESIDERATA)
    rules = parameterize(d, ADAM, MultiplierFree())
    w0, out = rules["W0"].verification, rules["W_out"].verification
    assert COHERENCE not in w0["init_std"].value.stated and w0["init_std"].value.narrowed == (
        "released by test B on width",)
    assert COHERENCE in w0["init_std"].exists.stated and w0["init_std"].level == out["lr"].level
    assert COHERENCE in out["lr"].value.stated and out["lr"].value.narrowed[0].startswith("whole solve: test B keeps")
    assert out["eps"].value.narrowed[0].startswith("whole solve: its rendering reads")


def test_the_zoo_mlp_is_refused_with_its_reason():
    """A readout reads a built share, which another solve derived: nothing released, and the reason recorded."""
    d = derive_for(M.mlp(), ADAM)
    reason = "whole solve: the rows read a built share (`Assumptions.propagation`), which another solve derived"
    assert tagged_solve.released(d, form("sigma", "W_h1")) == (frozenset(), reason)
    assert parameterize(d, ADAM, MultiplierFree())["W_h1"].verification["lr"].value.narrowed == (reason,)


WIDTHS, ROWS, SEEDS = (256, 4096), 32, 16


def slopes(planted: bool) -> list[float]:
    """Per seed, the RMS gain exponent of one Adam step's action on its tested input x between the two `WIDTHS`, through
    `torch.optim.Adam` and `torch_ops.linear`: G = c x^T + R per row (R standard normal); c = 1 keeps mu fixed,
    c = n^-1/2 (``planted``) makes mu ~ n^-1/2, where the coherence fails."""
    found = []
    for seed in range(SEEDS):
        gen = torch.Generator().manual_seed(seed)
        logs = []
        for n in WIDTHS:
            x = torch.randn(n, generator=gen, dtype=torch.float64)
            w = torch.zeros(ROWS, n, dtype=torch.float64, requires_grad=True)
            w.grad = (n ** -0.5 if planted else 1.0) * x.expand(ROWS, n) + torch.randn(
                ROWS, n, generator=gen, dtype=torch.float64)
            torch.optim.Adam([w], lr=1.0, eps=1e-30).step()
            logs.append(0.5 * math.log(torch_ops.linear(x, w.detach(), 1, 1).square().mean().item()))
        found.append((logs[1] - logs[0]) / math.log(WIDTHS[1] / WIDTHS[0]))
    return found


def expected(planted: bool) -> float:
    """The slope of claims.SIGN_UPDATE_COHERENCE's E y^2 = n^2 mu^2 + n (1 - mu^2), mu^2 = (2/pi) c^2 / (c^2 + 1):
    the gain's exponent (x's RMS is 1) between the `WIDTHS`."""
    def square(n):
        c2 = 1 / n if planted else 1.0
        mu2 = 2 / math.pi * c2 / (c2 + 1)
        return n * n * mu2 + n * (1 - mu2)
    return 0.5 * math.log(square(WIDTHS[1]) / square(WIDTHS[0])) / math.log(WIDTHS[1] / WIDTHS[0])


def test_negative_control_a_failing_coherence_moves_the_gain_and_the_lr_stays_charged():
    """Executed: the planted law drops the action's gain exponent from about 1 to about 1/2, its contract's low end
    (each the claim's exact slope within its band), so W_out's lr, set by that gain, must stay charged, and the
    re-derivation there moves it by the 1/2 the gain fell."""
    for planted in (False, True):
        found = slopes(planted)
        assert abs(statistics.fmean(found) - expected(planted)) <= bands.mean(found, tests=2), (planted, found)
    assert round(expected(False) - expected(True), 2) == 0.5      # the contract's low end: half the fan-in
    d = derive_for(wide(1), ADAM, NO_DESIDERATA)
    kept, why = tagged_solve.released(d, form("mu", "W_out"))
    assert kept == frozenset() and why.startswith("whole solve: test B keeps")
    with shifted(vertex("lo")):
        low = derive_for(wide(1), ADAM, NO_DESIDERATA)
    assert low.params["W_out"].mu.get("width") - d.params["W_out"].mu.get("width") == Fraction(1, 2)
