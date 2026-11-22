"""Per-coefficient narrowing by exact enumeration (`tensor_engine.narrowing`), its brute-force differential and the
solver's union lexicographic maximum when a piece is unbounded after a losing prefix (P305 item 1)."""
import functools
import itertools
from dataclasses import replace
from fractions import Fraction as F

import pytest

from tensor_engine import ADAM, Assumptions, Mono, derive_for, desiderata, parameterize, solve
from tensor_engine.assumptions import FAMILIES, Coherence, world
from tensor_engine.claims.solver_certificates import capture
from tensor_engine.desiderata import Desideratum
from tensor_engine.exponents import Affine, Var
from tensor_engine.model_zoo import models as M
from tensor_engine.errors import DerivationError
from tensor_engine.narrowing import Task, _shed, adequacy, narrowed
from tensor_engine.verification import Level

X, Y = Var("mu", "x"), Var("mu", "y")


@functools.cache
def _brute(graph, choices):
    """A world's coefficient values and the premises charged to each, derived afresh (no `narrowing` code; this
    oracle's own memo); a refusal is its text."""
    try:
        with world(dict(choices)):
            rules = parameterize(derive_for(graph, ADAM), ADAM)
    except (DerivationError, ValueError) as error:
        return repr(error)
    return {(n, c): (getattr(r, c), frozenset(v.stated)) for n, r in rules.items() for c, v in r.verification.items()}


def _valid(graph, key, names):
    """Whether every world varying only ``names`` (over their alternatives other than the nominal reading) renders
    ``key`` as the nominal with no premise the nominal does not charge it."""
    nominal = _brute(graph, ())[key]
    axes = [[None, *((n, a) for a in FAMILIES[n].alternatives if a != "aligned")] for n in names]
    for combo in itertools.product(*axes):
        found = _brute(graph, tuple(c for c in combo if c is not None))
        if not isinstance(found, dict) or key not in found or found[key][0] != nominal[0] or not found[key][1] <= nominal[1]:
            return False
    return True


def test_narrowing_equals_brute_force_rederivation():
    """On the transformer (activation alignment is charged; its default reading is aligned), each coefficient's shed
    set is valid and maximal by an independent brute-force check, its verification is the nominal one minus what it
    sheds plus the non-exhaustive family's adequacy, and the spawned run equals the serial one."""
    graph = M.transformer()
    found, parallel = narrowed(Task(graph, ADAM)), narrowed(Task(graph, ADAM), workers=2)
    assert (found.shed, found.worlds, found.enumerated) == (parallel.shed, parallel.worlds, parallel.enumerated)
    assert all(r.verification == parallel.rules[n].verification for n, r in found.rules.items())
    assert found.enumerated == ("activation alignment",) and found.worlds == 2
    base = parameterize(derive_for(graph, ADAM), ADAM)
    for name, rule in found.rules.items():
        for c, v in rule.verification.items():
            shed = found.shed.get((name, c), ())
            if base[name].verification[c].level is not Level.STATED:
                assert not shed and v == base[name].verification[c]
                continue
            assert _valid(graph, (name, c), shed)
            assert not any(_valid(graph, (name, c), (*shed, more)) for more in found.enumerated if more not in shed)
            kept = [s for s in base[name].verification[c].stated if s not in shed]
            assert list(v.stated) == kept + [adequacy(s).name for s in shed if not FAMILIES[s].exhaustive]


def test_a_premise_that_moves_a_coefficient_stays_charged_there():
    """Positive control: the coefficients the independent reading moves (the brute-force oracle's list, non-empty)
    keep activation alignment; every other stated one sheds it for the family's adequacy."""
    graph = M.transformer()
    found = narrowed(Task(graph, ADAM))
    nominal, other = _brute(graph, ()), _brute(graph, (("activation alignment", "independent"),))
    moved = {key for key, (value, stated) in nominal.items() if stated and other[key][0] != value}
    assert moved and {key for key, (_, stated) in nominal.items() if stated} - moved
    assert {key for key in nominal if key not in found.shed and nominal[key][1]} == moved
    assert all(adequacy("activation alignment").name in found.rules[n].verification[c].stated
               for n, c in found.shed)


def test_a_family_with_no_alternative_beside_the_nominal_is_not_exercised(monkeypatch):
    """A family whose every alternative is the nominal reading runs no world and sheds nothing; read from an
    independent nominal, the activation family runs the aligned world instead."""
    graph = M.transformer()
    monkeypatch.setitem(FAMILIES, "activation alignment",
                        replace(FAMILIES["activation alignment"], alternatives=(Coherence.ALIGNED,)))
    found = narrowed(Task(graph, ADAM))
    assert (found.enumerated, found.worlds, found.shed) == ((), 1, {})
    monkeypatch.undo()
    independent = narrowed(Task(graph, ADAM, Assumptions(activation_alignment=Coherence.INDEPENDENT)))
    assert independent.enumerated == ("activation alignment",) and independent.worlds == 2


def test_shedding_is_greedy_over_subset_closed_valid_sets():
    """`_shed` on hand-made worlds: a premise is shed only if every world varying it (alone and jointly with the shed
    ones) keeps the value and charges nothing new; a refused world is a different value."""
    key, base = ("W", "lr"), (1, frozenset({"p", "q", "r"}))
    found = {(): {key: base}, (("p", 1),): {key: base}, (("q", 1),): {key: base},
             (("p", 1), ("q", 1)): {key: (2, base[1])}, (("r", 1),): {key: (1, frozenset({"p", "new"}))},
             (("p", 1), ("r", 1)): "refused", (("q", 1), ("r", 1)): {key: base}, (("p", 1), ("q", 1), ("r", 1)): {key: base}}
    assert _shed(key, ("p", "q", "r"), found) == ("p",)
    assert _shed(key, ("q", "p", "r"), found) == ("q",)


def test_over_budget_nothing_is_narrowed():
    with pytest.raises(ValueError, match="exceed the budget"):
        narrowed(Task(M.transformer(), ADAM), budget=1)


def _mlp_solve():
    return capture(lambda: derive_for(M.mlp(), ADAM))[0]


def _resolved(call, rows):
    return desiderata.enforce(rows, call.variables, call.order, call.axis, call.pinned, call.desiderata)


def _shifted(rows, pick, by):
    return [((Affine(e.const + Mono.of(width=by), e.coeffs) if pick(e, why) else e), why) for e, why in rows]


def _row_16(e, why):        # P153's row 16: n - Dshared[W_h1] + F[h0] + mu[W_h1] <= 0, a term of Dshared[W_h1]
    return e.const == Mono.of(width=1) and {str(v): k for v, k in e.coeffs} == {
        "Dshared[W_h1]": -1, "F[h0]": 1, "mu[W_h1]": 1}


def _input_rows(e, why):    # P153's rows 3, 9, 13: the input layer's update-stability rows
    return why in ("W_in changes by O(1) per step", "b_in changes by O(1) per step", "h0 changes by O(1) per step")


@pytest.mark.parametrize("pick,by,stage,moved", [
    (_row_16, 1, "mu[W_h1]", {"mu[W_h1]": F(-2)}),
    (_input_rows, F(-1, 2), "sigma[W_h1]", {"mu[W_in]": F(1, 2), "sigma[W_h1]": F(-1), "mu[W_h1]": F(-3, 2)}),
], ids=["row 16 tightened", "input rows weakened"])
def test_p153_rows_outside_a_stage_dual_still_move_it(pick, by, stage, moved):
    """Negative controls (P153): the rows have zero multiplier in the certified dual of ``stage`` on the winning leaf,
    so a dual-support slice would call ``stage`` independent of them; re-solving with them shifted moves it. Only
    re-derivation (what `narrowed` does) sees it. Rows are located by value, not index."""
    call = _mlp_solve()
    picked = [i for i, (e, why) in enumerate(call.rows) if pick(e, why)]
    assert len(picked) == (1 if pick is _row_16 else 3)
    certificates = []
    token = solve._solve_certificates.set(certificates)
    try:
        base = _resolved(call, call.rows)
        search = solve._certify_branches(list(call.rows), list(call.variables), list(call.order), call.axis,
                                         dict(call.pinned), call.desiderata, dict(base))
    finally:
        solve._solve_certificates.reset(token)

    def leaves(node):
        yield from ([node.leaf] if node.leaf is not None else [])
        for child in node.children:
            yield from leaves(child)
    (winner,) = [leaf for leaf in leaves(search.tree) if not leaf.infeasible and leaf.point == search.result]
    names = [str(v) for v in call.variables]
    (dual,) = [dual for i, dual in winner.steps if names[i] == stage]
    assert dual and not any(dual.get(i) for i in picked)
    after = _resolved(call, _shifted(call.rows, pick, by))
    assert {str(v): value for v, value in after.items() if base[v] != value} == moved


_LOSING = Affine(Mono.of(width=1), ((X, F(1)),))     # x <= -1: y is then free above


@pytest.mark.parametrize("pieces", [(Affine.var(Y), _LOSING), (_LOSING, Affine.var(Y))],
                         ids=["bounded first", "unbounded first"])
def test_an_unbounded_piece_that_loses_on_its_prefix_is_dropped(pieces):
    """x <= 0 and (y <= 0 or x <= -1), order (x, y), either piece searched first: the union's maximum is (0, 0); the
    x <= -1 piece is unbounded in y only after losing at x. The search and its certificate both follow the union."""
    rows = [(Affine.var(X), "x <= 0")]
    either = Desideratum("non_lazy", pieces, "y <= 0 or x <= -1")
    assert desiderata.enforce(rows, [X, Y], [X, Y], "width", {}, (either,)) == {X: 0, Y: 0}
    search = solve._certify_branches(rows, [X, Y], [X, Y], "width", {}, (either,), {X: F(0), Y: F(0)})
    assert search.result == [0, 0] and solve.verify_certificate(search) == []


@pytest.mark.parametrize("pieces", [(Affine.var(Y), Affine.var(X)), (Affine.var(X), Affine.var(Y))],
                         ids=["bounded first", "unbounded first"])
def test_an_unbounded_piece_that_ties_its_prefix_keeps_the_union_unbounded(pieces):
    """Control: x <= 0 and (y <= 0 or x <= 0): the unbounded piece ties at x and wins at y, so it still raises."""
    rows = [(Affine.var(X), "x <= 0")]
    either = Desideratum("non_lazy", pieces, "y <= 0 or x <= 0")
    with pytest.raises(solve.Unbounded):
        desiderata.enforce(rows, [X, Y], [X, Y], "width", {}, (either,))
    with pytest.raises(solve.Unbounded):
        solve._certify_branches(rows, [X, Y], [X, Y], "width", {}, (either,), None)


def test_the_verifier_refuses_a_prefix_leaf_the_winner_does_not_beat(monkeypatch):
    """With the solver's beat decision forced on the tie control, every prefix leaf it builds is unbeaten (x = 0 ties
    the winner): `lp`'s verifier refuses the certificate."""
    monkeypatch.setattr(solve, "unbeaten", lambda unbounded, best: None)
    rows = [(Affine.var(X), "x <= 0")]
    either = Desideratum("non_lazy", (Affine.var(Y), Affine.var(X)), "y <= 0 or x <= 0")
    with pytest.raises(solve.CertificateValidationError, match="not beaten|no feasible leaf"):
        solve._certify_branches(rows, [X, Y], [X, Y], "width", {}, (either,), {X: F(0), Y: F(0)})
