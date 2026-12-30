"""The LP loop of `solve._solve_axis` (sparse matrix, `scipy.optimize.milp`) and its per-`derive` memo."""
import itertools
import pickle
import random
import threading
import traceback
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import fields, replace
from fractions import Fraction
from types import SimpleNamespace

import highspy
import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import linprog

from tensor_engine import ADAM, Graph, Mono, derive, derive_for, parameterize, solve
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine._parametric_affine import WorkBudgetExceeded
from tensor_engine.assumptions import Assumptions, Checked, NotMaximal, Verdict, previous_solve_fixed_point
from tensor_engine.calculus import SGD
from tensor_engine.exponents import Affine, Envelope, Var, _steps
from tensor_engine.graph import Param
from tensor_engine import lp as lp_module
from tensor_engine.lp import (Inexact, Polyhedron, adjusted, combination, dot, exact_dual, farkas_support, rational,
                              satisfies, violated)
from tensor_engine.model_zoo.models import (attention_block, deep_transformer, hdit_graph, hourglass, mlp,
                                           mlp_with_positions, prenorm_tanh_stack, readout_into_stack, transformer)
from tensor_engine.parametric_explore import AtlasUncertified
from tensor_engine.primitives.route import moe_block
from tests.witnessed_rows import witnessed
from tests.test_stream_fixed_point import CAPPED, capped_stream

F = Fraction
A, B, C = Var("mu", "a"), Var("mu", "b"), Var("mu", "c")


def _results(d) -> dict:
    """``d``'s compared fields, each parameter by name and no graph: a derive steps its own copy of the graph
    (`solve.unstepped_graph`)."""
    return {**{f.name: getattr(d, f.name) for f in fields(d) if f.compare}, "graph": None,
            "params": {name: replace(r, param=name) for name, r in d.params.items()}}


def _rows(rows):
    """'sum coef * var <= bound' over the width axis, as the rows of `solve.build` (expr <= 0)."""
    return [(Affine(Mono.of(width=-bound), tuple((v, F(c)) for v, c in coefs.items())), f"row {k}")
            for k, (coefs, bound) in enumerate(rows)]


def test_violated_rows_are_the_rows_dot_finds_violated():
    """`violated` (integers over the point's common denominator) agrees with `dot` and Fraction comparison, rows with
    fractional coefficients, integer entries and bounds within 1/1000 of the value included."""
    rng = random.Random(0)
    for _ in range(3000):
        n = rng.randint(1, 8)
        point = [rng.choice([F(rng.randint(-50, 50), rng.randint(1, 1000)), rng.randint(-3, 3)]) for _ in range(n)]
        rows = []
        for _ in range(rng.randint(0, 6)):
            form = {i: rng.choice([F(rng.randint(-3, 3)), F(rng.randint(-9, 9), rng.randint(1, 7))])
                    for i in rng.sample(range(n), rng.randint(0, n))}
            rows.append((form, dot(form, point) + rng.choice([0, F(1, 1000), -F(1, 1000), F(rng.randint(-3, 3), 7)])))
        expected = [r for r, (form, bound) in enumerate(rows) if dot(form, point) > bound]
        assert list(violated(rows, point)) == expected
        assert satisfies(rows, point) == (not expected)


def test_lexicographic_maximum_of_a_small_lp():
    """a + b <= 1, a, b >= 0: maximising a first leaves b = 0; the other order leaves a = 0."""
    rows = _rows([({A: 1, B: 1}, 1), ({A: -1}, 0), ({B: -1}, 0)])
    assert solve._solve_axis(rows, [A, B], [A, B], "width", {}) == {A: 1, B: 0}
    assert solve._solve_axis(rows, [A, B], [B, A], "width", {}) == {A: 0, B: 1}


def test_pins_and_several_axes():
    """A pinned variable stays fixed; along two axes growing together the rows' constants add with the rates."""
    rows = [(Affine(Mono.of(width=-1, depth=-3), ((A, F(1)), (B, F(1)))), "a + b <= n + 3 L")]
    assert solve._solve_axis(rows, [A, B], [A, B], {"width": F(1), "depth": F(1)}, {B: F(1)}) == {A: 3, B: 1}
    assert solve._solve_axis(rows, [A, B], [A, B], "depth", {B: F(0)}) == {A: 3, B: 0}


def test_no_rows():
    """Without constraints a bounded variable is its pin, and a free one is unbounded."""
    with pytest.raises(solve.DerivationError, match="is unbounded"):
        solve._solve_axis([], [A], [A], "width", {})
    assert solve._solve_axis([], [A], [A], "width", {A: F(2)}) == {A: 2}


def test_infeasible_and_unbounded_errors():
    infeasible = _rows([({A: 1}, -1), ({A: -1}, -1)])        # a <= -1 and a >= 1
    with pytest.raises(solve.DerivationError,
                       match=r"HiGHS Infeasible; stability constraints are infeasible"):
        solve._solve_axis(infeasible, [A], [A], "width", {})
    unbounded = _rows([({B: 1}, 1)])
    with pytest.raises(solve.DerivationError, match=r"\[width\] mu\[a\] is unbounded"):
        solve._solve_axis(unbounded, [A, B], [B, A], "width", {})


def test_matches_a_dense_linprog_oracle():
    """Random sparse rows, each ordered variable maximised in turn with linprog on the dense matrix (the earlier
    implementation), rounded the same way."""
    rng = np.random.default_rng(0)
    variables = [Var("mu", f"v{i}") for i in range(12)]
    rows = []
    for _ in range(40):
        picked = rng.choice(len(variables), size=rng.integers(1, 4), replace=False)
        rows.append(({variables[i]: int(rng.choice([-2, -1, 1, 1, 2])) for i in picked}, int(rng.integers(0, 4))))
    rows += [({v: 1}, 5) for v in variables] + [({v: -1}, 5) for v in variables]       # bounded box: feasible
    built = _rows(rows)
    order = list(variables)

    dense = np.array([[float(coefs.get(v, 0)) for v in variables] for coefs, _ in rows])
    bound = np.array([float(b) for _, b in rows])
    bounds = [(None, None)] * len(variables)
    expected = {}
    for i, v in enumerate(order):
        cost = np.zeros(len(variables))
        cost[i] = -1.0
        res = linprog(cost, A_ub=dense, b_ub=bound, bounds=bounds, method="highs")
        expected[v] = F(float(res.x[i])).limit_denominator(1000)
        bounds[i] = (float(expected[v]), float(expected[v]))
    assert solve._solve_axis(built, variables, order, "width", {}) == expected


def test_derive_memo_is_exact_and_per_call(monkeypatch):
    """Inside `derive` the repeated solves reuse earlier solutions: the derivation is the same as without the memo,
    with fewer LP loops, and nothing is remembered once `derive` returns (or raises)."""
    calls = []
    real = solve._lexicographic_max
    monkeypatch.setattr(solve, "_lexicographic_max", lambda *args: calls.append(args) or real(*args))
    graph = transformer(2, qk_norm=True, glu=True)

    with_memo = derive_for(graph, ADAM)
    assert solve._solve_memo.get() is None
    memo_calls = len(calls)

    class NoMemo:                       # the same code path with the memo switched off
        get = staticmethod(lambda: None)
        set = staticmethod(lambda value: None)
        reset = staticmethod(lambda token: None)

    monkeypatch.setattr(solve, "_solve_memo", NoMemo)
    calls.clear()
    without_memo = derive_for(graph, ADAM)
    assert memo_calls < len(calls)
    assert _results(with_memo)["params"] == _results(without_memo)["params"]
    assert with_memo.factors == without_memo.factors
    assert (with_memo.forward, with_memo.delta, with_memo.grad) == (without_memo.forward, without_memo.delta,
                                                                    without_memo.grad)
    assert with_memo.coupled == without_memo.coupled
    assert with_memo.joint_optimality_unchecked == without_memo.joint_optimality_unchecked
    assert with_memo.issues == without_memo.issues


def test_memo_does_not_leak_between_derive_calls_or_failures():
    """A second `derive` of the same graph is a fresh memo; a failing `derive` resets it too."""
    graph = mlp()
    first, second = derive(graph), derive(graph)
    assert first is not second and _results(first)["params"] == _results(second)["params"]
    assert solve._solve_memo.get() is None
    with pytest.raises(solve.DerivationError):
        derive(Graph())                   # no loss
    assert solve._solve_memo.get() is None


@pytest.mark.parametrize("make_graph, optimizer", [
    pytest.param(mlp_with_positions, ADAM, id="positions-adam"),
    pytest.param(lambda: prenorm_tanh_stack(F(1, 2)), SGD, id="prenorm-search"),
])
def test_solver_memory_optimizations_preserve_results_and_search_charges(monkeypatch, make_graph, optimizer):
    """Share-step projection, per-round trimming, the evaluator child map and build row keys (all off in the
    reference) preserve the derivation, certificates and charged search steps, and the shared row forms and duals
    are never changed; the evaluator map's certificate pinning has no off state and is not compared."""
    graph = make_graph()
    fresh, built = solve._fresh_certificate, solve._built
    templates = {}

    def observe(template):
        emitted = fresh(template)
        assert emitted.rows and all(a[0] is b[0] for a, b in zip(emitted.rows, template.rows))   # shared forms
        if id(template) not in templates:
            templates[id(template)] = (template, deepcopy(template.rows), deepcopy(template.steps))
        return emitted

    @contextmanager
    def keep_round_solves():
        yield solve._Since()

    def build_without_row_keys(*args, **kwargs):
        result = built(*args, **kwargs)
        memo = solve._solve_memo.get()
        if memo is not None:
            memo.pop(solve._BUILD_ROW_KEYS, None)
        return result

    def derive_with_search_charge():
        start = _steps()
        derivation = derive_for(graph, optimizer)
        return derivation, _steps() - start

    with monkeypatch.context() as patch:
        patch.setattr(solve, "_fresh_certificate", observe)
        optimized, optimized_steps = derive_with_search_charge()
    assert templates
    for certificate, rows, steps in templates.values():
        assert certificate.rows == rows and certificate.steps == steps
    templates.clear()

    monkeypatch.setattr(solve._ShareStep, "from_derivation", staticmethod(lambda d: d))
    monkeypatch.setattr(solve, "_recording_solves", keep_round_solves)
    monkeypatch.setattr(solve, "ChainMap", lambda local, parent: parent)
    monkeypatch.setattr(solve, "_built", build_without_row_keys)
    reference, reference_steps = derive_with_search_charge()

    assert _results(optimized) == _results(reference)
    assert optimized.certificates and optimized.certificates == reference.certificates
    assert optimized_steps == reference_steps
    if optimizer is ADAM:
        assert "mu[W_h]" in optimized.coupled
    else:
        assert any(isinstance(c, lp_module.SearchCertificate) and c.point and c.samples
                   for c in optimized.certificates)


def test_memo_returns_copies():
    """A caller may add entries to its returned solution; a memo hit must not see them."""
    token = solve._solve_memo.set({})
    try:
        rows = _rows([({A: 1}, 1)])
        first = solve._solve_axis(rows, [A], [A], "width", {})
        first[C] = F(7)
        second = solve._solve_axis(_rows([({A: 1}, 1)]), [A], [A], "width", {})
        assert second == {A: 1} and second is not first
    finally:
        solve._solve_memo.reset(token)


@pytest.mark.parametrize("with_desideratum", [False, True])
def test_memo_hit_on_an_infeasible_solve_names_its_own_rows(with_desideratum):
    """Two infeasible solves of the same expressions under different reasons, in one memo: each conflict names the
    rows of its own call, not those of the first."""
    desiderata = (witnessed("non_lazy", (Affine(Mono.of(width=-5), ((B, F(1)),)),
                                         Affine(Mono.of(width=-6), ((B, F(1)),))), "b <= 5 or b <= 6"),
                  ) if with_desideratum else ()
    token = solve._solve_memo.set({})
    try:
        conflicts = []
        for names in (("first a <= -1", "first a >= 1"), ("second a <= -1", "second a >= 1")):
            rows = [(expr, name) for (expr, _), name in zip(_rows([({A: 1}, -1), ({A: -1}, -1), ({B: -1}, 0)]),
                                                            (*names, "b >= 0"))]
            with pytest.raises(solve.Infeasible) as raised:
                solve._solve_axis(rows, [A, B], [A, B], "width", {}, desiderata)
            conflicts.append(set(raised.value.conflict.rows))
        assert conflicts == [{"first a <= -1", "first a >= 1"}, {"second a <= -1", "second a >= 1"}]
    finally:
        solve._solve_memo.reset(token)


def test_case_split_keeps_no_node_certificate_and_its_memo_keys_share_their_parts():
    """`desiderata.enforce` inside a certifying `derive`: every completed node's certificate is checked and dropped
    (`_certify_branches` certifies a returned search); the nodes' memo keys share one variables, order and pins tuple
    (`_shared`) and their certificates the exact rows, reasons and names: a split's memory does not grow with copies
    of what its nodes repeat."""
    from tensor_engine.desiderata import enforce
    rows = _rows([({A: 1, B: 1}, 1), ({A: -1}, 0), ({B: -1}, 0)])
    either = witnessed("non_lazy", (Affine(Mono.of(width=F(1, 2)), ((B, F(-1)),)),
                                    Affine(Mono.of(width=F(0)), ((A, F(1)),))), "b >= 1/2 or a <= 0")
    memo, certificates = {}, []
    memo_token, token = solve._solve_memo.set(memo), solve._solve_certificates.set(certificates)
    try:
        assert enforce(rows, [A, B], [A, B], "width", {}, (either,)) == {A: F(1, 2), B: F(1, 2)}
    finally:
        solve._solve_certificates.reset(token)
        solve._solve_memo.reset(memo_token)
    keys = [key[1] for key in memo if key[0] == "lexmax"]
    assert certificates == [] and len(keys) == 3       # the root and both pieces
    assert all(key[i] is keys[0][i] for key in keys for i in (1, 2, 4))     # variables, order, pins
    kept = [certificate for key, entry in memo.items() if key[0] == "lexmax" for certificate in entry[2]]
    assert len(kept) == 3 and all(c.rows[0] is kept[0].rows[0] and c.whys[0] is kept[0].whys[0]
                                  and c.names[0] is kept[0].names[0] for c in kept)


def _lexmax_fresh(*args):
    """`_lexicographic_max` outside any memo: (solution, its exact attaining point, certificates)."""
    point, certificates = [], []
    memo_token, token = solve._solve_memo.set(None), solve._solve_certificates.set(certificates)
    try:
        return solve._lexicographic_max(*args, point), point, certificates
    finally:
        solve._solve_certificates.reset(token)
        solve._solve_memo.reset(memo_token)


def test_lexicographic_memo_hit_is_a_fresh_solve_and_every_keyed_input_misses():
    """Inside `derive`'s memo an equal LP returns what a fresh solve does (solution, ``point``, certificate) in
    containers of its own, the read-only row forms and duals inside them shared (`_fresh_certificate`); a change of any
    input the solve reads is a new entry, again equal to a fresh solve."""
    rows = _rows([({A: 1, B: 1}, 1), ({A: -1}, 0), ({B: -1}, 0), ({C: 1, A: -1}, 2), ({C: -1}, 0)])
    base = (rows, [A, B, C], [A, B, C], "width", {})
    variants = [
        (rows[:-1] + [(rows[-1][0], "renamed")], [A, B, C], [A, B, C], "width", {}),       # a why
        (rows[:-1] + _rows([({C: -1}, 1)]), [A, B, C], [A, B, C], "width", {}),             # a row
        (rows, [B, A, C], [A, B, C], "width", {}),                                          # variable numbering
        (rows, [A, B, C], [B, A, C], "width", {}),                                          # objective order
        (rows, [A, B, C], [A, B, C], {"width": F(1)}, {}),                                  # axis as rates
        (rows, [A, B, C], [A, B, C], {"width": F(2)}, {}),                                  # rates
        (rows, [A, B, C], [A, B, C], "width", {A: F(0)}),                                   # a pin
        (rows, [A, B, C], [A, B, C], "width", {A: 0}),                                      # its type (it is returned)
        (rows, [A, B, C], [A, B, C], "width", {A: F(0), B: F(1)}),                          # pin values
        (rows, [A, B, C], [A, B, C], "width", {B: F(1), A: F(0)}),                          # and their order
    ]
    memo, certificates = {}, []
    memo_token, token = solve._solve_memo.set(memo), solve._solve_certificates.set(certificates)
    base_forms = []
    try:
        for args in [base, base, *variants, *variants]:
            fresh = _lexmax_fresh(*args)
            point = []
            solution = solve._lexicographic_max(*args, point)
            assert (solution, point, certificates[-1:]) == fresh
            assert type(solution[A]) is type(fresh[0][A])
            certificate = certificates[-1]
            if args is base:
                base_forms.append(certificate.rows[0][0])
            solution[A] += 1                     # a caller's changes reach neither the memo nor a later hit
            certificate.point[0] += 1
            certificate.rows[0] = ({}, F(0))
            certificate.steps[0] = (0, {})
        assert len([key for key in memo if key[0] == "lexmax"]) == 1 + len(variants)
        assert base_forms[0] is base_forms[1]       # a hit holds the solve's row forms, not copies
        solve._solve_certificates.set(None)         # (reset with ``token``)
        assert solve._lexicographic_max(*base) == _lexmax_fresh(*base)[0]      # not certifying: an entry of its own
        assert len([key for key in memo if key[0] == "lexmax"]) == 2 + len(variants)
    finally:
        solve._solve_certificates.reset(token)
        solve._solve_memo.reset(memo_token)


def test_row_forms_are_shared_only_between_equal_index_and_weights():
    """Memoized projections match fresh ones and share forms for equal expressions, including equal envelopes
    printed differently. Index order and ray weights both distinguish projections."""
    exprs = [expr for expr, _ in _rows([({A: 1, B: F(1, 3)}, 1), ({C: -2}, 0)])]
    exprs.append(Affine(Mono.of(depth=1), ((A, F(1)),)))
    cases = [([A, B, C], {"width": F(1)}), ([C, B, A], {"width": F(1)}), ([A, B, C], {"width": F(2)}),
             ([A, B, C], {"width": F(1), "depth": F(1)})]
    indexed = [({v: i for i, v in enumerate(variables)}, weights) for variables, weights in cases]
    fresh = [solve._row_entries(exprs, index, weights) for index, weights in indexed]
    assert len({repr([form for form, _ in entries]) for entries in fresh}) == len(cases)
    width = Mono.of(width=-1)
    printed = [Affine(envelope, ((A, F(1)),)) for envelope in (Envelope(((width,),)), Envelope(((width,), (width,))))]
    assert printed[0] == printed[1] and str(printed[0]) != str(printed[1])
    fresh_printed = [solve._row_entries(printed[1:], index, weights) for index, weights in indexed]
    memo = {}
    token = solve._solve_memo.set(memo)
    try:
        for _ in range(2):
            assert [solve._row_entries(exprs, index, weights) for index, weights in indexed] == fresh
        first = solve._row_entries(exprs, *indexed[0])
        equal = [Affine(e.const, e.coeffs) for e in exprs]       # equal expressions, other objects: the same rows
        assert all(a is b for (a, _), (b, _) in zip(first, solve._row_entries(equal, *indexed[0]), strict=True))
        for (index, weights), expected in zip(indexed, fresh_printed, strict=True):
            one, other = solve._row_entries(printed, index, weights)
            assert one[0] is other[0]
            assert [one] == solve._row_entries(printed[1:], index, weights) == expected
        assert solve._exact_rows(exprs, *indexed[0]) == [form[:2] for form, _ in first]
    finally:
        solve._solve_memo.reset(token)
    assert len([key for key in memo if key[0] == "rows"]) == len(cases)


def test_lexicographic_memo_keeps_no_failure_but_the_infeasible_one_names_its_own_rows():
    """An unbounded solve raises again on a repeat; an infeasible one is remembered (as `_solve_axis` does) and its
    conflict names the repeat's rows and its constraint set."""
    token = solve._solve_memo.set({})
    try:
        for _ in range(2):
            with pytest.raises(solve.Unbounded):
                solve._lexicographic_max(_rows([({A: 1}, 1)]), [A, B], [B], "width", {})
        conflicts = []
        for name in ("first", "second"):
            rows = [(expr, f"{name} {why}") for expr, why in _rows([({A: 1}, -1), ({A: -1}, -1)])]
            with pytest.raises(solve.Infeasible) as raised:
                solve._lexicographic_max(rows, [A], [A], "width", {}, None, name)
            assert name in str(raised.value)
            conflicts.append(set(raised.value.conflict.rows))
        assert conflicts == [{"first row 0", "first row 1"}, {"second row 0", "second row 1"}]
    finally:
        solve._solve_memo.reset(token)


@pytest.mark.parametrize("rows, expected", [([], "kUnbounded"), ([([1.0, 0.0], -1.0), ([-1.0, 0.0], -1.0)], "kInfeasible")])
def test_unbounded_or_infeasible_is_resolved_by_a_feasibility_solve(rows, expected):
    """HiGHS may answer "unbounded or infeasible"; `_run` settles it (feasible rows: unbounded) and leaves the objective."""
    status = highspy.HighsModelStatus
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = 2, len(rows)
    lp.col_cost_ = np.array([0.0, -1.0])
    lp.col_lower_, lp.col_upper_ = np.full(2, -highspy.kHighsInf), np.full(2, highspy.kHighsInf)
    lp.row_lower_, lp.row_upper_ = np.full(len(rows), -highspy.kHighsInf), np.array([b for _, b in rows], dtype=float)
    a = sparse.csc_matrix(np.array([r for r, _ in rows], dtype=float).reshape(len(rows), 2))
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = a.indptr, a.indices, a.data
    model = highspy.Highs()
    model.setOptionValue("output_flag", False)
    model.passModel(lp)

    class Ambiguous:                      # reports the first solve as ambiguous, as HiGHS may
        def __init__(self):
            self.first = True

        def __getattr__(self, name):
            return getattr(model, name)

        def getModelStatus(self):
            if self.first:
                self.first = False
                return status.kUnboundedOrInfeasible
            return model.getModelStatus()

    assert solve.highs_status(Ambiguous()) == getattr(status, expected)
    assert list(model.getLp().col_cost_) == [0.0, -1.0]

@pytest.mark.parametrize("infeasible", [True, False])
def test_coupled_ray_reports_desiderata_fallback(monkeypatch, infeasible):
    graph = SimpleNamespace(params={})
    variable = Var("mu", "weight")
    unmet, conflicts = {}, {}

    real_solver = solve._solve_axis

    def axis_solver(rows, variables, order, axis, pinned, desiderata=()):
        if desiderata and infeasible:
            impossible = [(Affine(Mono(), ((variable, F(1)),)), "upper"),
                          (Affine(Mono.of(width=1), ((variable, F(-1)),)), "lower")]
            return real_solver(impossible, variables, order, axis, pinned)
        return {variable: Fraction(0)}

    monkeypatch.setattr(solve, "_solve_axis", axis_solver)
    solve._couplings(graph, [], (), lambda w: (), [variable], [variable], ["width", "depth"],
                     {variable: {}}, lambda w, hold=False: {}, lambda values, w: object(),
                     lambda: (object(),), lambda d, w: ("non_lazy",), unmet=unmet,
                     conflicts=conflicts, describe=lambda error, w, pinned, point, candidate: (
                         solve._conflict(error, "") if infeasible else solve._still_violates(error)))
    ray = "depth=1, width=1"
    if infeasible:     # stability proves the desiderata infeasible on the ray: a conflict, not a kept fallback
        assert unmet == {} and set(conflicts) == {ray}
        assert "HiGHS Infeasible; stability constraints are infeasible" in str(conflicts[ray])
    else:
        assert conflicts == {} and set(unmet) == {ray}
        assert unmet[ray] == ("order solution kept: the enforced solution still violates non_lazy (the desiderata are "
                              "not shown unattainable)")
    reported = str(conflicts.get(ray, unmet.get(ray)))
    assert "Fraction(" not in reported and "{'" not in reported


def test_couplings_combine_independent_axis_groups(monkeypatch):
    """Independent envelopes f=min(a,b) and g=min(c,d) combine into all four pieces of f + g."""
    axes = ["a", "b", "c", "d"]
    variable = Var("mu", "weight")

    def axis_solver(rows, variables, order, weights, pinned, desiderata=()):
        rate = lambda axis: weights.get(axis, F(0))
        return {variable: min(rate("a"), rate("b")) + min(rate("c"), rate("d"))}

    monkeypatch.setattr(solve, "_solve_axis", axis_solver)
    envelopes, _, _, _, _ = solve._couplings(
        SimpleNamespace(params={}), [], (), lambda weights: (), [variable], [variable], axes,
        {variable: {axis: F(0) for axis in axes}}, lambda weights, hold=False: {},
        lambda values, weights: SimpleNamespace(params={}),
    )

    expected = {
        Mono.of(a=1, c=1),
        Mono.of(a=1, d=1),
        Mono.of(b=1, c=1),
        Mono.of(b=1, d=1),
    }
    envelope = envelopes[("mu", "weight")]
    assert envelope.kind == "min"
    assert set(envelope.terms) == expected


def test_couplings_compose_exact_and_sampled_axis_groups(monkeypatch):
    """An exact component must not overwrite a sampled coupling of the same variable."""
    axes = ["a", "b", "c", "d"]
    variable = Var("mu", "weight")
    left, right = Var("bound", "left"), Var("bound", "right")
    rows = [
        (Affine(Mono.of(a=-1), ((left, F(1)),)), "left <= a"),
        (Affine(Mono.of(b=-1), ((left, F(1)),)), "left <= b"),
        (Affine(Mono.of(c=-1), ((right, F(1)),)), "right <= c"),
        (Affine(Mono.of(d=-1), ((right, F(1)),)), "right <= d"),
        (Affine(Mono(), ((variable, F(1)), (left, F(-1)), (right, F(-1)))), "mu <= left + right"),
    ]

    real_explore = solve.explore

    def explore(family, max_regions=None):
        if family.parameters == ("c", "d"):
            raise solve.WorkBudgetExceeded(0)
        return real_explore(family, max_regions=max_regions)

    monkeypatch.setattr(solve, "explore", explore)
    envelopes, labels, unchecked, _, _ = solve._couplings(
        SimpleNamespace(params={}), rows, (), lambda weights: (), [variable, left, right], [variable, left, right],
        axes,
        {item: {axis: solve._solve_axis(rows, [variable, left, right], [variable, left, right], axis, {})[item]
                for axis in axes} for item in (variable, left, right)}, lambda weights, hold=False: {},
        lambda values, weights: SimpleNamespace(params={}),
    )

    envelope = envelopes[("mu", "weight")]
    assert envelope.at({"a": F(5), "b": F(2), "c": F(7), "d": F(3)}) == 5
    assert "(a, b): certified fixed-support atlas" in labels[str(variable)].reason
    assert "(c, d): sampled-on-budget:" in labels[str(variable)].reason
    assert "budget exhausted after 0 work units" in labels[str(variable)].reason
    assert unchecked == []


def test_solve_composes_certified_and_budget_sampled_components(monkeypatch):
    """The solve-level result keeps an exact component when another component exhausts its atlas budget."""


    graph = Graph()
    graph.params["weight"] = Param("weight", ())
    variable = Var("mu", "weight")
    sigma = Var("sigma", "weight")
    left, right = Var("bound", "left"), Var("bound", "right")
    rows = [
        (Affine(Mono.of(a=-1), ((left, F(1)),)), "left <= a"),
        (Affine(Mono.of(b=-1), ((left, F(1)),)), "left <= b"),
        (Affine(Mono.of(c=-1), ((right, F(1)),)), "right <= c"),
        (Affine(Mono.of(d=-1), ((right, F(1)),)), "right <= d"),
        (Affine(Mono(), ((variable, F(1)), (left, F(-1)), (right, F(-1)))), "mu <= left + right"),
        (Affine(Mono(), ((sigma, F(1)),)), "sigma <= 0"),
        (Affine(Mono(), ((sigma, F(-1)),)), "sigma >= 0"),
    ]
    order = [variable, left, right, sigma]
    pruning = solve.Pruning((), (), ())
    built = solve.Build(rows=rows, stability=(), desiderata=(), reads=(), exempt=(), attained_compared=(),
                        divided=frozenset(), forward_attainment={}, imposed=(), pruning=pruning, terms={},
                        frozen_terms=frozenset(), pieces={}, held=frozenset(), frozen_reads=frozenset(),
                        frozen_params=frozenset(), capped=frozenset(), known_read=frozenset(), carried_reads={},
                        met={})
    monkeypatch.setattr(solve, "build", lambda *args, **kwargs: built)
    monkeypatch.setattr(solve, "_objective_segments", lambda *args: [(None, list(order))])   # one op-free segment

    def evaluated(g, scales, assumptions, factors, unsettled=False):
        result = SimpleNamespace(mu=scales["weight"].mu, grad=Mono())
        return solve.Derivation(g, assumptions, {"weight": result}, {}, {}, {}, {})

    monkeypatch.setattr(solve, "_evaluated", evaluated)
    real_explore = solve.explore

    def explore(family, max_regions=None):
        if family.parameters == ("c", "d"):
            raise solve.WorkBudgetExceeded(0)
        return real_explore(family, max_regions=max_regions)

    monkeypatch.setattr(solve, "explore", explore)
    derivation = solve._solve(
        graph, solve.Assumptions(desiderata=()), (), {}, set(), {}, {}, frozenset(), couplings=True,
    )

    rule = derivation.params["weight"].mu
    assert rule.at({"a": F(5), "b": F(2), "c": F(7), "d": F(3)}) == 5
    assert "(a, b): certified fixed-support atlas" in derivation.coupled[str(variable)].reason
    assert "(c, d): sampled-on-budget: budget exhausted after 0 work units" in derivation.coupled[str(variable)].reason


def test_joint_witness_shortages_do_not_survive_rejection_of_the_whole_vector(monkeypatch):
    from tensor_engine.errors import ScaleTooComplex
    g = Graph(positions=Mono.of(positions=1))
    n = g.dim("n", width=1)
    x = g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), "relu")
    y = g.act(g.linear(x, n, "W_h"), "silu", "smooth")
    g.loss(g.linear(g.act(y, "tanh", "read"), g.dim("out"), "out"), CROSS_ENTROPY)

    def derive():
        return derive_for(g, ADAM, Assumptions(desiderata=("nondegenerate",)), init={"W_h": Mono.of(width=-1)})

    coupled = derive()
    assert coupled.coupled and coupled.open_rays == {"width=1", "positions=1, width=1"}
    evaluate = solve._evaluated

    def capped(graph, scales, *args, **kwargs):
        if any(isinstance(s.mu, Envelope) for s in scales.values()):
            raise ScaleTooComplex("probe limit")
        return evaluate(graph, scales, *args, **kwargs)

    # A boundary sample is labelled like an axis, but its diagnostic still belongs to the joint trial.
    couplings = solve._couplings
    boundary = solve.ray_label({"positions": F(1), "width": F(0)})
    assert boundary == "positions=1"

    def sampled(*args, **kwargs):
        result = couplings(*args, **kwargs)
        kwargs["opened"].add(boundary)
        return result

    monkeypatch.setattr(solve, "_couplings", sampled)
    monkeypatch.setattr(solve, "_evaluated", capped)
    kept = derive()
    assert not kept.coupled and kept.open_rays == {"width=1"}
    assert kept.trained("smooth").at({"positions": 1, "width": 1}) == F(-1, 2)
    assert any(r.op == "read" for r in kept.degenerate())


@pytest.mark.parametrize("outcome", [None, "failed exact check", solve.DesiderataConflict("conflict", None)])
def test_a_floated_trials_diagnostics_are_discarded_with_its_component(monkeypatch, outcome):
    """On the diagonal the floated init is -1 and misses the witness. Without an atlas this trial is
    discarded; the retry at the held product -2 meets the witness."""
    graph = Graph()
    graph.params["weight"] = Param("weight", ())
    sigma = Var("sigma", "weight")
    rows = [(Affine(Mono.of(**{axis: 1}), ((sigma, F(1)),)), "init bound") for axis in ("a", "b")]
    wanted = witnessed("non_lazy", (Affine.var(sigma),), "sigma <= 0")
    seen, opened, conflicts, unmet, described = set(), set(), {}, {}, []

    def pins(w, hold=False):
        return {sigma: -sum(w.values())} if hold else {}

    def evaluated(solution, weights):
        value = solution[sigma]["t"]
        seen.add(value)
        return SimpleNamespace(value=value, params={})

    def describe(error, w, held, point, candidate):
        described.append((point.value, candidate.value))
        return outcome

    monkeypatch.setattr(solve, "PARAMETRIC_REGION_BUDGET", 0)
    _, _, notes, _, _ = solve._couplings(
        graph, rows, (), lambda w: (), [sigma], [sigma], ["a", "b"], {sigma: {"a": F(-1), "b": F(-1)}},
        pins, evaluated, lambda: (wanted,), lambda d, w: ("non_lazy",) if d.value == -1 else (),
        conflicts=conflicts, unmet=unmet, describe=describe, opened=opened)
    assert described == [(-1, -1)] and seen == {-1, -2} and any(note.kind is Checked.HELD for note in notes)
    assert not opened and not conflicts and not unmet


@pytest.mark.parametrize("outcome", [None, "failed exact check", solve.DesiderataConflict("conflict", None)])
def test_a_rejected_composition_keeps_no_diagnostics_of_its_trials(outcome):
    """The pairwise caps compose to -max(a,b)-max(c,d); a further cap at -3/5 of the sum
    breaks that fit on the diagonal, so mu reverts to -a-b-c-d."""
    v = Var("mu", "W")
    rows = [(Affine(Mono.of(**{i: 1, j: 1}), ((v, F(1)),)), "pair") for i in "ab" for j in "cd"]
    rows.append((Affine(Mono.of(**dict.fromkeys("abcd", F(3, 5))), ((v, F(1)),)), "extra"))
    wanted = witnessed("non_lazy", (-Affine.var(v),), "mu >= 0")
    opened, conflicts, unmet, trials = set(), {}, {}, []
    def describe(error, w, pinned, point, candidate):
        trials.append(w)
        return outcome
    maps, _, notes, _, _ = solve._couplings(
        Graph(), rows, (), lambda w: (), [v], [v], list("abcd"), {v: dict.fromkeys("abcd", F(-1))},
        lambda *_: {}, lambda p, w: SimpleNamespace(params={}, rates=w), lambda: (wanted,),
        lambda d, w: ("non_lazy",) if len(d.rates) == 4 else (), describe=describe,
        opened=opened, conflicts=conflicts, unmet=unmet)
    assert trials and not maps and any(note.kind is Checked.KEPT for note in notes)
    assert not opened and not conflicts and not unmet


@pytest.mark.parametrize("bounds, adopted", [((Mono.of(a=3), Mono.of(b=3)), False), ((Mono.of(a=1, b=1),), True)])
def test_a_joint_ray_binds_only_where_its_enforced_solution_is_returned(monkeypatch, bounds, adopted):
    """mu <= -a, mu <= -b, desideratum mu <= -bound for some bound: the order violates it on the joint rays. Enforced
    under the disjunction (-3a or -3b), the rays' maxima min(-max(a, b), max(-3a, -3b)) are no min or max of linear
    pieces: the per-axis product is kept, so the rays' binding records go with the discarded solutions. Under -(a + b)
    the enforced maximum is the product itself: returned, it binds where enforced."""
    graph = Graph()
    graph.params["weight"] = Param("weight", ())
    x, sigma = Var("mu", "weight"), Var("sigma", "weight")
    rows = [(Affine(Mono.of(a=1), ((x, F(1)),)), "mu <= -a"), (Affine(Mono.of(b=1), ((x, F(1)),)), "mu <= -b"),
            (Affine(Mono(), ((sigma, F(1)),)), "sigma <= 0"), (Affine(Mono(), ((sigma, F(-1)),)), "sigma >= 0")]
    lazy = witnessed("non_lazy", tuple(Affine(bound, ((x, F(1)),)) for bound in bounds), "mu")
    order = [x, sigma]
    built = solve.Build(rows=rows, stability=(), desiderata=(lazy,), reads=(), exempt=(), attained_compared=(),
                        divided=frozenset(), forward_attainment={}, imposed=(), pruning=solve.Pruning((), (), ()),
                        terms={}, frozen_terms=frozenset(), pieces={}, held=frozenset(), frozen_reads=frozenset(),
                        frozen_params=frozenset(), capped=frozenset(), known_read=frozenset(), carried_reads={},
                        met={})
    real_along = solve.along_graph

    def along(g, rates):
        out = real_along(g, rates)
        out.rates = rates           # the ray an evaluation is along, for `violates`
        return out

    def evaluated(g, scales, assumptions, factors, unsettled=False):
        return solve.Derivation(g, assumptions, {"weight": SimpleNamespace(mu=scales["weight"].mu, grad=Mono())},
                                {}, {}, {}, {})

    def violates(d, assumptions, weights, seek_witness=False):
        rates = getattr(d.graph, "rates", weights)
        value = d.params["weight"].mu.get(next(iter(weights)))
        return ("non_lazy",) if all(value > -bound.at(rates) for bound in bounds) else ()

    monkeypatch.setattr(solve, "build", lambda *args, **kwargs: built)
    monkeypatch.setattr(solve, "_objective_segments", lambda *args: [(None, list(order))])
    monkeypatch.setattr(solve, "PARAMETRIC_REGION_BUDGET", 0)
    monkeypatch.setattr(solve, "along_graph", along)
    monkeypatch.setattr(solve, "_violates", violates)
    monkeypatch.setattr(solve, "_evaluated", evaluated)
    d = solve._at_returned_rules(graph, solve._solve(graph, solve.Assumptions(), (), {}, set(), {}, {}, frozenset(),
                                                     couplings=True))
    assert d.params["weight"].mu == Mono.of(a=-1, b=-1)
    assert bool(d.enforced) is adopted and set(d.enforced) <= {"non_lazy"}
    assert ("weight" in d.bound.get("non_lazy", ())) is adopted
    for label in d.enforced.get("non_lazy", ()):
        rates = {axis: F(rate) for axis, rate in (item.split("=") for item in label.split(", "))}
        assert d.params["weight"].mu.at(rates) == max(-bound.at(rates) for bound in bounds) < -max(rates.values())


def test_a_joint_only_witness_gap_keeps_the_stable_order_point():
    """mu <= 0. The sufficient row mu <= -min(a,b) has a feasible, strictly
    smaller optimum only on the joint ray. The full term is unit at mu = 0."""
    from dataclasses import replace
    v = Var("mu", "W")
    rows = [(Affine.var(v), "stability")]
    witnesses = tuple(Affine.var(v) + Mono.of(**{axis: 1}) for axis in ("a", "b"))
    row = replace(witnessed("non_lazy", witnesses, "partial"), possible=(Affine.var(v),))
    diagonal = {"a": F(1), "b": F(1)}
    assert solve._solve_axis(rows, [v], [v], diagonal, {}, (row,))[v] == -1
    assert solve._solve_axis(rows, [v], [v], diagonal, {}, (row.necessary(),))[v] == 0
    opened, bound = set(), []
    maps, _, _, _, _ = solve._couplings(
        Graph(), rows, (), lambda w: (), [v], [v], list(diagonal), {v: dict.fromkeys(diagonal, F(0))},
        lambda *_: {}, lambda p, w: SimpleNamespace(params={}, mu=p[v]["t"], limit=-min(w.values())),
        lambda: (row,), lambda d, w: ("non_lazy",) if d.mu > d.limit else (),
        needs_enforcement=lambda d, w: d.mu > 0, opened=opened, bound=bound)
    assert not maps and not bound and opened == {"a=1, b=1"}


def test_coupled_piece_slopes_remain_exact_above_denominator_64(monkeypatch):
    variable = Var("mu", "weight")

    def axis_solver(rows, variables, order, weights, pinned, desiderata=()):
        rate = lambda axis: weights.get(axis, F(0))
        return {variable: min(rate("a") / 65, rate("b") / 65)}

    monkeypatch.setattr(solve, "_solve_axis", axis_solver)
    envelopes, _, _, _, _ = solve._couplings(
        SimpleNamespace(params={}), [], (), lambda weights: (), [variable], [variable], ["a", "b"],
        {variable: {"a": F(0), "b": F(0)}}, lambda weights, hold=False: {},
        lambda values, weights: SimpleNamespace(params={}),
    )

    envelope = envelopes[("mu", "weight")]
    assert envelope.kind == "min"
    assert set(envelope.terms) == {Mono.of(a=F(1, 65)), Mono.of(b=F(1, 65))}


def test_couplings_adopt_symbolically_distinct_narrow_cone_map():
    """A verified piece is adopted even when the old small ray grid cannot see it."""
    variable = Var("mu", "weight")
    bounds = (Mono.of(u=1, v=F(-1499, 1000)),
              Mono.of(u=-1, v=F(1501, 1000)), Mono())
    rows = [(Affine(-bound, ((variable, F(1)),)), f"bound {index}")
            for index, bound in enumerate(bounds)]
    values = {variable: {"u": F(-1), "v": F(-1499, 1000)}}
    envelopes, labels, unchecked, _, _ = solve._couplings(
        SimpleNamespace(params={}), rows, (), lambda weights: (), [variable], [variable], ["u", "v"],
        values,
        lambda weights, hold=False: {}, lambda values, weights: SimpleNamespace(params={}),
    )

    envelope = envelopes[("mu", "weight")]
    assert envelope.at({"u": F(3), "v": F(2)}) == 0
    assert labels[str(variable)].kind is Checked.CERTIFIED
    assert labels[str(variable)].reason.startswith("certified for fixed-support component")
    assert unchecked == []


def test_failed_interior_ray_discards_all_partially_fitted_pieces(monkeypatch):
    variable = Var("mu", "weight")
    interior = solve._rays(2, (1, 2, 4))
    failed_ray = interior[len(interior) // 2]

    def axis_solver(rows, variables, order, weights, pinned, desiderata=()):
        ray = tuple(int(weights.get(axis, 0)) for axis in ("a", "b"))
        divisor = np.gcd.reduce(ray) if any(ray) else 1
        if tuple(x // divisor for x in ray) == failed_ray:
            raise solve.Infeasible("probe failure")
        return {variable: min(weights.get("a", F(0)), weights.get("b", F(0)))}

    monkeypatch.setattr(solve, "_solve_axis", axis_solver)
    envelopes, sampled, unchecked, _, _ = solve._couplings(
        SimpleNamespace(params={}), [], (), lambda weights: (), [variable], [variable], ["a", "b"],
        {variable: {"a": F(0), "b": F(0)}}, lambda weights, hold=False: {},
        lambda values, weights: SimpleNamespace(params={}),
    )

    assert envelopes == {}
    assert sampled == {}
    assert unchecked == [Verdict(Checked.KEPT, None, f"every sigma / mu / alpha over (a, b): no stable point along "
                                                     f"a={failed_ray[0]}, b={failed_ray[1]} (probe failure)")]


def test_a_joint_ray_whose_evaluation_outgrows_the_scale_cap_is_recorded_failed(monkeypatch):
    """A joint ray whose evaluation's stream outgrows the scale cap is not evaluated: the ray is failed with the cap as
    its reason (not as a ray with no stable point) and the per-axis product kept, as for one that does not settle."""
    variable = Var("mu", "weight")
    capped_ray = solve._rays(2, (1, 2, 4))[0]

    def evaluate_at(values, weights):
        if tuple(int(weights.get(axis, 0)) for axis in ("a", "b")) == capped_ray:
            capped_stream(monkeypatch)
        return SimpleNamespace(params={})

    monkeypatch.setattr(solve, "_solve_axis", lambda rows, variables, order, weights, pinned, desiderata=(): {
        variable: min(weights.get("a", F(0)), weights.get("b", F(0)))})
    envelopes, sampled, unchecked, _, _ = solve._couplings(
        SimpleNamespace(params={}), [], (), lambda weights: (), [variable], [variable], ["a", "b"],
        {variable: {"a": F(0), "b": F(0)}}, lambda weights, hold=False: {}, evaluate_at)
    assert envelopes == {} and sampled == {}
    (note,) = unchecked
    assert note.kind is Checked.KEPT and note.owners is None
    assert note.reason.startswith(f"every sigma / mu / alpha over (a, b): not evaluated along a={capped_ray[0]}, "
                                  f"b={capped_ray[1]} (outgrew the scale cap: {CAPPED}")


def test_an_enforced_joint_ray_whose_evaluation_outgrows_the_scale_cap_keeps_the_order_solution(monkeypatch):
    """A joint ray solved again with the desiderata, whose evaluation outgrows the scale cap: the order solution is kept
    with the cap as its reason (not shown unattainable), as for an evaluation that does not settle."""
    variable = Var("mu", "weight")
    enforced = []

    def axis_solver(rows, variables, order, weights, pinned, desiderata=()):
        if desiderata:
            enforced.append(weights)
        return {variable: min(weights.get("a", F(0)), weights.get("b", F(0)))}

    def evaluate_at(values, weights):
        if enforced and enforced[-1] is weights:
            capped_stream(monkeypatch)
        return SimpleNamespace(params={})

    monkeypatch.setattr(solve, "_solve_axis", axis_solver)
    unmet = {}
    solve._couplings(SimpleNamespace(params={}), [], (), lambda weights: (), [variable], [variable], ["a", "b"],
                     {variable: {"a": F(0), "b": F(0)}}, lambda weights, hold=False: {}, evaluate_at,
                     desiderata=lambda: ("probe",), violated=lambda d, weights: ("probe",), unmet=unmet)
    assert enforced and unmet
    assert all(why.startswith(f"order solution kept: {CAPPED}") and why.endswith(solve.NOT_SHOWN)
               for why in unmet.values())


def test_coupled_unmet_is_reported_when_axis_checks_pass():
    """No shipped or zoo-variant model reaches the enforced-axis exact-check fallback (660 derivations), so a patched
    `coupled_unmet` tests its reporting."""
    d = derive_for(mlp(), ADAM)
    assert d.unmet() == {}
    d.coupled_unmet["depth=1, width=1"] = "order solution kept: conflicting requirements"
    assert d.unmet() == {"coupled": d.coupled_unmet}
    assert d.issues == []
    d.unmet()["coupled"].clear()
    assert d.coupled_unmet


@pytest.mark.parametrize("coefficient", [-1.0, 1.0])
def test_polyhedron_equality_dual_certifies_objective(coefficient):
    rows = [({0: F(1)}, F(2))]
    equalities = [({0: F(1)}, F(1))]
    result = Polyhedron(rows, 1).maximize({0: coefficient}, equalities=equalities)
    assert result.optimal
    assert result.x == pytest.approx([1.0])
    assert result.dual[0] >= 0
    assert result.dual[1] == pytest.approx(coefficient)
    assert sum(y * form.get(0, 0) for y, (form, _) in zip(result.dual, rows + equalities)) == pytest.approx(coefficient)
    assert result.value == pytest.approx(coefficient)
    assert sum(y * bound for y, (_, bound) in zip(result.dual, rows + equalities)) == pytest.approx(result.value)


def test_a_reused_highs_instance_solves_cold():
    """`lp._one_shot`'s instance carries nothing between solves: on a face of optima, after other solves of the same
    rows, it returns the vertex and duals of a fresh instance (a new thread's)."""
    rows = [({0: F(1), 1: F(1)}, F(1)), ({0: F(-1)}, F(0)), ({1: F(-1)}, F(0))]
    polyhedron = Polyhedron(rows, 2)

    def tie():
        result = polyhedron.maximize({0: 1.0, 1: 1.0})
        return result.x.tobytes(), result.dual.tobytes(), result.value

    fresh = []
    thread = threading.Thread(target=lambda: fresh.append(tie()))
    thread.start()
    thread.join()
    bigger = Polyhedron([({0: F(1), 1: F(1), 2: F(1)}, F(3)), ({2: F(-1)}, F(0)), ({2: F(1)}, F(2))], 3)
    infeasible = lambda: polyhedron.maximize({0: 1.0}, extra=[({0: F(1)}, F(-1)), ({0: F(-1)}, F(0))])
    unbounded = lambda: Polyhedron([({1: F(1)}, F(1))], 2).maximize({0: 1.0})
    others = [
        lambda: polyhedron.maximize({0: 1.0}),
        lambda: polyhedron.maximize({1: 1.0}),
        infeasible,
        unbounded,
        lambda: farkas_support(rows, 2, {}, [0.0] * 3),
        lambda: farkas_support([({0: F(1)}, F(-1)), ({0: F(-1)}, F(-1))], 1, {}, [1.0, 1.0]),       # infeasible rows
        lambda: bigger.maximize({0: 1.0, 2: 1.0}),
    ]
    assert (infeasible().status, unbounded().status) == ("infeasible", "unbounded")
    for other in others:
        other()
        assert tie() == fresh[0]


def _certifying(call):
    token = solve._solve_certificates.set([])
    try:
        return call()
    finally:
        solve._solve_certificates.reset(token)


CONFLICT_0_1 = r"stability constraints are infeasible; conflicting rows: row 0; row 1$"
CONFLICT_0_1_PINNED = r"; conflicting rows: row 0; row 1, under the pinned values of mu\[a\]$"


def test_nothing_to_maximise_infeasible():
    """With no variable ordered, the rows alone are checked and named, with or without certificates."""
    rows = _rows([({A: 1}, -1), ({A: -1}, -1), ({B: 1}, 5)])        # a <= -1 and a >= 1; b <= 5 is not involved
    with pytest.raises(solve.Infeasible, match=CONFLICT_0_1):
        _certifying(lambda: solve._solve_axis(rows, [A, B], [], "width", {}))
    with pytest.raises(solve.Infeasible, match=CONFLICT_0_1):
        solve._solve_axis(rows, [A, B], [], "width", {})


@pytest.mark.parametrize("order", [[], [A], [B]])
def test_infeasible_only_under_pins_names_the_pins(order):
    """a + b <= 0, b >= 0, a >= -1 are feasible; pinning a = 1 is not, so the witness uses the pinned value."""
    rows = _rows([({A: 1, B: 1}, 0), ({B: -1}, 0), ({A: -1}, 1)])
    assert solve._solve_axis(rows, [A, B], [B], "width", {})[B] == 1
    with pytest.raises(solve.Infeasible, match=CONFLICT_0_1_PINNED):
        _certifying(lambda: solve._solve_axis(rows, [A, B], order, "width", {A: F(1)}))


def _feasible(exact_rows, n, pins=None):
    forms = [[form.get(i, 0) for i in range(n)] for form, _ in exact_rows]
    bounds = [(float(pins[i]),) * 2 if i in (pins or {}) else (None, None) for i in range(n)]
    result = linprog(np.zeros(n), A_ub=np.array(forms, dtype=float).reshape(len(exact_rows), n),
                     b_ub=[float(b) for _, b in exact_rows], bounds=bounds, method="highs")
    return result.status == 0


def _some_case_feasible(elements, n, pins):
    """Whether one choice of an alternative per element has a point (every choice tried)."""
    return any(_feasible(list(case), n, pins) for case in itertools.product(*elements))


def _deletion_filter(elements, n, pins):
    """The canonical conflict by its definition: in reverse order, drop each element the remaining ones do not need,
    then each pin the kept ones do not need."""
    kept = list(range(len(elements)))
    for r in reversed(range(len(elements))):
        rest = [i for i in kept if i != r]
        if not _some_case_feasible([elements[i] for i in rest], n, pins):
            kept = rest
    held = dict(pins)
    for i in sorted(pins, reverse=True):
        free = {j: value for j, value in held.items() if j != i}
        if not _some_case_feasible([elements[r] for r in kept], n, free):
            held = free
    return kept, sorted(held)


def _conflict(elements, n, pins):
    kept, needed = solve._minimal_conflict(elements, n, pins)
    return sorted(kept), needed


def _random_row(rng, n):
    return {i: F(rng.randint(-3, 3)) for i in range(n) if rng.random() < 0.6}, F(rng.randint(-3, 2))


def _random_infeasible_systems(count, cases=False):
    """Random infeasible elements (some with pins); with ``cases``, some of at most 8 elements have two alternatives."""
    rng = random.Random(1 if cases else 0)
    while count:
        n = rng.randint(1, 4)
        elements = [[_random_row(rng, n) for _ in range(2 if cases and rng.random() < 0.4 else 1)]
                    for _ in range(rng.randint(2, 8 if cases else 12))]
        pins = {i: F(rng.randint(-2, 2)) for i in range(n) if rng.random() < 0.25}
        if not _some_case_feasible(elements, n, pins):
            count -= 1
            yield elements, n, pins


def test_conflict_rows_are_minimal():
    """Rows 0 and 2, and rows 1 and 2, are each infeasible; the named set is the deletion filter's in reverse row
    order (row 1 is dropped since rows 0 and 2 still conflict) and every named row is needed."""
    rows = _rows([({A: 1}, -1), ({A: 1}, -2), ({A: -1}, -1), ({B: 1}, 5)])
    exact = [({0: F(1)}, F(-1)), ({0: F(1)}, F(-2)), ({0: F(-1)}, F(-1)), ({1: F(1)}, F(5))]
    named = _conflict([[row] for row in exact], 2, {})[0]
    assert named == [0, 2]
    assert not _feasible([exact[r] for r in named], 2)
    for dropped in named:
        assert _feasible([exact[r] for r in named if r != dropped], 2)
    with pytest.raises(solve.Infeasible, match=r"; conflicting rows: row 0; row 2$"):
        solve._solve_axis(rows, [A, B], [B], "width", {})


@pytest.fixture(scope="module", params=[False, True])
def clean_conflicts(request):
    """The steered witnesses exercise the first 20 systems of the same seeded sequence."""
    return [(system, _conflict(*system)) for system in _random_infeasible_systems(80, request.param)]


def test_conflict_is_the_reverse_order_deletion_filter(clean_conflicts):
    """On random infeasible systems (some with pins; with ``cases``, some elements are case splits) the named elements
    and pins are exactly the plain reverse deletion filter's."""
    for system, conflict in clean_conflicts:
        assert conflict == _deletion_filter(*system), system


def test_conflict_does_not_depend_on_the_solver_witness(monkeypatch, clean_conflicts):
    """Witnesses steered by random objectives, and case splits chosen at random vertices (as another HiGHS build may
    return), differ, yet the named elements and pins do not."""
    systems = clean_conflicts[:20]
    searches = [set() for _ in systems]
    real = solve.Polyhedron
    for seed in range(5):
        rng = random.Random(seed)
        seen = []

        def steered(rows, n, pins, cost):
            support = farkas_support(rows, n, pins, [rng.random() + 0.01 for _ in cost])
            seen.append(None if support is None else tuple(support))
            return support

        class Vertex(real):
            def maximize(self, objective, fixed=None):        # a random vertex of a box-bounded copy
                box = [({i: F(sign)}, F(10**4)) for i in range(self.n) for sign in (1, -1)]
                return real(self.rows + box, self.n).maximize({i: rng.uniform(-1, 1) for i in range(self.n)}, fixed)

        monkeypatch.setattr(solve, "farkas_support", steered)
        monkeypatch.setattr(solve, "Polyhedron", Vertex)
        for k, (system, expected) in enumerate(systems):
            seen.clear()
            assert _conflict(*system) == expected
            searches[k].add(tuple(seen))
    assert sum(len(supports) > 1 for supports in searches) >= 5


@pytest.mark.parametrize("budget", [9, 10])
def test_exact_conflict_refutation_splits_at_its_own_vertex(monkeypatch, budget):
    """The first refutation takes 1 + 2 + 6 nodes at x = 2. The exact pass takes 1 + 3 + 6 at x = 0."""
    empty_solves = 0

    class Vertex(Polyhedron):
        def maximize(self, objective, fixed=None):
            nonlocal empty_solves
            if self.rows:
                return super().maximize(objective, fixed)
            empty_solves += 1
            return lp_module.Result("optimal", 0.0, np.array([2.0 if empty_solves == 1 else 0.0]))

    monkeypatch.setattr(solve, "Polyhedron", Vertex)
    monkeypatch.setattr(solve, "MAX_CASES", budget)
    elements = [[({0: F(1)}, F(0))] * 2, [({0: F(-1)}, F(-1))] * 3]
    if budget == 9:
        with pytest.raises(solve.CaseSplitLimitError, match="the conflict search is too large"):
            solve._minimal_conflict(elements, 1, {})
    else:
        assert solve._minimal_conflict(elements, 1, {}) == ([0, 1], [])
    assert empty_solves == 4  # initial refutation, two deletion probes, final exact refutation


def test_a_conflict_of_pins_alone_is_minimal():
    """Pinning a = 1 against a <= 0 is infeasible with one row and no free variable, and dropping it is feasible."""
    exact = [({0: F(1)}, F(0)), ({1: F(1)}, F(5))]
    assert _conflict([[row] for row in exact], 2, {0: F(1)}) == ([0], [0])


def _broken_witness(monkeypatch):
    """Rows whose infeasibility is certified (exactly, when it is raised) but whose conflict search fails."""
    def broken(*args):
        raise ValueError("could not construct an infeasibility witness")

    monkeypatch.setattr(solve, "_minimal_conflict", broken)
    return _rows([({A: 1}, -1), ({A: -1}, -1)])


def test_an_infeasible_status_without_an_exact_witness_is_undecided(monkeypatch):
    """HiGHS's Infeasible is acted on only with an exact Farkas witness: without one the status is undecided."""
    def broken(*args):
        raise ValueError("could not construct an infeasibility witness")

    monkeypatch.setattr(solve, "infeasibility_witness", broken)
    with pytest.raises(solve.CertificateValidationError, match="HiGHS reports Infeasible, but no exact certificate"):
        solve._solve_axis(_rows([({A: 1}, -1), ({A: -1}, -1)]), [A], [A], "width", {})


UNCERTIFIED = "conflict is not certified: could not construct"


def _assert_every_read_raises(error):
    for _ in range(2):
        with pytest.raises(solve.CertificateValidationError, match=UNCERTIFIED):
            error.reason
        with pytest.raises(solve.CertificateValidationError, match=UNCERTIFIED):
            solve._conflict(error, "")


def test_conflict_is_computed_only_when_read(monkeypatch):
    """A pruned branch pays nothing for its witness; a missing witness raises on every read of `reason`, before and
    after `str` and pickling, which show its failure text."""
    rows = _broken_witness(monkeypatch)
    for order in ([A], []):
        with pytest.raises(solve.Infeasible) as raised:
            solve._solve_axis(rows, [A], order, "width", {})
        _assert_every_read_raises(raised.value)
        assert str(raised.value).endswith(
            "are infeasible (conflict witness failed: [width] HiGHS Infeasible: stability constraints reported "
            "infeasible but its conflict is not certified: could not construct an infeasibility witness)")
        _assert_every_read_raises(raised.value)
        copy = pickle.loads(pickle.dumps(raised.value))
        assert str(copy) == str(raised.value)
        _assert_every_read_raises(copy)
        _assert_every_read_raises(raised.value)


def test_each_read_of_a_failed_witness_raises_a_fresh_error(monkeypatch):
    rows = _broken_witness(monkeypatch)
    with pytest.raises(solve.Infeasible) as raised:
        solve._solve_axis(rows, [A], [A], "width", {})
    tracebacks = []
    for _ in range(3):
        try:
            raised.value.reason
        except solve.CertificateValidationError as error:
            tracebacks.append(traceback.format_exception(error))
    assert len(tracebacks) == 3
    assert len(tracebacks[0]) == len(tracebacks[1]) == len(tracebacks[2])
    assert "could not construct an infeasibility witness" in "".join(tracebacks[2])


def test_str_and_pickling_first_do_not_turn_a_failed_witness_into_text(monkeypatch):
    rows = _broken_witness(monkeypatch)
    with pytest.raises(solve.Infeasible) as raised:
        solve._solve_axis(rows, [A], [A], "width", {})
    assert "(conflict witness failed: " in str(raised.value)
    _assert_every_read_raises(raised.value)
    with pytest.raises(solve.Infeasible) as raised:
        solve._solve_axis(rows, [A], [A], "width", {})
    _assert_every_read_raises(pickle.loads(pickle.dumps(raised.value)))
    _assert_every_read_raises(raised.value)


def test_infeasible_pickles_with_its_conflict():
    rows = _rows([({A: 1}, -1), ({A: -1}, -1), ({B: 1}, 5)])
    with pytest.raises(solve.Infeasible) as raised:
        solve._solve_axis(rows, [A, B], [A], "width", {})
    copy = pickle.loads(pickle.dumps(raised.value))
    assert type(copy) is solve.Infeasible
    assert str(copy) == str(raised.value)
    assert str(copy).startswith("[width] no stable parameterization exists")
    assert copy.reason == raised.value.reason
    assert copy.reason.endswith("; conflicting rows: row 0; row 1")


def test_a_missing_witness_is_visible_in_tracebacks(monkeypatch):
    rows = _broken_witness(monkeypatch)
    with pytest.raises(solve.Infeasible) as raised:
        solve._solve_axis(rows, [A], [A], "width", {})
    text = "".join(traceback.format_exception(raised.value))
    assert "stability constraints are infeasible (conflict witness failed: " in text
    assert "conflict is not certified: could not construct" in text
    assert "str() failed" not in text


def test_a_too_small_witness_is_not_trusted(monkeypatch):
    """A proposed support naming only the first row has no exact witness on it, so the exact witness replaces it and
    the filter keeps both rows. Before the repair the filter dropped the second row on it, and only the final exact
    refutation (finding a point of the first alone) stopped the search."""
    monkeypatch.setattr(solve, "farkas_support",
                        lambda rows, n, pins, cost: None if farkas_support(rows, n, pins, cost) is None else [0])
    exact = [({0: F(1)}, F(-1)), ({0: F(-1)}, F(-1))]
    assert solve._minimal_conflict([[row] for row in exact], 1, {}) == ([0, 1], [])


def test_an_unnamed_conflict_pickles_and_says_why(monkeypatch):
    monkeypatch.setattr(solve, "MAX_CASES", 0)
    with pytest.raises(solve.Infeasible) as raised:
        solve._solve_axis(_rows([({A: 1}, -1), ({A: -1}, -1)]), [A], [A], "width", {})
    assert raised.value.conflict is None
    assert raised.value.reason.endswith("are infeasible; no conflict is named: the conflict search is too large")
    copy = pickle.loads(pickle.dumps(raised.value))
    assert copy.conflict is None and copy.reason == raised.value.reason and str(copy) == str(raised.value)


def test_an_unexpected_conflict_error_is_raised_on_every_read():
    def broken():
        raise RuntimeError("search bug")

    error = solve.Infeasible("x", find=broken)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="search bug"):
            error.conflict


def test_a_failed_exact_reconstruction_of_a_feasible_lp_is_a_certificate_error(monkeypatch):
    rows = _rows([({A: 1}, 1), ({A: -1}, 0)])

    def broken(*args):
        raise Inexact("reconstructed primal point is infeasible")

    monkeypatch.setattr(solve, "rational_point", broken)
    for solved in (lambda: solve._solve_axis(rows, [A], [], "width", {}),
                   lambda: _certifying(lambda: solve._solve_axis(rows, [A], [], "width", {}))):
        with pytest.raises(solve.CertificateValidationError, match="the exact bounds are not attained"):
            solved()          # attainment is shown exactly in every mode, not only when certifying


def test_a_parameterless_growing_sum_has_no_stable_parameterization():
    """A feature sum over the width grows like n^(1/2) and no scale restores it: `derive_for` says so and names
    the op."""
    def graph(operation):
        g = Graph()
        n, one = g.dim("hidden", width=1), g.dim("one", base_size=1)
        g.loss(g.feature_reduce(g.input("x", n), n, one, "total", operation, (-1,), True))
        return g

    with pytest.raises(solve.Infeasible, match=r"conflicting rows: term of F\[total\]; total is O\(1\) at init$"):
        derive_for(graph("sum"), ADAM)
    assert derive_for(graph("mean"), ADAM).unmet() == {}


def test_each_kept_row_is_proved_needed_by_an_exact_point(monkeypatch):
    def broken(*args):
        raise ValueError("could not reconstruct exact primal point")

    monkeypatch.setattr(solve, "rational_point", broken)
    exact = [({0: F(1)}, F(-1)), ({0: F(-1)}, F(-1))]
    with pytest.raises(ValueError, match="could not reconstruct exact primal point"):
        solve._minimal_conflict([[row] for row in exact], 1, {})


@pytest.mark.parametrize("certifying", [False, True])
def test_a_solved_variable_is_fixed_to_its_exact_maximum(certifying):
    """1001 a <= 1 has maximum 1/1001: fixing a rounded 1/1000 would make the next stage (b <= 5) infeasible."""
    rows = _rows([({A: 1001}, 1), ({B: 1}, 5)])
    solve_ = lambda: solve._solve_axis(rows, [A, B], [A, B], "width", {})
    assert (_certifying(solve_) if certifying else solve_()) == {A: F(1, 1001), B: 5}


@pytest.mark.parametrize("certifying", [False, True])
def test_a_later_stage_reads_the_exact_maximum(certifying):
    """1001 a <= 1000 and b <= a: the lexicographic maximum is a = b = 1000/1001, not a rounded 999/1000."""
    rows = _rows([({A: 1001}, 1000), ({B: 1, A: -1}, 0)])
    solve_ = lambda: solve._solve_axis(rows, [A, B], [A, B], "width", {})
    assert (_certifying(solve_) if certifying else solve_()) == {A: F(1000, 1001), B: F(1000, 1001)}


X = [Var("sigma", f"x{i}") for i in range(4)]
DEGENERATE_DUALS = [        # lexicographic LPs (in a +-10 box) whose HiGHS stage dual has a dependent support
    ([({X[0]: -2, X[2]: 3, X[3]: -2}, -1), ({X[0]: 3, X[2]: 2, X[3]: 1001}, 3), ({X[2]: 7, X[3]: -1}, 0),
      ({X[0]: 1, X[1]: 2, X[2]: F(1, 2), X[3]: 3}, 3), ({X[0]: F(1, 2), X[2]: -1, X[3]: 1001}, -1),
      ({X[0]: 7, X[1]: 1001, X[2]: 7, X[3]: -999}, 0)], [X[1], X[0], X[3], X[2]]),
    ([({X[1]: -2, X[2]: -1, X[3]: F(1, 2)}, 0), ({X[0]: 1001, X[1]: 1001}, 1),
      ({X[0]: -999, X[1]: F(1, 2), X[3]: -999}, 1000), ({X[1]: 2, X[2]: 3}, F(1, 3))], [X[0], X[2], X[3], X[1]]),
    ([({X[2]: 1, X[3]: 7}, 3), ({X[0]: -2, X[1]: -1, X[2]: -2, X[3]: 1001}, 1),
      ({X[0]: 7, X[1]: 3, X[2]: 1, X[3]: 7}, 1), ({X[1]: -2, X[2]: 3}, 0), ({X[0]: 7, X[2]: 2, X[3]: 3}, 1000),
      ({X[0]: -999, X[1]: 1, X[2]: 2}, F(1, 3)), ({X[1]: 1001, X[2]: 1001}, 3)], [X[2], X[3], X[1], X[0]]),
    ([({X[1]: -999, X[2]: 1001}, 1), ({X[0]: -999, X[1]: 1001, X[2]: -1}, 3)], [X[0], X[2], X[1]]),
    ([({X[1]: 1001, X[3]: 1}, 0), ({X[0]: -1, X[1]: 1, X[3]: 7}, -1),
      ({X[0]: -2, X[1]: -2, X[2]: 1001, X[3]: 1001}, 3), ({X[0]: 3, X[1]: -2, X[3]: 3}, 1000), ({}, 0),
      ({X[0]: -2, X[2]: 7, X[3]: -2}, 3), ({X[0]: 7}, 1000)], [X[3], X[1], X[2], X[0]]),
]


@pytest.mark.parametrize("spec, order", DEGENERATE_DUALS)
def test_a_degenerate_stage_dual_is_reconstructed_exactly(spec, order):
    """The exact solve on a dependent dual support can go negative; the dual is then solved on a basic support. The
    certified solve (primal == dual at every stage) and the plain one agree."""
    rows = _rows(spec + [({v: sign}, 10) for v in order for sign in (1, -1)])
    certified = _certifying(lambda: solve._solve_axis(rows, order, order, "width", {}))
    assert solve._solve_axis(rows, order, order, "width", {}) == certified


def test_a_tiny_farkas_multiplier_is_kept():
    """x <= -1 and -1e9 x <= 0 conflict with multipliers 1 and 1e-9 (below TOL): the witness keeps both rows."""
    rows = _rows([({A: 1}, -1), ({A: -10**9}, 0), ({B: 1}, 3)])
    with pytest.raises(solve.Infeasible, match=r"; conflicting rows: row 0; row 1$"):
        solve._solve_axis(rows, [A, B], [B], "width", {})


def test_exact_dual_of_a_dependent_support_is_basic():
    """-x <= 0 and 1001 x <= 1001 bound x with y = (1/2, 3/2002) (not 1000-rationalisable); the exact solve on both rows
    sets y_1 = 0 and y_0 = -1, so the dual is solved on a basic support: y = (0, 1/1001)."""
    rows = [({0: F(-1)}, F(0)), ({0: F(1001)}, F(1001))]
    assert exact_dual(rows, (), {0: F(1)}, [0.5, 1.5 / 1001]) == {1: F(1, 1001)}


def _random_forms(rng, count=40):
    value = lambda: F(rng.randint(-40, 40), rng.choice([1, 2, 3, 7, 1000]))
    forms = [{i: value() for i in rng.sample(range(8), rng.randint(0, 6))} for _ in range(count)]
    return forms, [value() for _ in range(8)]


def test_dot_and_combination_equal_the_fraction_sums():
    rng = random.Random(0)
    forms, point = _random_forms(rng)
    for form in forms:
        assert dot(form, point) == sum(c * point[i] for i, c in form.items())
    dual = {r: F(rng.randint(0, 9), rng.choice([1, 4, 1000])) for r in range(len(forms))}
    rows = [(form, F(0)) for form in forms]
    expected: dict[int, F] = {}
    for r, y in dual.items():
        for i, c in forms[r].items():
            expected[i] = expected.get(i, F(0)) + y * c
    assert combination(rows, dual) == expected and list(combination(rows, dual)) == list(expected)


def test_adjusted_equals_the_fraction_difference():
    rng = random.Random(1)
    forms, point = _random_forms(rng)
    for form in forms:
        fixed = {i: point[i] for i in rng.sample(range(8), rng.randint(0, 8))}
        bound = F(rng.randint(-9, 9), rng.choice([1, 3, 1000]))
        got = adjusted((form, bound), fixed)
        assert type(got) is F and got == bound - sum(c * fixed[i] for i, c in form.items() if i in fixed)


def test_a_polyhedron_built_from_the_row_forms_floats_is_the_one_built_from_its_rows():
    """Supplying projected floats gives the same LP matrix, bounds and optima as converting the exact rows."""
    rng = random.Random(3)
    variables = [Var("mu", str(k)) for k in range(6)]
    index = {v: i for i, v in enumerate(variables)}
    for _ in range(60):
        exprs = [Affine(Mono.of(width=F(rng.randint(-9, 9), rng.choice([1, 2, 7]))),
                        tuple((v, F(rng.randint(-5, 5), rng.choice([1, 3, 1000])))
                              for v in rng.sample(variables, rng.randint(0, 4))))
                 for _ in range(rng.randint(0, 12))]
        exprs += [Affine(Mono.of(width=-3), ((v, F(sign)),)) for v in variables for sign in (1, -1)]    # bounded
        forms = [form for form, _ in solve._row_entries(exprs, index, {"width": F(1)})]
        rows = [(exact, bound) for exact, bound, *_ in forms]
        floats = [(form, bound) for _, _, form, bound in forms]
        built, given = Polyhedron(rows, 6), Polyhedron(rows, 6, floats)
        for mine, theirs in zip(built._colwise, given._colwise, strict=True):
            assert np.array_equal(mine, theirs) and mine.dtype == theirs.dtype
        assert np.array_equal(built._upper, given._upper) and built._upper.dtype == given._upper.dtype
        objective = {i: float(rng.randint(-2, 2)) for i in range(6)}
        fixed = {i: F(rng.randint(-2, 2)) for i in rng.sample(range(6), rng.randint(0, 2))}
        first, second = built.maximize(objective, fixed), given.maximize(objective, fixed)
        assert (first.status, first.value) == (second.status, second.value)
        for name in ("x", "dual"):
            assert np.array_equal(getattr(first, name), getattr(second, name))


def test_colwise_is_scipys_csc_of_the_same_rows():
    """`lp._colwise` equals `csr_matrix(...).tocsc()` of the rows (indptr, indices, data, dtypes), with explicit zeros,
    empty rows and empty columns."""
    from tensor_engine.lp import _colwise

    rng = random.Random(5)
    for _ in range(200):
        n = rng.randint(0, 7)
        forms = [{i: rng.choice([0.0, -0.0, 1.5, -2.0, 1 / 3, 1e-9]) for i in rng.sample(range(n), rng.randint(0, n))}
                 for _ in range(rng.randint(0, 8))]
        rows = [i for r, form in enumerate(forms) for i in [r] * len(form)]
        cols = [i for form in forms for i in form]
        data = [c for form in forms for c in form.values()]
        expected = sparse.csr_matrix((data, (rows, cols)), shape=(len(forms), n)).tocsc()
        for mine, theirs in zip(_colwise(forms, n), (expected.indptr, expected.indices, expected.data), strict=True):
            assert np.array_equal(mine, theirs) and mine.dtype == theirs.dtype


def test_farkas_arrays_are_scipys_coo_to_csc():
    """`farkas_support` hands HiGHS the values scipy's COO to CSC (duplicates summed) gives for the same system (HiGHS
    returns lists, so dtypes are not observable)."""
    passed = []

    class Spy:
        def __init__(self, model):
            self.model = model

        def passModel(self, lp):
            passed.append(lp)
            self.model.passModel(lp)

        def __getattr__(self, name):
            return getattr(self.model, name)

    rng = random.Random(6)
    original = lp_module._one_shot
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lp_module, "_one_shot", lambda: Spy(original()))
        for _ in range(40):
            n = rng.randint(1, 6)
            fixed = {i: F(rng.randint(-2, 2), rng.choice([1, 3])) for i in rng.sample(range(n), rng.randint(0, n - 1))}
            rows = [({i: F(rng.choice([0, 1, -1, 2, 5]), rng.choice([1, 2, 7])) for i in rng.sample(range(n), rng.randint(0, n))},
                     F(rng.randint(-3, 3), rng.choice([1, 4]))) for _ in range(rng.randint(1, 8))]
            farkas_support(rows, n, fixed, [0.0] * len(rows))
            free = {i: k for k, i in enumerate(i for i in range(n) if i not in fixed)}
            data, at, columns = [], [], []
            for r, row in enumerate(rows):
                for i, c in row[0].items():
                    if i in free:
                        data.append(float(c))
                        at.append(free[i])
                        columns.append(r)
                rest = adjusted(row, fixed)
                if rest:
                    data.append(float(rest))
                    at.append(len(free))
                    columns.append(r)
            expected = sparse.coo_matrix((data, (at, columns)), shape=(len(free) + 1, len(rows))).tocsc()
            expected.sum_duplicates()
            matrix = passed[-1].a_matrix_
            for mine, theirs in zip((matrix.start_, matrix.index_, matrix.value_),
                                    (expected.indptr, expected.indices, expected.data), strict=True):
                assert list(mine) == theirs.tolist()
    assert len(passed) == 40


def test_rational_cache_equals_a_fresh_rationalisation_for_every_float():
    for value in [0.0, -0.0, 1 / 3, 0.1, 2.5, -7.123456, 1e-12, 1e12, np.float64(0.3), np.float64(1 / 7)]:
        assert rational(value) == F(float(value)).limit_denominator(1000)
        assert rational(value) == F(float(value)).limit_denominator(1000)       # the cached answer
    assert rational(1 / 3) != rational(0.1) and rational(0.1) != rational(0.1 + 1e-4)


def test_joint_rays_require_the_imposed_scales_of_their_axes(monkeypatch):
    """A branch scale imposed along depth (alpha = 1/2) must hold on every ray along depth, the joint ones too: their
    solves request the imposed-scale desideratum, which held inits used to stand in for."""
    joint = []
    real = solve._solve_axis

    def recording(rows, variables, order, axis, pinned, desiderata=()):
        if not isinstance(axis, str) and axis.get("depth"):
            joint.append({item.family for item in desiderata})
        return real(rows, variables, order, axis, pinned, desiderata)

    monkeypatch.setattr(solve, "_solve_axis", recording)
    derive_for(deep_transformer(branch_scale=Mono.of(depth=Fraction(-1, 2))), ADAM)
    assert joint and all("imposed_scale" in families for families in joint)


def test_an_uncertified_atlas_holds_the_crossed_fans_inits(monkeypatch):
    """Where the explorer certifies no atlas for a component whose inits are solved, they are held and reported."""

    def uncertified(family, max_regions=None):
        raise AtlasUncertified("probe")

    monkeypatch.setattr(solve, "explore", uncertified)
    d = derive_for(hourglass(), ADAM)
    assert d.params["merge"].sigma == Mono.of(outer=-1) and d.params["split"].sigma == Mono.of(inner=-1)
    assert any(note.reason.startswith("every sigma over (inner, outer): held") and "(probe)" in note.reason
               for note in d.joint_optimality_unchecked)


def test_moe_block_derives_under_sgd():
    """The router is a crossed fan (width -> experts). Under SGD the coupled derivation does not verify (an open defect:
    envelope-valued shares need not commute with the projection to an axis), so it derives again with the
    crossed fans' inits held: the derivation completes, with the router at its per-axis rule. Its one issue is a lower
    bound: the held init below its joint bound (recorded bounded)."""
    d = derive_for(moe_block("sqrt_softplus"), SGD)
    assert d.params["W_router"].sigma == Mono.of(width=-1)
    (held,) = d.issues
    assert isinstance(held, NotMaximal) and "init is held" in held
    assert held.params == ("W_router",)
    assert ("crossed-fan inits held", "bounded") in {(o.name, o.outcome.value) for o in d.decided}


def test_a_derivation_read_at_trained_streams_refuses_a_gradient_growing_step():
    """`derive` reads a stream after a readout at its start's change, which SGD's steps do not support: parameterize
    refuses rather than render rates that `derive_for(graph, SGD)` would not give."""
    d = derive(readout_into_stack(final_norm=True))
    assert d.assumptions.grown_starts == ("mid",)
    parameterize(d, ADAM)
    with pytest.raises(ValueError, match="a step growing with the gradient does not support"):
        parameterize(d, SGD)


def test_a_weight_read_both_ways_holds_its_init_where_the_desiderata_bind_off_the_atlas():
    """W (a x b) read as declared from x_b into the loss and transposed from x_a into a returned output: per axis the
    desiderata take its init below the stability atlas's min(a^-1/2, b^-1/2) (a^-1 along a). So the atlas is not
    returned (the step is sampled, the init held and reported), and the superseded per-axis solves certify nothing."""
    g = Graph()
    a, b = g.dim("a", a=1), g.dim("b", b=1)
    g.loss(g.linear(g.input("x_b", b, "dense"), a, "W"), CROSS_ENTROPY)
    g.return_inputs.append(g.linear(g.input("x_a", a, "dense"), b, "W.t", shared="W"))
    d = derive(g)
    assert d.unresolved == [] and d.params["W"].sigma == Mono.of(a=-1, b=-1)
    assert d.params["W"].mu == Mono.min(Mono.of(a=-1), Mono.of(b=-1)) and "mu[W]" in d.coupled
    assert [note for note in d.joint_optimality_unchecked if "desiderata leave the certified" in note.reason]
    assert not [note for note in d.joint_optimality_unchecked if "does not reproduce its certificates" in note.reason]


def test_a_component_whose_floated_atlas_fails_is_regrouped_with_the_inits_held(monkeypatch):
    """A crossed init floated on the diagonals joins ``a`` to the (b, c) coupling of a step. When that atlas is not
    certified the inits are held, and the axes are grouped again by the held diagonals: only (b, c) is coupled."""
    sigma, mu = Var("sigma", "w"), Var("mu", "v")

    def axis_solver(rows, variables, order, weights, pinned, desiderata=()):
        free = -weights.get("a", F(0)) + weights.get("c", F(0)) / 2      # off the product on (a, c) and (b, c)
        return {sigma: pinned.get(sigma, free), mu: -max(weights.get("b", F(0)), weights.get("c", F(0)))}

    explored = []

    def over_budget(family, max_regions=None):
        explored.append(family.parameters)
        raise WorkBudgetExceeded("probe")

    monkeypatch.setattr(solve, "_solve_axis", axis_solver)
    monkeypatch.setattr(solve, "explore", over_budget)
    certificates, requests = solve._solve_certificates.set([]), solve._branch_requests.set([])
    try:
        envelopes, _, unchecked, _, _ = solve._couplings(
            SimpleNamespace(params={}, ops=[]), [], (), lambda weights: (), [sigma, mu], [sigma, mu], ["a", "b", "c"],
            {sigma: {"a": F(-1), "b": F(0), "c": F(0)}, mu: {"a": F(0), "b": F(-1), "c": F(-1)}},
            lambda weights, hold=False: {sigma: -weights.get("a", F(0))} if hold else {},
            lambda values, weights: SimpleNamespace(params={}))
    finally:
        solve._branch_requests.reset(requests)
        solve._solve_certificates.reset(certificates)
    assert explored == [("a", "b", "c"), ("b", "c")]
    assert [note for note in unchecked if note.reason.startswith("every sigma over (a, b, c): held")]
    assert set(envelopes) == {("mu", "v")} and envelopes[("mu", "v")] == Mono.min(Mono.of(b=-1), Mono.of(c=-1))


def test_a_sampled_group_with_an_unidentified_piece_is_kept_at_the_product(monkeypatch):
    """One step's coupled rule fits pieces, the other's (a harmonic mean, no min or max of linear pieces) does not: the
    first alone with the second at its product is a rule vector no sampled solve took, so both keep the product."""
    fits, curved = Var("mu", "u"), Var("mu", "v")

    def axis_solver(rows, variables, order, weights, pinned, desiderata=()):
        a, b = weights.get("a", F(0)), weights.get("b", F(0))
        return {fits: -max(a, b), curved: -a * b / (a + b) if a + b else F(0)}

    def over_budget(family, max_regions=None):
        raise WorkBudgetExceeded("probe")

    monkeypatch.setattr(solve, "_solve_axis", axis_solver)
    monkeypatch.setattr(solve, "explore", over_budget)
    envelopes, _, unchecked, _, _ = solve._couplings(
        SimpleNamespace(params={}), [], (), lambda weights: (), [fits, curved], [fits, curved], ["a", "b"],
        {fits: {"a": F(-1), "b": F(-1)}, curved: {"a": F(0), "b": F(0)}}, lambda weights, hold=False: {},
        lambda values, weights: SimpleNamespace(params={}))
    assert envelopes == {}
    assert sorted(note.reason.split(":")[0] for note in unchecked) == ["mu[u]", "mu[v]"]
    assert [note for note in unchecked if note.reason.startswith("mu[u]: a, b coupled with mu[v], whose pieces")]


def test_only_a_floated_crossed_init_is_recorded():
    """mlp_with_positions has no crossed fan (its envelope shares come from a step's coupling): it floats no init, so
    no retry holds one. hourglass's merge and split cross (outer, inner): their inits are floated."""
    assert derive_for(mlp_with_positions(), ADAM).floated_inits == ()
    assert derive_for(hourglass(), ADAM).floated_inits == ("merge", "split")


def test_an_uncertified_atlas_discards_the_floated_diagonal_searches(monkeypatch):
    """When a component's atlas is not certified, its inits are held and the searches its diagonal solve made with them
    free are discarded from the live context lists, the first pair's too (an empty live list is still the live one)."""
    variable = Var("sigma", "w")
    made = []

    def axis_solver(rows, variables, order, weights, pinned, desiderata=()):
        request = [rows, variables, order, dict(weights), dict(pinned), desiderata, None]
        solve._branch_requests.get().append(request)
        made.append(request)
        return {variable: pinned.get(variable, F(0))}

    def uncertified(family, max_regions=None):
        raise AtlasUncertified("probe")

    monkeypatch.setattr(solve, "_solve_axis", axis_solver)
    monkeypatch.setattr(solve, "explore", uncertified)
    certificates, requests = solve._solve_certificates.set([]), solve._branch_requests.set([])
    try:
        solve._couplings(SimpleNamespace(params={}, ops=[]), [], (), lambda weights: (), [variable], [variable],
                         ["a", "b"],
                         {variable: {"a": F(-1), "b": F(0)}},
                         lambda weights, hold=False: {variable: -weights.get("a", F(0))} if hold else {},
                         lambda values, weights: SimpleNamespace(params={}))
        live = solve._branch_requests.get()
    finally:
        solve._branch_requests.reset(requests)
        solve._solve_certificates.reset(certificates)
    floated = made[0]                           # the (a, b) diagonal, inits free: its sigma is off the product
    assert floated[3] == {"a": 1, "b": 1} and not floated[4]
    assert all(request is not floated for request in live)


def test_previous_solve_reads_are_stated():
    """A derivation whose final solve's rows read the previous solve's scales (`solve.Frozen`) states that fixed point
    where `frozen_reads.greatest` does not certify it (here the desiderata are enforced), naming each read, on itself
    and on the parameters those rows bound; one without such a row states nothing."""
    graph = attention_block()
    d = derive_for(graph, ADAM, Assumptions(activation_alignment="independent", value_independence="1/2"))
    zero = {name for name, p in graph.params.items() if p.zero_init}
    built = solve._built(graph, d.assumptions, solve._known(graph, d), zero, {})     # the final solve's build
    assert any(isinstance(why, solve.Frozen) for _, why in built.rows) and built.frozen_reads
    reads = [sorted(v.owner for v in built.frozen_reads if v.kind == kind) for kind in ("F", "T")]
    assert set(reads[0]) <= built.divided           # a saturation's held divisor is one the rules divide by
    fixed_point = previous_solve_fixed_point(*reads, {})
    assert [s for s in d.stated if s.name == fixed_point.name] == [fixed_point]
    assert built.frozen_params and all(fixed_point in d.param_stated[name] for name in built.frozen_params)
    assert all(fixed_point not in stated for name, stated in d.param_stated.items() if name not in built.frozen_params)
    plain = derive_for(mlp(), ADAM)
    assert all(s.name != fixed_point.name for s in plain.stated)


def test_capped_proof_search_is_counted(monkeypatch):
    """A held read whose proof search stops at MAX_PROOF_FORMS is listed on the derivation, and holding it at its
    terms (exact) leaves the rules unchanged."""
    full = derive_for(hdit_graph(), ADAM)
    assert full.proof_forms_capped == ()
    monkeypatch.setattr(solve, "MAX_PROOF_FORMS", 1)
    capped = derive_for(hdit_graph(), ADAM)
    assert capped.proof_forms_capped and all(v.startswith("F[") for v in capped.proof_forms_capped)
    assert ({name: (r.sigma, r.mu) for name, r in capped.params.items()}
            == {name: (r.sigma, r.mu) for name, r in full.params.items()})
    assert capped.factors == full.factors


def test_a_polyhedron_is_its_rows_at_construction_whatever_its_inputs_become():
    """The float forms are copied when the polyhedron is built: a caller changing them afterwards changes neither a
    plain maximisation nor one with extra rows (which rebuilds the model from the forms)."""
    floats = [({0: 1.0}, 1.0)]
    polyhedron = Polyhedron([({0: F(1)}, F(1))], 1, floats)
    floats[0][0][0] = -1.0
    tautology = ({}, F(0))
    assert polyhedron.maximize({0: 1.0}).value == polyhedron.maximize({0: 1.0}, extra=[tautology]).value == 1


def test_rows_infeasible_only_exactly_are_infeasible():
    """x <= 1 and x >= 1 + 2^-54 have no point, but HiGHS reads both bounds as the float 1 and finds x = 1: the exact
    attainment check refuses that optimum and an exact Farkas witness makes the verdict Infeasible, on every path."""
    rows = _rows([({A: 1}, 1), ({A: -1}, -(1 + F(1, 2 ** 54)))])
    assert float(1 + F(1, 2 ** 54)) == 1.0
    for order in ([A], []):
        with pytest.raises(solve.Infeasible, match="infeasible exactly"):
            solve._solve_axis(rows, [A], order, "width", {})


def test_a_split_accepts_a_feasible_piece_only_with_an_exact_point():
    """`_refute`'s float residual proposes the alternative x >= 1 + 2^-54 next to x <= 1 as satisfied; without an exact
    point the piece is split, refuted exactly, and the conflict is named."""
    exact = [({0: F(1)}, F(1)), ({0: F(-1)}, -(1 + F(1, 2 ** 54)))]
    elements = [[exact[0]], [exact[1], exact[1]]]
    found, piece = solve._refute(elements, [0, 1], 1, {}, [], exact=True)
    assert piece is None and found == {0, 1}


@pytest.mark.parametrize("admitted", [False, True])
def test_the_coupling_certificate_requires_the_whole_cone_to_be_admitted(admitted):
    from tests.joint_router import joint_router

    graph = joint_router(-1)
    # The equal-rate diagonal is admitted even in the cone where faster width growth is refused.
    axes = ["width", "depth" if admitted else "experts"]
    var = Var("mu", "unrelated")
    target = Mono.min(*(Mono.of(**{axis: 1}) for axis in axes))
    limits = solve._growth_limits(graph)
    assert not solve.check_ray_domain(limits, dict.fromkeys(axes, F(1)))
    envelopes, certificates, _, _, _ = solve._couplings(
        graph, [(Affine.var(var) - target, "upper")], (), lambda w: (), [var], [var], axes, {var: {}},
        lambda w, hold=False: {}, lambda point, w: SimpleNamespace(params={}), limits=limits)
    if admitted:
        assert envelopes == {("mu", "unrelated"): target}
        assert certificates[str(var)].kind is Checked.CERTIFIED
    else:
        assert not envelopes and not certificates


def test_coupled_admitted_faces_survive_an_excluded_enclosing_cone():
    from tests.joint_router import joint_router

    limits = solve._growth_limits(joint_router())
    var = Var("mu", "independent")
    axes = ["width", "experts", "z"]
    bounds = [Mono.of(**{x: 1}) + Mono.of(**{y: 1}) for x in ("width", "z") for y in ("experts", "z")]
    rows = [(Affine.var(var) - bound, "upper") for bound in bounds]
    graph = joint_router()
    maps, verified, unchecked, _, faces = solve._couplings(
        graph, rows, (), lambda w: (), [var], [var], axes, {var: dict.fromkeys(axes, F(0))},
        lambda w, hold=False: {}, lambda point, w: SimpleNamespace(params={}), limits=limits)
    assert not maps and not verified  # no extension is available to execution
    assert {frozenset(atlas.axes) for atlas in faces.atlases} == {
        frozenset(("width", "z")), frozenset(("experts", "z"))}
    d = solve.Derivation(graph, solve.Assumptions(), {var.owner: SimpleNamespace(mu=Mono(), sigma=None)},
                         {}, {}, {}, {}, ray_limits=limits, face_readings=faces)
    for atlas in faces.atlases:
        assert not solve._excluded_cone(limits, atlas.axes)
        assert d.rules_along(dict.fromkeys(atlas.axes, F(1)))[str(var)] == 1
        assert atlas.at(dict.fromkeys(axes, F(1))) is None
    assert all(d.exponent_at("mu", var.owner, {axis: F(1)}) == 0 for axis in axes)
    assert any("separate from executable rules" in note.reason for note in unchecked)


@pytest.mark.parametrize("with_split", [False, True])
def test_an_admitted_noncoordinate_ray_is_solved_without_extending_the_face_maps(monkeypatch, with_split):
    from tensor_engine.sde import Undetermined
    from tests.joint_router import joint_router

    graph = joint_router(-1)  # width / experts is fixed at equal growth, so the three-axis ray is admitted.
    axes = ["width", "experts", "z"]
    rates = dict.fromkeys(axes, F(1))
    v = Var("mu", "W_logits")
    bounds = (Mono.of(width=1, experts=1), Mono.of(z=1))
    rows = [(Affine.var(v) - bound, "upper") for bound in bounds]
    required = ((witnessed("non_lazy", [bound - Affine.var(v) for bound in bounds], "attain one bound"),)
                if with_split else ())
    limits = solve._growth_limits(graph)
    assert limits and not solve.check_ray_domain(limits, rates)
    expected = solve._solve_axis(rows, [v], [v], rates, {}, required)[v]
    maps, verified, _, _, faces = solve._couplings(
        graph, rows, (), lambda w: required, [v], [v], axes, {v: dict.fromkeys(axes, F(0))},
        lambda w, hold=False: {}, lambda point, w: SimpleNamespace(params={}), limits=limits)
    assert not maps and not verified
    d = solve.Derivation(graph, solve.Assumptions(), {v.owner: SimpleNamespace(mu=Mono(), sigma=None)},
                         {}, {}, {}, {}, ray_limits=limits, face_readings=faces)
    assert len(faces.atlases) == 2
    assert all(d.rules_along(dict.fromkeys(atlas.axes, F(1)))[str(v)] == 1 for atlas in faces.atlases)
    assert d.rules_along(rates)[str(v)] == d.exponent_at("mu", v.owner, rates) == expected == 1
    assert d.params[v.owner].mu == Mono()  # the diagnostic LP does not alter the ordinary coefficient

    # A plausible point without a solve or search certificate is not a reading.
    monkeypatch.setattr(solve, "_solve_axis", lambda *args, **kwargs: {v: expected})
    refused = d.rules_along(rates)
    assert isinstance(refused, Undetermined)
    assert "no certified joint point" in refused.reason
    assert d.exponent_at("mu", v.owner, rates) == refused


def test_admitted_component_atlases_are_not_composed_across_an_exclusion():
    from tests.joint_router import joint_router

    graph = joint_router()
    axes = ["width", "u", "experts", "v"]
    v = Var("mu", "W_logits")
    bounds = [Mono.of(**{x: 1, y: 1}) for x in ("width", "u") for y in ("experts", "v")]
    rows = [(Affine.var(v) - bound, "upper") for bound in bounds]
    limits = solve._growth_limits(graph)
    maps, verified, unchecked, _, faces = solve._couplings(
        graph, rows, (), lambda w: (), [v], [v], axes, {v: dict.fromkeys(axes, F(0))},
        lambda w, hold=False: {}, lambda point, w: SimpleNamespace(params={}), limits=limits)
    assert not maps and not verified
    assert {frozenset(atlas.axes) for atlas in faces.atlases} == {
        frozenset(("width", "u")), frozenset(("experts", "v"))}
    assert [atlas.at(dict.fromkeys(atlas.axes, F(1)))[v] for atlas in faces.atlases] == [1, 1]
    assert any("composed cone crosses the rule domain" in note.reason for note in unchecked)


def test_an_excluded_diagonal_does_not_certify_the_product_on_an_admitted_oblique_ray():
    from tensor_engine.sde import Undetermined
    from tests.joint_router import joint_router

    graph = joint_router(F(-1, 2))  # the member count grows, but the fan-in is fixed on the oblique ray
    limits = solve._growth_limits(graph)
    axes = ["width", "experts"]
    diagonal = dict.fromkeys(axes, F(1))
    oblique = {"width": F(1), "experts": F(2)}
    v = Var("mu", "W_logits")
    rows = [(Affine.var(v) - Mono.of(**{axis: 1}), "upper") for axis in axes]
    assert solve.check_ray_domain(limits, diagonal)
    assert not solve.check_ray_domain(limits, oblique)
    assert solve._solve_axis(rows, [v], [v], oblique, {})[v] == 1

    def unexpected(point, rates):
        pytest.fail(f"the withheld diagonal or oblique ray was solved: {rates}")

    maps, _, _, _, faces = solve._couplings(
        graph, rows, (), lambda w: (), [v], [v], axes, {v: dict.fromkeys(axes, F(0))},
        lambda w, hold=False: {}, unexpected, limits=limits)
    d = solve.Derivation(graph, solve.Assumptions(),
                         {v.owner: SimpleNamespace(mu=maps.get((v.kind, v.owner), Mono()), sigma=None)},
                         {"p": Mono.of(experts=-1)}, {}, {}, {}, ray_limits=limits, face_readings=faces)
    assert list(faces.skipped_diagonals) == [("experts", "width")]
    refusal = d.rules_along(oblique)
    assert isinstance(refusal, Undetermined)
    assert "skipped the excluded diagonal" in refusal.reason
    assert d.exponent_at("mu", v.owner, oblique) == d.exponent_at("forward", "p", oblique) == refusal
    assert d.unsound_along(oblique) == refusal
    assert "outside the rule domain" in d.rules_along(diagonal).reason
    assert all(d.rules_along({axis: F(1)})[str(v)] == 0 for axis in axes)

    derived = derive_for(graph, ADAM)
    assert isinstance(derived.rules_along(oblique), Undetermined)
    assert derived.ray_refusal({"width": F(1), "experts": F(0)}) is None
    projection = derive_for(graph.along(oblique), ADAM)
    assert isinstance(projection.rules_along({"t": F(1)})[str(v)], F)
