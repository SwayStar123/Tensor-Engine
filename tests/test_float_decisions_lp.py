"""Constructed regressions of the LP verdicts HiGHS's floats used to decide (coefficients below its 1e-9 matrix
tolerance, rows off by 2^-40 or 2^-53): a verdict is the exact answer or is refused (`CertificateValidationError`:
HiGHS's answer is not made exact)."""
from contextlib import contextmanager
from fractions import Fraction

import pytest

from tensor_engine import solve
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.errors import CertificateValidationError
from tensor_engine.exponents import Affine, Mono, Var

from tests.witnessed_rows import witnessed

F = Fraction
N = 3
VARIABLES = [Var("mu", f"v{i}") for i in range(N)]


def _affine(form: dict, bound: Fraction) -> Affine:
    return Affine(Mono.of(width=-bound), tuple((VARIABLES[i], c) for i, c in form.items()))


@contextmanager
def _context(certifying: bool, memo: dict | None):
    tokens = [(var, var.set(value)) for var, value in ((solve._solve_certificates, [] if certifying else None),
                                                       (solve._solve_memo, memo))]
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def _desiderata(disjunctions):
    return tuple(witnessed("non_lazy", tuple(_affine(form, bound) for form, bound in d), f"disjunction {k}")
                 for k, d in enumerate(disjunctions))


def _axis(rows, desiderata, order, pins):
    """`solve._solve_axis`'s verdict on the case: ("max", values), ("infeasible", conflict or "undecided"),
    ("unbounded", variable) or ("undecided",)."""
    try:
        solution = solve._solve_axis([(_affine(form, bound), f"row {k}") for k, (form, bound) in enumerate(rows)],
                                     VARIABLES, [VARIABLES[t] for t in order], "width",
                                     {VARIABLES[i]: v for i, v in pins.items()}, desiderata)
    except solve.Infeasible as error:
        try:
            return ("infeasible", error.conflict)
        except CertificateValidationError:
            return ("infeasible", "undecided")
    except solve.Unbounded as error:
        return ("unbounded", error.reason.split(" is unbounded")[0])
    except CertificateValidationError:
        return ("undecided",)
    return ("max", solution)

# ----- constructed regressions -------------------------------------------------------------------------------

TINY = F(1, 10 ** 10)       # below HiGHS's 1e-9 matrix tolerance: dropped from its model


@pytest.mark.parametrize("certifying", [False, True])
@pytest.mark.parametrize("memoised", [False, True])
def test_a_disjunction_holds_only_where_it_holds_exactly(certifying, memoised):
    """Maximise x0 with x0 <= 1, x1 pinned to -10^10, and x0 + 10^-10 x1 <= -2^-40 or <= -2^-39: the exact maximum is
    1 - 2^-40. At x0 = 1 both alternatives fail by 2^-40, which HiGHS's floats (x1's coefficient dropped) read as held.
    Master and #451 before this check returned x0 = 1 (the float residual 2^-40 was below `enforce`'s 1e-9, and the
    completion LP gave no exact point); memoised, the root's maximum comes from the plain solve's memo entry (warm) and
    the desiderata solve is then repeated (a hit)."""
    rows = [({0: F(1)}, F(1))]
    desiderata = _desiderata([[({0: F(1), 1: TINY}, -F(1, 2 ** k)) for k in (40, 39)]])
    pins = {1: F(-10 ** 10)}
    expected = ("max", {VARIABLES[0]: 1 - F(1, 2 ** 40), VARIABLES[1]: pins[1]})
    with _context(certifying, {} if memoised else None):
        if memoised:
            assert _axis(rows, (), [0], pins) == ("max", {VARIABLES[0]: F(1), VARIABLES[1]: pins[1]})
        assert [_axis(rows, desiderata, [0], pins) for _ in range(1 + memoised)] == [expected] * (1 + memoised)


def test_a_float_farkas_support_is_no_refutation():
    """x0 >= 1, x0 <= 10^-10 x1 is feasible (x1 = 10^10); HiGHS drops the 10^-10 and proposes the Farkas support of
    both rows. `_refute` repairs it exactly or finds no refutation (undecided, a ValueError), and caches no core. Master
    and #451 before this repair refuted the node and cached the core, pruning every later node holding both rows;
    `_solve_axis` on these rows is undecided (master raised Infeasible)."""
    elements = [[({0: F(-1)}, F(-1))], [({0: F(1), 1: -TINY}, F(0))]]
    cores = []
    with pytest.raises(ValueError, match="could not repair an infeasibility witness"):
        solve._refute(elements, [0, 1], N, {}, cores)
    assert cores == []
    assert _axis([row for (row,) in elements], (), [0], {}) == ("undecided",)


def test_carriers_decide_each_alternative_exactly():
    """`_carriers` keeps an alternative only where an exact point shows the piece feasible, and drops it only on an
    exact witness. x0 >= 1 with x0 <= 1 - 2^-40 is a tie in HiGHS's tolerance but infeasible: the second alternative
    is the carrier (master took the first). x0 >= 1 with x0 <= 10^-10 x1 is feasible though HiGHS calls it infeasible:
    undecided (master dropped it and, the other alternative infeasible too, reported no feasible choice)."""
    rows = [({0: F(-1)}, F(-1))]
    tie, wide = ({0: F(1)}, 1 - F(1, 2 ** 40)), ({0: F(1)}, F(2))
    assert sc._carriers(rows, N, {}, [[tie, wide]]) == [wide]
    with pytest.raises(CertificateValidationError, match="is not made exact"):
        sc._carriers(rows, N, {}, [[({0: F(1), 1: -TINY}, F(0)), ({0: F(1)}, F(0))]])


def test_carriers_refuse_a_piece_neither_proved_feasible_nor_infeasible():
    """Review: 1 + 2^-54 <= x <= 1 + 2^-53 is feasible, but HiGHS reads both bounds as 1, its point does not
    reconstruct exactly and no Farkas witness exists: `_carriers` refuses (loud), it does not guess either way."""
    rows = [({0: Fraction(-1)}, -(1 + Fraction(1, 2 ** 54))), ({0: Fraction(1)}, 1 + Fraction(1, 2 ** 53))]
    with pytest.raises(CertificateValidationError, match="not made exact"):
        sc._carriers(rows, 1, {}, [[({0: Fraction(1)}, Fraction(2))]])
