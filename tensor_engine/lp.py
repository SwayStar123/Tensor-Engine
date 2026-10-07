"""Linear programs over rows ``form . x <= bound`` with HiGHS (`highspy`): the solves behind `uniqueness` and the solver
certificates.

A `Polyhedron` holds the rows once (sparse); each `maximize` builds a model from them plus any extra rows, with some
variables fixed, and returns the optimum, a primal point and the multipliers of the rows. Everything is floats; the
callers rationalise and repair what they certify (`claims.solver_certificates`).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

import highspy
import numpy as np

from .solve import _run

Row = tuple[dict[int, Fraction], Fraction]       # form . x <= bound


def _sparse():
    from scipy import sparse

    return sparse


@dataclass
class Result:
    status: str                       # "optimal", "unbounded" or "infeasible"
    value: float | None = None        # the maximum
    x: np.ndarray | None = None       # a point attaining it
    dual: np.ndarray | None = None    # row multipliers (rows, extra, equalities); only inequality multipliers are nonnegative

    @property
    def optimal(self) -> bool:
        return self.status == "optimal"


class Polyhedron:
    """``rows`` over ``n`` variables."""

    def __init__(self, rows: Sequence[Row], n: int):
        self.n = n
        self.rows = list(rows)
        self._matrix = self._csr(self.rows, n)
        self._upper = np.array([float(bound) for _, bound in self.rows])

    @staticmethod
    def _csr(rows: Sequence[Row], n: int) -> csr_matrix:
        sparse = _sparse()
        indptr, indices, data = [0], [], []
        for form, _ in rows:
            for i, c in form.items():
                indices.append(i)
                data.append(float(c))
            indptr.append(len(indices))
        return sparse.csr_matrix((data, indices, indptr), shape=(len(rows), n))

    def maximize(self, objective: dict[int, float], fixed: dict[int, Fraction | float] | None = None,
                 extra: Sequence[Row] = (), equalities: Sequence[Row] = ()) -> Result:
        """Return the optimum, primal point and row multipliers; equality multipliers are signed."""
        n = self.n
        matrix, upper = self._matrix, self._upper
        if extra or equalities:
            sparse = _sparse()
            added = list(extra) + list(equalities)
            matrix = sparse.vstack([matrix, self._csr(added, n)], format="csr")
            upper = np.concatenate([upper, [float(bound) for _, bound in added]])
        inf = highspy.kHighsInf
        lower_bounds = np.full(n, -inf)
        upper_bounds = np.full(n, inf)
        for i, value in (fixed or {}).items():
            lower_bounds[i] = upper_bounds[i] = float(value)
        cost = np.zeros(n)
        for i, c in objective.items():
            cost[i] = -float(c)
        csc = matrix.tocsc()
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = n, matrix.shape[0]
        lp.col_cost_, lp.col_lower_, lp.col_upper_ = cost, lower_bounds, upper_bounds
        row_lower = np.full(matrix.shape[0], -inf)
        if equalities:
            row_lower[-len(equalities):] = upper[-len(equalities):]
        lp.row_lower_, lp.row_upper_ = row_lower, upper
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = csc.indptr, csc.indices, csc.data
        model = highspy.Highs()
        model.setOptionValue("output_flag", False)
        model.passModel(lp)
        status = _run(model)
        if status == highspy.HighsModelStatus.kUnbounded:
            return Result("unbounded")
        if status != highspy.HighsModelStatus.kOptimal:
            return Result("infeasible")
        solution = model.getSolution()
        dual = -np.array(solution.row_dual)
        inequalities = len(self.rows) + len(extra)
        dual[:inequalities] = np.maximum(dual[:inequalities], 0.0)
        return Result("optimal", -float(model.getInfo().objective_function_value), np.array(solution.col_value), dual)
