"""Exact lexicographic LP helpers (float HiGHS proposals, exact rational certificates). Scratch only."""
import importlib.util, itertools
from fractions import Fraction as Fr
import numpy as np
_spec = importlib.util.spec_from_file_location("te_lp", "/home/user/Tensor-Engine/tensor_engine/lp.py")
lp = importlib.util.module_from_spec(_spec)
import sys
sys.modules["te_lp"] = lp          # dataclasses resolve the module by name
_spec.loader.exec_module(lp)

def dot(form, x):
    return sum((c * x[i] for i, c in form.items()), Fr(0))

def lex_solve(rows, n, order, fixed=None):
    """Exact lex max of the coordinates `order` over {rows}. Returns (status, values, duals, point).
    duals[k] = lambda^k (row -> multiplier); eta^k is implied: coefficient of combination on earlier targets."""
    fixed = dict(fixed or {})
    poly = lp.Polyhedron(rows, n)
    values, duals = [], []
    res = None
    for t in order:
        res = poly.maximize({t: 1.0}, fixed)
        if res.status != "optimal":
            return res.status, values, duals, None
        dual = lp.exact_dual(rows, fixed, {t: Fr(1)}, res.dual[:len(rows)])
        value = sum((y * lp.adjusted(rows[r], fixed) for r, y in dual.items()), Fr(0))
        assert abs(float(value) - res.value) < 1e-6, (t, value, res.value)
        values.append(value)
        duals.append(dual)
        fixed[t] = value
    if res is None:
        res = poly.maximize({}, fixed)
        if res.status != "optimal":
            return res.status, values, duals, None
    point = lp.rational_point(rows, fixed, poly.maximize({}, fixed).x)
    assert all(dot(f, point) <= b for f, b in rows)
    return "optimal", values, duals, point

def etas(rows, order, duals):
    """eta^k_j: d_k = sum lambda^k_r a_r + sum_{j<k} eta^k_j d_j  (so eta = -coefficient of the combination)."""
    out = []
    for k, dual in enumerate(duals):
        comb = lp.combination(rows, dual)
        comb[order[k]] = comb.get(order[k], Fr(0)) - 1
        eta = {}
        for i, c in comb.items():
            if c:
                assert i in order[:k], ("dual not supported on earlier targets", k, i, c)
                eta[order.index(i)] = -c
        out.append(eta)
    return out

def value_forms(rows, order, duals, shifts):
    """Affine forms of the stage values: v_k(theta) = const + sum_g coef[g] theta_g, from the dual system alone.
    shifts: group -> {row: coefficient of theta_g in that row's bound}."""
    eta = etas(rows, order, duals)
    forms = []
    for k, dual in enumerate(duals):
        const = sum((y * rows[r][1] for r, y in dual.items()), Fr(0))
        coef = {g: sum((y * s.get(r, 0) for r, y in dual.items()), Fr(0)) for g, s in shifts.items()}
        for j, e in eta[k].items():
            const += e * forms[j][0]
            for g in coef:
                coef[g] += e * forms[j][1][g]
        forms.append((const, coef))
    return forms

def max_affine_over_box(const, coef, box):
    """Exact max of const + sum coef[g] theta_g over the box {g: (lo, hi)}."""
    return const + sum((max(c * box[g][0], c * box[g][1]) for g, c in coef.items()), Fr(0))
