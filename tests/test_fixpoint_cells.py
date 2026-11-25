"""`fixpoint._Cells` and `_least_candidates` against their direct definitions on random arrangements: the LP-saving
split (witness points, points past a hyperplane, reused empty certificates) finds the same cells, in the same order,
as one exact LP per sign of every key; each cell's least candidate is the per-cell rule's."""
import random
from fractions import Fraction

import pytest

from tensor_engine import Mono, fixpoint
from tensor_engine._parametric_affine import _strict_witness_uncached
from tensor_engine.exponents import mono_max, mono_min
from tensor_engine.fixpoint import _Cells, _least_candidate, _piece

AXES = ["a", "b", "c", "d"]


def _cells(axes: list[str], forms: list[Mono]) -> _Cells:
    cells = _Cells(axes, forms)
    while cells.more():
        pass
    return cells


def _forms(rng: random.Random, axes: list[str], count: int) -> list[Mono]:
    return [Mono.from_dict({x: rng.randint(-3, 3) for x in axes}) for _ in range(count)]


def _three_lp_cells(cells: _Cells) -> tuple[list[tuple[int, ...]], int]:
    """(the cells as every key's three signs each decided by its own exact LP: no points, no reuse; the LPs)."""
    found, lps = [], [0]

    def split(rows, sign):
        if len(sign) == len(cells.keys):
            found.append(sign)
            return
        for s in (-1, 0, 1):
            more = rows + cells._rows(list(cells.keys)[len(sign)], s)
            lps[0] += 1
            if _strict_witness_uncached(more)[0] is not None:
                split(more, sign + (s,))
    n = len(cells.axes)
    simplex = [(tuple(-Fraction(i == j) for j in range(n)), Fraction(0), False) for i in range(n)]
    split(simplex + [(tuple(Fraction(1) for _ in range(n)), Fraction(1), False),
                     (tuple(Fraction(-1) for _ in range(n)), Fraction(-1), False)], ())
    return found, lps[0]


@pytest.mark.parametrize("seed", range(12))
def test_the_split_finds_the_cells_one_lp_per_sign_finds(seed, monkeypatch):
    rng = random.Random(seed)
    axes = AXES[:rng.randint(2, 4)]
    forms = _forms(rng, axes, rng.randint(3, 7))
    forms += [f - g for f, g in zip(forms, forms[1:])]      # differences: hyperplanes through common faces
    lps = []
    monkeypatch.setattr(fixpoint, "_strict_witness", lambda rows: lps.append(rows) or _strict_witness_uncached(rows))
    cells = _cells(axes, forms)
    reference, reference_lps = _three_lp_cells(cells)
    assert cells.signs == reference and len(reference) > 1
    assert len(lps) < reference_lps


@pytest.mark.parametrize("seed", range(12))
def test_a_certificate_support_is_itself_empty(seed):
    """Random strict systems with no point: the support `_strict_witness` returns has none either (it is reused for
    every system holding it)."""
    rng = random.Random(seed)
    empty = 0
    while empty < 5:
        rows = [(tuple(Fraction(rng.randint(-3, 3)) for _ in range(3)), Fraction(rng.randint(-2, 2)),
                 rng.random() < 0.5) for _ in range(rng.randint(2, 6))]
        point, support = _strict_witness_uncached(rows)
        if point is None:
            empty += 1
            assert _strict_witness_uncached([rows[i] for i in sorted(support)])[0] is None
        else:
            assert not support


def _per_cell(cells: _Cells, sign, candidates, groups):
    """The least candidate at least 0 in every group's set on one cell, each sign read through the form's key."""
    def signed(f):
        key, lead = cells._key(f)
        return 0 if key is None else lead * sign[cells.keys[key]]

    def holds(k, piece):
        f, side = _piece(k, piece)
        return signed(f) * side >= 0
    found = [k for k in candidates if signed(k) >= 0 and all(any(holds(k, p) for p in g) for g in groups)]
    return next((k for k in found if all(signed(k - o) <= 0 for o in found)), None)


@pytest.mark.parametrize("seed", range(12))
def test_the_least_candidate_is_the_per_cell_rule(seed):
    rng = random.Random(seed)
    axes = AXES[:3]
    groups = [[(Fraction(rng.choice([0, 1, 1, 2])) / 2, c) for c in _forms(rng, axes, rng.randint(1, 2))]
              for _ in range(3)]
    candidates = list(dict.fromkeys([Mono()] + [c / (1 - a) for g in groups for a, c in g if a < 1]))
    forms = list(candidates) + [k - o for k in candidates for o in candidates]
    forms += [_piece(k, p)[0] for k in candidates for g in groups for p in g]
    cells = _cells(axes, forms)
    least = _least_candidate(cells, candidates, groups)
    assert [least(sign) for sign in cells.signs] == [_per_cell(cells, sign, candidates, groups) for sign in cells.signs]


def _first_jump(cells: _Cells, values):
    """The first (cell, face) of the double loop over every pair of cells."""
    for i, outer in enumerate(cells.signs):
        for j, face in enumerate(cells.signs):
            if (i != j and values[i] != values[j] and all(f in (o, 0) for o, f in zip(outer, face))
                    and cells.sign(face, values[i] - values[j])):
                return i, j
    return None


@pytest.mark.parametrize("seed", range(12))
def test_the_first_jump_is_the_double_loops(seed):
    """Random values on random arrangements, and values constant on the arrangement of their differences' signs
    (continuous ones read by `_least_candidates` are among them): the same first pair, or None."""
    rng = random.Random(seed)
    axes = AXES[:rng.randint(2, 4)]
    picks = _forms(rng, axes, 3)
    cells = _cells(axes, picks + [a - b for a in picks for b in picks] + _forms(rng, axes, 2))
    random_values = [rng.choice(picks) for _ in cells.signs]
    largest = [next(a for a in picks if all(cells.sign(sign, a - b) >= 0 for b in picks)) for sign in cells.signs]
    for values in (random_values, largest):
        assert cells.jump(values) == _first_jump(cells, values)
    assert _first_jump(cells, random_values) is not None and _first_jump(cells, largest) is None


@pytest.mark.parametrize("seed", range(12))
def test_a_jump_at_the_last_cell_found_is_the_double_loops_on_the_cells_so_far(seed):
    rng = random.Random(seed)
    axes = AXES[:rng.randint(2, 4)]
    picks = _forms(rng, axes, 3)
    cells = _Cells(axes, picks + [a - b for a in picks for b in picks])
    values = []
    while cells.more():
        values.append(rng.choice(picks))
        last = len(values) - 1
        pairs = [(i, last) for i in range(last)] + [(last, j) for j in range(last)]
        assert cells.jumps_at(values) == any(
            values[i] != values[j] and all(f in (o, 0) for o, f in zip(cells.signs[i], cells.signs[j]))
            and cells.sign(cells.signs[j], values[i] - values[j]) for i, j in pairs)


def _outcome(run):
    try:
        return "solved", run()
    except Exception as error:      # noqa: BLE001 -- the outcome compared, whatever it is
        return type(error).__name__, str(error)


@pytest.mark.parametrize("seed", range(20))
def test_stopping_at_the_cell_that_settles_a_parametric_equation_changes_nothing(seed, monkeypatch):
    """x = max over groups of min over pieces c + a x with another variable y as a parameter: the outcome (solution or
    refusal, with its text) is the one every cell's value gives: a +oo runs the check at y = 0, then refuses; a jump
    refuses; else the cells' solution."""
    rng = random.Random(seed)
    groups = [[Mono.from_dict({**{a: rng.randint(-2, 2) for a in AXES[:2]}, "y": rng.randint(0, 1),
                               "x": Fraction(rng.choice([0, 1, 2, 3])) / 2}) for _ in range(rng.randint(1, 2))]
              for _ in range(rng.randint(2, 3))]
    scale = mono_max([mono_min(g) for g in groups])
    read = []       # the outer call's (cells, value of a cell)
    real = fixpoint._least_candidate
    monkeypatch.setattr(fixpoint, "_least_candidate", lambda cells, *rest: read.append((cells, real(cells, *rest)))
                        or read[-1][1])
    early = _outcome(lambda: fixpoint._by_cells("x", scale, frozenset({"x", "y"}), []))
    cells, value = read[0]
    while cells.more():
        pass
    values = [value(sign) for sign in cells.signs]
    if None in values or cells.jump(values):
        at_zero = _outcome(lambda: fixpoint._at_zero("x", scale, ["y"], []))
        assert early[0] == ("_Parametric" if at_zero[0] == "solved" or None not in values else at_zero[0])
    else:
        assert early[0] not in ("_Parametric",)
