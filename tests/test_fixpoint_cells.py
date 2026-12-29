"""`fixpoint._Cells`, `_least_candidate` and `_by_cells` against their direct definitions on random arrangements: the
LP-saving split (witness points, points past a hyperplane, reused empty certificates) finds the same cells, in the same
order, as one exact LP per sign of every key; each cell's least candidate is the per-cell rule's; the first jump is the
double loop's; stopping at the first +oo cell, or at a jump met on an edge, changes no outcome where every cell is
read, and an edge's jump settles exactly some equations the cell search refuses."""
import random
from contextvars import ContextVar
from fractions import Fraction

import pytest

from tensor_engine import Mono, _parametric_affine, exponents, fixpoint
from tensor_engine._parametric_affine import WorkBudgetExceeded, _strict_witness_uncached
from tensor_engine.exponents import _groups, mono_max, mono_min, ray_label
from tensor_engine.fixpoint import _Cells, _least_candidate, _Margin, _piece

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
    add = fixpoint._Margin.add
    monkeypatch.setattr(fixpoint._Margin, "add", lambda self, rows: lps.append(rows) or add(self, rows))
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


@pytest.mark.parametrize("seed", range(12))
def test_the_cells_exact_lp_decides_as_highs_with_certified_supports(seed):
    """`_Margin` on random parts (keys added a few at a time to a copy, as `_Cells` splits): it has a point exactly
    where `_strict_witness_uncached` (HiGHS, exactly repaired) has one, its point satisfies every row (strict ones
    strictly), and the support it returns for none has no point either."""
    rng = random.Random(seed)
    found = set()
    for _ in range(40):
        d = rng.randint(1, 5)
        simplex = [(tuple(-Fraction(i == j) for j in range(d)), Fraction(0), False) for i in range(d)]
        simplex += [(tuple(Fraction(1) for _ in range(d)), Fraction(1), False),
                    (tuple(Fraction(-1) for _ in range(d)), Fraction(-1), False)]
        margin, rows = None, []
        for _ in range(rng.randint(1, 4)):
            added = []
            for _ in range(rng.randint(1, 3)):
                key = tuple(Fraction(rng.randint(-3, 3), rng.choice([1, 2])) for _ in range(d))
                added += _Cells._rows(key, rng.choice([-1, 0, 1]))
            margin = (_Margin(d) if margin is None else margin).copy()
            point, support = margin.add([(fixpoint._integral(row)[0], row[2]) for row in added])
            rows += added
            assert (point is None) == (_strict_witness_uncached(simplex + rows)[0] is None)
            found.add(point is None)
            if point is None:
                assert _strict_witness_uncached(simplex + [rows[i] for i in support])[0] is None
                break
            for form, bound, strict in simplex + rows:
                value = sum(a * x for a, x in zip(form, point))
                assert value < bound if strict else value <= bound
    assert found == {True, False}


def _per_cell(cells: _Cells, sign, candidates, groups):
    """The least candidate at least 0 in every group's set on one cell (each piece (a, c)'s pre-fixed set c + a v <= v),
    each sign read through the form's key."""
    def signed(f):
        key, lead = cells._key(f)
        return 0 if key is None else lead * sign[cells.keys[key]]

    def holds(k, piece):
        a, c = piece
        if signed(k) < 0:
            return False
        return signed(c) <= 0 if a == 1 else signed(k - c / (1 - a)) * (1 if a < 1 else -1) >= 0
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


def _face(face: tuple[int, ...], cell: tuple[int, ...]) -> bool:
    return all(f in (c, 0) for f, c in zip(face, cell))


@pytest.mark.parametrize("seed", range(12))
def test_the_jump_check_at_each_cell_is_the_direct_one(seed):
    """`_Cells.jumps_at` (its walk pruned to the values differing on the last cell, `_Cells._differing`) after each
    cell found, with random values: whether a found cell's value differs from the last's on a face of both, by the
    definition over every pair."""
    rng = random.Random(seed)
    axes = AXES[:rng.randint(2, 4)]
    picks = _forms(rng, axes, 3)
    forms = picks + [a - b for a in picks for b in picks] + _forms(rng, axes, 2)
    cells, values, fired = _Cells(axes, forms), [], set()
    while cells.more():
        values.append(rng.choice(picks))
        last, face = len(values) - 1, cells.signs[-1]
        direct = (any(_face(face, cells.signs[i]) and cells._differ(values[i], values[last], face)
                      for i in range(last))
                  or any(_face(cells.signs[j], face) and cells._differ(values[last], values[j], cells.signs[j])
                         for j in range(last)))
        assert cells.jumps_at(values) == direct
        fired.add(direct)
    assert fired == {True, False}


def _outcome(run):
    """(what ``run`` returned or raised, with the text; the search steps it charged)."""
    taken = exponents._steps()
    try:
        found = "solved", str(run())
    except Exception as error:      # noqa: BLE001 -- the outcome compared, whatever it is
        found = type(error).__name__, str(error)
    return found, exponents._steps() - taken


def _equation(seed: int, stretch: int = 1) -> Mono:
    """A random x = max over groups of min over pieces c + a x with y a parameter, axis a's powers times ``stretch``."""
    rng = random.Random(seed)
    groups = [[Mono.from_dict({**{a: rng.randint(-2, 2) * (stretch if a == "a" else 1) for a in AXES[:2]},
                               "y": rng.randint(0, 1), "x": Fraction(rng.choice([0, 1, 2, 3])) / 2})
               for _ in range(rng.randint(1, 2))] for _ in range(rng.randint(2, 3))]
    return mono_max([mono_min(g) for g in groups])


@pytest.mark.parametrize("edges", [True, False], ids=["edges", "cells only"])
def test_stopping_at_the_cell_that_decides_changes_nothing(edges, monkeypatch):
    """x = max over groups of min over pieces c + a x, with or without another variable y as a parameter: the outcome
    (solution or refusal with its text, and the search steps charged) is the one every cell gives (the plain per-cell
    rule: the jump exits off, values by the per-cell rule): with y, a +oo cell runs the check at y = 0, then refuses,
    and a jump refuses when no cell is +oo (every group with a piece of slope below 1 or slope 1 and constant 0);
    without, the first +oo cell diverges. Some draws stop at a +oo cell; with a jump, the others stop at one met on the
    simplex's edges before any cell is found (`_Cells.jumps_on_edges`), or at one met among the cells (every jump with
    that off; with it on, those on no edge)."""
    if not edges:
        monkeypatch.setattr(_Cells, "jumps_on_edges", lambda self, value: False)
    stops = set()
    for seed in range(60):
        scale = _equation(seed)
        read = []       # the outer call's (cells, candidates, groups)
        real = fixpoint._least_candidate
        monkeypatch.setattr(fixpoint, "_least_candidate", lambda *args: read.append(args) or real(*args))
        early = _outcome(lambda: fixpoint._by_cells("x", scale, frozenset({"x", "y"}), []))
        monkeypatch.setattr(fixpoint, "_least_candidate", real)
        cells, candidates, split = read[0]
        read_early = len(cells.signs)
        while cells.more():
            pass
        values = [_per_cell(cells, sign, candidates, split) for sign in cells.signs]
        if all(any(a < 1 or (a == 1 and c == Mono()) for a, c in g) for g in split):
            assert None not in values
        if read_early == 0:
            stops.add("edge")
            assert cells.jump(values) is not None and None not in values
        elif read_early < len(cells.signs):
            stops.add("+oo" if None in values[:read_early] else "jump")
        if edges and read_early and early[0][0] == "_Parametric" and None not in values:
            stops.add("interior")       # a jump among the cells, none on an edge
        parameter = "y" in cells.axes
        if parameter and (None in values or cells.jump(values)):     # the per-cell rule reads the equation at y = 0
            least = []
            at_zero = _outcome(lambda: least.append(mono_max(mono_min(m - Mono.from_dict({"y": m.get("y")}) for m in g)
                                                             for g in _groups(scale))))
            if None in values and least:
                solved = _outcome(lambda: fixpoint._by_cells("x", least[0], frozenset({"x"}), ["0 for y"]))
                at_zero = solved[0], at_zero[1] + solved[1]
            assert early[1] == at_zero[1]
            assert (early[0] == at_zero[0]) if at_zero[0][0] not in ("solved", "Jumps") else (
                early[0][0] == "_Parametric")
        elif None in values:
            assert early[0][0] == "Diverges" and ray_label(cells.ray(values.index(None))) in early[0][1]
        with monkeypatch.context() as full:
            full.setattr(_Cells, "jumps_at", lambda self, values: False)
            full.setattr(_Cells, "jumps_on_edges", lambda self, value: False)
            assert early == _outcome(lambda: fixpoint._by_cells("x", scale, frozenset({"x", "y"}), []))
    assert stops == ({"+oo", "edge", "interior"} if edges else {"+oo", "jump"})


# a draw whose jump lies on an edge (`_Cells.jumps_on_edges`)
EDGE_JUMP = 4


@pytest.mark.parametrize("stretch", [1, 10 ** 400], ids=["small", "huge coefficient"])
def test_an_edge_jump_settles_exactly_where_the_cells_refuse(stretch, monkeypatch):
    """The edge rule is exact (rational points, no LP), so it also settles equations the cell search refuses with no
    LP work left (`WorkBudgetExceeded`): the edges give the `_Parametric`. The cells' LPs are exact integer pivots, so
    a coefficient of 10^400 (no float rounds it back) is settled alike by the cells."""
    scale = _equation(EDGE_JUMP, stretch)

    def run():
        fixpoint._by_cells("x", scale, frozenset({"x", "y"}), [])
    with monkeypatch.context() as cells:
        cells.setattr(_Cells, "jumps_on_edges", lambda self, value: False)
        with pytest.raises(fixpoint._Parametric, match="as parameters, is \\+oo or jumps"):
            run()
    monkeypatch.setattr(_parametric_affine, "_work_budget", ContextVar("budget", default=[0, 0]))
    with pytest.raises(fixpoint._Parametric, match="as parameters, is \\+oo or jumps"):
        run()
    with monkeypatch.context() as cells:
        cells.setattr(_Cells, "jumps_on_edges", lambda self, value: False)
        with pytest.raises(WorkBudgetExceeded):
            run()
