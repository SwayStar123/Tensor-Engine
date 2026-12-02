"""`key_law`'s exact top-k selection law against brute force: every selection of every query row enumerated, the shipped
fixed-mask row law (`softmax.row_law`) read at each realised mask, averaged at exact weights."""
from fractions import Fraction
from itertools import combinations, permutations, product
from math import factorial, prod
from unittest import mock

import numpy as np
import pytest

from tensor_engine.errors import DerivationError
from tensor_engine.primitives import key_law
from tensor_engine.primitives.attend import ATTEND_DEGREE, attend_moments, weight_moments
from tensor_engine.primitives.keymask import Visibility
from tensor_engine.primitives.softmax import row_law

T = 4
WINDOW3 = Visibility("window", count=3)         # rows 0..3 allow 1, 2, 3, 3 groups
# (visibility, keys, sink, constant keys)
CASES = {
    "groups_of_one": (Visibility("topk", count=2, within=WINDOW3), 5, None, None),
    "groups_of_two": (Visibility("topk", count=2, block=2, within=WINDOW3), 9, None, None),     # key 8: a tail
    "extent": (Visibility("topk", count=2, block=2, extent=Visibility("causal")), 6, 0.5, None),
    "constant": (Visibility("topk", count=2, within=WINDOW3), 5, None, np.isin(np.arange(5), (1, 4))),
    "joint_window": (Visibility.join((Visibility("window", count=2),
                                      Visibility("topk", count=2, within=Visibility("blocks", block=1)))), 8, None,
                     None),
    "joint_sink": (Visibility.join((Visibility("window", count=2), Visibility(
        "topk", count=2, block=2, within=WINDOW3, extent=Visibility("causal")))).with_sink(-0.3), 8, -0.3, None),
}
RMS = np.linspace(1.5, 0.5, T)


def _row_choices(v: Visibility, keys: int, t: int):
    """Every equally likely selection of row t of a top-k part, as its visible keys."""
    groups = keys // v.block
    allowed = np.flatnonzero(v.within.mask(T, groups)[t]) if v.within is not None else np.arange(groups)
    shown = v.extent.mask(T, keys)[t] if v.extent is not None else np.ones(keys, dtype=bool)
    out = []
    for chosen in combinations(allowed, min(v.count, len(allowed))):
        row = np.zeros(keys, dtype=bool)
        for g in chosen:
            row[g * v.block:(g + 1) * v.block] = True
        out.append(row & shown)
    return out


def _parts(v: Visibility, keys: int):
    return v.parts if v.mode == "joint" else (v,), [p.keys(T) for p in v.parts] if v.mode == "joint" else [keys]


def _realisations(v: Visibility, keys: int):
    """(probability, visible matrix) of every joint selection: rows and parts independent."""
    parts, sizes = _parts(v, keys)
    per_row = []
    for t in range(T):
        options = [_row_choices(p, n, t) if p.mode == "topk" else [p.mask(T, n)[t]] for p, n in zip(parts, sizes)]
        per_row.append([(Fraction(1, prod(map(len, options))), np.concatenate(c)) for c in product(*options)])
    for rows in product(*per_row):
        yield prod(p for p, _ in rows), np.stack([r for _, r in rows])


def _brute(realisations, sink, constant):
    """(S, M, R) averaged over the realisations, each read by the fixed-mask row law."""
    total = None
    for p, visible in realisations:
        law = row_law(visible, RMS, ATTEND_DEGREE, constant, sink)
        overlap = law.pairs("a", "a", [], "tu")
        mass = np.ones_like(overlap) if sink is None else law.pairs("a", "b", [], "tu")
        moments = np.stack([np.diag(overlap) * np.eye(T), overlap, mass])
        total = float(p) * moments if total is None else total + float(p) * moments
    return np.diag(total[0]), total[1], total[2]


def _gap(name) -> float:
    """The largest relative gap of `attend.weight_moments` over the exact law to brute force."""
    v, keys, sink, constant = CASES[name]
    exact = weight_moments(v.law(T, keys, constant), RMS, sink)
    brute = _brute(_realisations(v, keys), sink, constant)
    return max(float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))) for a, b in zip(exact, brute))


@pytest.mark.parametrize("name", CASES)
def test_the_selection_law_is_the_exact_average_over_every_selection(name):
    assert _gap(name) < 1e-12


def _with_replacement(n, c):
    return Fraction(n ** c, factorial(c))     # comb's count drawn with replacement: a multinomial class law


def test_a_with_replacement_class_law_is_caught():
    """Planted fault: groups drawn with replacement (multinomial class counts, not hypergeometric) move the extent case's
    random compositions; the clean law passes (the test above)."""
    with mock.patch.object(key_law, "comb", _with_replacement):
        assert _gap("extent") > 1e-3


def test_parts_sharing_a_selector_keep_the_moments_of_fixed_compositions():
    """Two top-k parts ranked by one selector (the first 2 groups of one uniform order of the allowed ones, and the
    first 1 as groups of two keys) are dependent, but each row's composition is fixed: the moments read only it and each
    key's inclusion, so the independent-parts law gives them exactly."""
    allowed = WINDOW3.mask(T, 4)
    law = key_law.selection(allowed, 2, 1, np.ones((T, 4), dtype=bool)).join(
        key_law.selection(allowed, 1, 2, np.ones((T, 8), dtype=bool)))
    keys = (4, 8)
    per_row = []
    for t in range(T):
        orders = list(permutations(np.flatnonzero(allowed[t])))
        rows = []
        for order in orders:
            row = np.zeros(sum(keys), dtype=bool)
            row[list(order[:2])] = True
            row[keys[0] + 2 * order[0]:keys[0] + 2 * order[0] + 2] = True
            rows.append((Fraction(1, len(orders)), row))
        per_row.append(rows)
    shared = ((prod(p for p, _ in rows), np.stack([r for _, r in rows])) for rows in product(*per_row))
    exact = weight_moments(law, RMS)
    for a, b in zip(exact, _brute(shared, None, None)):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=0)


def test_hypergeometric_composition_probabilities():
    """Row 0 of the extent case: 3 groups, group 0 shows one key (key 0 <= query 0), groups 1 and 2 none; 2 of 3
    selected: one key visible with probability C(1,1) C(2,1) / C(3,2) = 2/3, none with 1/3, key 0's inclusion 1 given
    one key."""
    v, keys, _, _ = CASES["extent"]
    row = {(o.gaussian, o.constant): o for o in v.law(T, keys).rows[0]}
    assert {c: o.probability for c, o in row.items()} == {(1, 0): Fraction(2, 3), (0, 0): Fraction(1, 3)}
    assert row[1, 0].inclusion.tolist() == [1.0, 0, 0, 0, 0, 0]


def test_a_row_that_may_see_no_key_refuses_without_a_sink():
    v, keys, _, _ = CASES["extent"]
    with pytest.raises(DerivationError, match="query row 0 sees no key and no sink with probability 1/3"):
        weight_moments(v.law(T, keys), RMS)


def test_attend_moments_reads_the_law():
    v, keys, sink, _ = CASES["joint_sink"]
    for a, b in zip(attend_moments(T, keys, 1.0, v), weight_moments(v.law(T, keys), 1.0, sink)):
        np.testing.assert_array_equal(a, b)
