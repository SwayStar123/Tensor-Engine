from fractions import Fraction
from functools import cache
from heapq import heappop, heappush
from itertools import product
import json
import math
import threading
import time
import tracemalloc

from mpmath import iv, libmp, mp
import numpy as np
import pytest
from scipy import optimize

from experiments.release import coord
from tensor_engine import crossover
from tests.release_coord import (
    EACH_MODEL,
    FAMILIES,
    MIXES,
    MIX_CROSSOVER,
    NOISE,
    REGISTERED_LEVEL,
    _boundary,
    _cov,
    _fit_on,
    _gram_mix,
    _in_cones,
    _mix_reaches,
    _ratios,
)

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    "test_certified_distance_is_at_most_each_sides_exact_distance[cycle]",
    "test_certified_distance_is_at_most_each_sides_exact_distance[two reaches]",
    "test_family_slopes_bound_every_directions_support[tie]",
    "test_family_slopes_bound_every_directions_support[two reaches]",
    "test_polar_direction_is_polar_on_the_dense_grid[two reaches]",
    "test_coord_mixed_lack_of_fit_rejects_only_on_a_certified_bound_below_the_exact_statistic",
    "test_polar_support_bounds_the_dense_max",
})


def _interval(value):
    """An mpmath interval holding the rational ``value``."""
    value = Fraction(value)
    return iv.mpf(value.numerator) / value.denominator


TAYLOR_ORDER = 10     # `_section_bound`'s Taylor form, the order per factor of a one-factor atom (split among more)


def _section_bound(fit, sign, tolerance=Fraction(1, 10 ** 24), splits=5000):
    """A Fraction at least max sign·h over a mixed ``fit``'s stated family (exact rate, exponents, lead and ratios),
    h = (Mᵀf)₁ / (Mᵀf)₀, by branch and bound on each atom's box of betas in 300-bit outward intervals: a box's bound is
    the smallest of the per-term product of its factors' monotone endpoint hulls, the product of the factors' Taylor
    forms of order TAYLOR_ORDER over the factor count (coefficients at the midpoint, the last enclosed on the box; tight
    where the terms cancel to a flat extreme, as an atom does at beta = 0 to the law's order), and, for integer
    exponents a, the polynomial form Σ c_α beta^α / Π (1 + beta_k u_W)^a_k, whose coefficients cancel to the working
    precision (an atom in the law's span, h ≡ 0, is a face no hull resolves); boxes split their widest factor
    (relative to its bound) until the largest bound is within ``tolerance`` Σ|k| of the best point value over every
    atom (a failure past ``splits`` per atom)."""
    prec, iv.prec = iv.prec, 300
    try:
        rate, lead = _interval(Fraction(fit["mix"]["rate"])), _interval(Fraction(fit["mix"]["lead"]))
        logs = [iv.log(_interval(r)) for r in fit["ratios"]]
        u = [iv.exp(-rate * x) for x in logs]
        k = [sign * _interval(Fraction(row[1]) / Fraction(fit["map"][-1][0])) * iv.exp(lead * (x - logs[-1]))
             for row, x in zip(fit["map"], logs)]       # M's amplitude column is e_W / v_W
        scale = sum(abs(_fraction(kw.b)) for kw in k)

        def factor(a, beta):
            """Per width, ((1 + beta u_w) / (1 + beta u_W))^a at the interval ``beta``."""
            return [iv.exp(a * (iv.log(1 + beta * uw) - iv.log(1 + beta * u[-1]))) for uw in u]

        def point(atom, betas):
            """h's enclosure at ``betas`` (Fractions, one per factor)."""
            values = [factor(a, _interval(b)) for (a, _, _), b in zip(atom, betas)]
            return sum((kw * math.prod((v[w] for v in values), start=iv.mpf(1)) for w, kw in enumerate(k)), iv.mpf(0))

        def series(a, uw, centre, order):
            """((1 + (centre + t) u_w) / (1 + (centre + t) u_W))^a's Taylor coefficients in t to ``order`` (an
            interval ``centre``: each coefficient's enclosure over it), the series of e^(a L), L = log((1 + beta u_w)
            / (1 + beta u_W))."""
            x, y = uw / (1 + centre * uw), u[-1] / (1 + centre * u[-1])
            logs = [iv.log(1 + centre * uw) - iv.log(1 + centre * u[-1])]
            logs += [(-1) ** (j + 1) * (x ** j - y ** j) / j for j in range(1, order + 1)]
            powers = [iv.exp(a * logs[0])]
            for n in range(1, order + 1):
                powers.append(sum(j * a * logs[j] * powers[n - j] for j in range(1, n + 1)) / n)
            return powers

        def upper(atom, box):
            spans = [iv.mpf([_interval(b1).a, _interval(b2).b]) for b1, b2 in box]
            mids = [_interval((b1 + b2) / 2) for b1, b2 in box]
            hulls = []
            for (a, _, _), (b1, b2) in zip(atom, box):
                ends = zip(factor(a, _interval(b1)), factor(a, _interval(b2)))
                hulls.append([iv.mpf([_interval(min(_fraction(x.a), _fraction(y.a))).a,
                                      _interval(max(_fraction(x.b), _fraction(y.b))).b]) for x, y in ends])
            hull = sum(_fraction((kw * math.prod((h[w] for h in hulls), start=iv.mpf(1))).b) for w, kw in enumerate(k))
            order = max(1, TAYLOR_ORDER // len(atom))
            total = {}
            for kw, uw in zip(k, u):
                poly = {(): kw}
                for (a, _, _), mid, span in zip(atom, mids, spans):
                    coefficients = [*series(a, uw, mid, order)[:-1], series(a, uw, span, order)[-1]]
                    poly = {key + (j,): c * x for key, c in poly.items() for j, x in enumerate(coefficients)}
                for key, c in poly.items():
                    total[key] = total.get(key, iv.mpf(0)) + c
            steps = [span - mid for span, mid in zip(spans, mids)]
            found = [hull, _fraction(sum((c * math.prod((s ** j for s, j in zip(steps, key)), start=iv.mpf(1))
                                          for key, c in total.items()), iv.mpf(0)).b)]
            powers = [exact for _, exact, _ in atom]
            if all(x.denominator == 1 and x >= 0 for x in powers):
                moments = [sum((kw * uw ** j for kw, uw in zip(k, u)), iv.mpf(0)) for j in range(int(sum(powers)) + 1)]
                numerator = sum((moments[sum(alpha)] * math.prod(math.comb(int(x), j) * span ** j
                                                                 for x, j, span in zip(powers, alpha, spans))
                                 for alpha in product(*(range(int(x) + 1) for x in powers))), iv.mpf(0))
                denominator = math.prod(((1 + span * u[-1]) ** int(x) for x, span in zip(powers, spans)),
                                        start=iv.mpf(1))
                found.append(_fraction((numerator / denominator).b))
            return min(found)

        atoms = [[(_interval(Fraction(a)), Fraction(a), _fraction(iv.exp(rate * iv.log(_interval(ratio))).b))
                  for a, ratio in atom] for atom in fit["mix"]["atoms"]]
        best = max(_fraction(point(atom, corner).a)
                   for atom in atoms for corner in ([Fraction(0)] * len(atom), [top for _, _, top in atom]))
        best_overall = []
        for atom in atoms:
            tops = [top for _, _, top in atom]
            if not atom:
                best_overall.append(_fraction(point([], []).b))
                continue
            root = tuple((Fraction(0), top) for top in tops)
            heap = [(-upper(atom, root), root)]
            for _ in range(splits):
                bound, box = heap[0]
                if -bound <= best + tolerance * scale:
                    break
                heappop(heap)
                split = max(range(len(box)), key=lambda j: (box[j][1] - box[j][0]) / tops[j])
                b1, b2 = box[split]
                mid = (b1 + b2) / 2
                best = max(best, _fraction(point(atom, [(x + y) / 2 for x, y in box]).a))
                for half in ((b1, mid), (mid, b2)):
                    part = (*box[:split], half, *box[split + 1:])
                    heappush(heap, (-upper(atom, part), part))
            else:
                raise AssertionError(f"the reference section bound did not converge on atom {atom}")
            best_overall.append(-heap[0][0])
        return max(best_overall)
    finally:
        iv.prec = prec


def _fraction(x):
    """The exact value of an mpmath interval's degenerate endpoint (or a raw mpf)."""
    return Fraction(*libmp.to_rational(x._mpi_[0] if hasattr(x, "_mpi_") else x._mpf_))


def _slope_range(fit):
    """(low, high), Fractions: an outer enclosure of a mixed ``fit``'s cross-section (`_section_bound`; data-free, so
    cached on the family and map)."""
    return _family_slope_range(json.dumps([fit["map"], fit["mix"], fit["ratios"]]))


@cache
def _family_slope_range(key):
    """`_slope_range` on its fields as JSON."""
    mapping, mix, ratios = json.loads(key)
    fit = {"map": mapping, "mix": mix, "ratios": ratios}
    return -_section_bound(fit, -1), _section_bound(fit, 1)


def _exact_two_cone(fit, digits=50):
    """(d²(Z̄, K'), d²(−Z̄, K')) per seed at ``digits`` digits, Z_s = Mᵀy_s from the recorded floats and K' ⊇ K the
    wedge of `_slope_range`: each at most that side's exact distance to K."""
    low, high = _slope_range(fit)
    with mp.workdps(digits):
        low, high = (mp.mpf(x.numerator) / x.denominator for x in (low, high))      # within 10^-50 of the bounds
        mapping = mp.matrix([[mp.mpf(x) for x in row] for row in fit["map"]])
        zs = [mapping.T * mp.matrix([mp.mpf(y) for y in seed]) for seed in fit["samples"]]
        mean = sum(zs, mp.matrix(2, 1)) / len(zs)
        inverse = (sum(((z - mean) * (z - mean).T for z in zs), mp.matrix(2, 2)) / (len(zs) - 1)) ** -1

        def distance(x):
            if x[0] >= 0 and low * x[0] <= x[1] <= high * x[0]:
                return mp.mpf(0)
            gains = []
            for edge in (low, high):
                ray = mp.matrix([1, edge])
                gains.append(max((ray.T * inverse * x)[0], 0) ** 2 / (ray.T * inverse * ray)[0])
            return (x.T * inverse * x)[0] - max(gains)

        return distance(mean), distance(-mean)


def _integer_reaches(count):
    """``count`` tied reaches of one gap (power 2, gap 1/2) of coefficient 2, so every exponent s κ / p is 1 or 2:
    `_section_bound`'s polynomial form resolves each atom whatever its factor count; ratios 4, 9, 2."""
    return tuple(crossover.Reach(crossover.Crossover(f"r{k}", "delta", "width", "claim", "identity", Fraction(1),
                                                     Fraction(1, 2), (), ratio, 2, None, (), True),
                                 crossover.LOWERS, Fraction(2), tied=True)
                 for k, ratio in zip(range(count), (4.0, 9.0, 2.0)))


REFERENCE_FACTORS = 2     # `_section_bound` resolves atoms of at most this many factors (`_outer_two_cone`)


def _outer_two_cone(fit):
    """`_exact_two_cone` where `_section_bound` resolves ``fit``'s family (atoms of at most REFERENCE_FACTORS factors),
    else None. Past it an atom holds ridges off the corner where h ≡ 0 (equal betas whose exponents sum to an integer
    within the law's order: there it is a polynomial of the law); where a ridge is the section's extreme the
    reference's monomial-wise Taylor range is 2 c r² across it, so reaching its tolerance needs boxes of r ~
    (tolerance / c)^(1/2) along the whole ridge (about 10^12 per ridge at 10^-24)."""
    if max(len(atom) for atom in fit["mix"]["atoms"]) > REFERENCE_FACTORS:
        return None
    return _exact_two_cone(fit)


def test_coord_mixed_null_set_contains_a_path_reading_several_reaches():
    """A path may read every crossover reaching its row (`crossover.PATH_MIX`): RMS = 1 + (1 + 4/r)^(3/2)
    (1 + 9/r)^(3/2), a constant path and one reading two tied claims (coefficient 3, power 2, gap 1/2, ratios 4 and 9),
    lies in the
    null set (`coord.mix_atoms`), and 30 seeds of 0.1 % multiplicative noise on RMS² at Llama's widths do not fail its
    lack of fit at 0.05 through the shipped path (`coord.law_fit`, `coord.lack_of_fit`)."""
    reached = []
    for name, ratio in (("a", 4.0), ("b", 9.0)):
        claim = crossover.Crossover(name, "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2), (),
                                    ratio, 2, None, (), True)
        reached.append(crossover.Reach(claim, crossover.LOWERS, Fraction(3), tied=True))
    ratios = np.asarray(_ratios("llama"))
    law = (1 + (1 + 4 / ratios) ** 1.5 * (1 + 9 / ratios) ** 1.5) ** 2
    ys = law * (1 + 0.001 * np.random.default_rng(0).standard_normal((30, len(ratios))))
    why, (fit,), _ = coord.law_fit(tuple(reached), Fraction(0), ratios.tolist(), np.sqrt(ys))
    assert why is None
    mapping = np.asarray(fit["map"])
    assert _in_cones(coord.cone_generators(fit, mapping), mapping.T @ law, mapping)
    assert coord.lack_of_fit(fit, 0.05)["D2_rejects"] is False


@pytest.mark.parametrize("family", FAMILIES)
def test_coord_mixed_lack_of_fit_rejects_only_on_a_certified_bound_below_the_exact_statistic(family):
    """`coord.lack_of_fit` on mixed rows near and past their threshold (the tie times n^-d at 10 seeds, d swept, both
    models, against ``family``'s null cone): it never rejects where the numerical inner cone's T± is within the
    threshold (there it reports the screen's T± against the outer wedge `coord.outer_section`, at most the inner
    cone's); every rejection's certified D² is at most n min over the sides of `_outer_two_cone` (an outer cone at
    50 digits, so at most the exact T±), where the reference resolves the family, else at most the numerical T± (the
    inner cone's, at least the exact); where it resolves it, every row whose outer T± clears the threshold by 1 % is
    rejected (the certificate loses little); some rejections occur. Where it does not (the cycle's four half-integer
    factors) this is a numerical-consistency check only: three-factor atoms are checked against the exact reference
    in `test_coord_mixed_lack_of_fit_on_three_factor_atoms_against_an_exact_reference`."""
    rng = np.random.default_rng(23)
    tie = _gram_mix(*MIXES["tie"])
    rejections = 0
    for arch in coord.ARCHS:
        ratios = _ratios(arch)
        law = np.array([tie(r) ** 2 for r in ratios])
        for decay in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3):
            ys = law * np.asarray(ratios) ** (-2 * decay) * (1 + NOISE * rng.standard_normal((10, len(ratios))))
            fit = _fit_on(arch, np.sqrt(ys), FAMILIES[family])
            found = coord.lack_of_fit(fit, 0.05)
            generators = coord.cone_generators(fit, fit["map"])
            numerical = 10 * float(coord.two_cone_distance(fit["centre"], fit["cov"], generators))
            assert found["D2_rejects"] is (found["D2_reading"] == "certified lower bound")
            if numerical <= found["D2_threshold"]:
                screened = 10 * float(coord.two_cone_distance(fit["centre"], fit["cov"], coord.outer_section(fit)))
                assert not found["D2_rejects"] and found["D2"] == pytest.approx(screened, rel=1e-12)
                assert screened <= numerical * (1 + 1e-9)
                continue
            sides = _outer_two_cone(fit)
            if sides is None:      # the numerical T±, its float rounding
                assert not found["D2_rejects"] or found["D2_threshold"] < found["D2"] <= numerical * (1 + 1e-9)
                rejections += found["D2_rejects"]
                continue
            outer = 10 * min(sides)
            assert found["D2_rejects"] or outer < 1.01 * found["D2_threshold"]
            if found["D2_rejects"]:
                rejections += 1
                # Allow one ulp for the certified Fraction and float rounding for the numerical cone.
                assert found["D2_threshold"] < found["D2"] <= outer * (1 + 2 ** -52) and outer <= numerical * (1 + 1e-9)
    assert rejections >= 3


@pytest.mark.slow
def test_coord_mixed_lack_of_fit_on_three_factor_atoms_against_an_exact_reference():
    """Multifactor certification against an independent truth: three reaches whose exponents are integers
    (`_integer_reaches`), so every atom of up to three factors is resolved by the reference (`_outer_two_cone`, an
    outer cone at 50 digits). Rows of the tie's law times n^{2d} (d = 0.3, 0.05: outside K, 10 seeds) and n^{-0.2}
    (inside) at Llama's widths: a rejection's certified D² lies above the threshold and at most n min over the sides
    of the outer two-cone distance (so at most the exact T±), every row whose outer T± clears the threshold by 1 % is
    rejected, and the row inside K passes as a decided non-rejection."""
    rng = np.random.default_rng(23)
    tie = _gram_mix(*MIXES["tie"])
    ratios = np.asarray(_ratios("llama"))
    law = np.array([tie(r) ** 2 for r in ratios])
    rejected = []
    for decay in (-0.3, -0.05, 0.2):
        ys = law * ratios ** (-2 * decay) * (1 + NOISE * rng.standard_normal((10, len(ratios))))
        fit = _fit_on("llama", np.sqrt(ys), _integer_reaches(3))
        assert max(len(atom) for atom in fit["mix"]["atoms"]) == 3
        found, outer = coord.lack_of_fit(fit, 0.05), 10 * min(_exact_two_cone(fit))
        assert not found["D2_undetermined"]
        assert found["D2_rejects"] or outer < 1.01 * found["D2_threshold"]
        if found["D2_rejects"]:
            assert found["D2_threshold"] < found["D2"] <= outer * (1 + 2 ** -52)
        rejected.append(found["D2_rejects"])
    assert rejected == [True, True, False]


def _dense_support(c, fit, points=2001):
    """The largest c·f / f_W over ``fit``'s stated family at 30 digits (a lower bound on the max): per atom a product
    grid of about ``points`` betas ending at each factor's exact bound, for several factors then again over the cells
    around its best point."""
    with mp.workdps(30):
        def exact(value):
            return mp.mpf(Fraction(value).numerator) / Fraction(value).denominator

        rate, lead = exact(Fraction(fit["mix"]["rate"])), exact(Fraction(fit["mix"]["lead"]))
        r = [exact(x) for x in fit["ratios"]]
        u = [x ** -rate for x in r]
        weights = [exact(x) * (rw / r[-1]) ** lead for x, rw in zip(c, r)]
        best = -mp.inf
        for atom in fit["mix"]["atoms"]:
            atom = [(exact(Fraction(a)), mp.mpf(ratio) ** rate) for a, ratio in atom]
            side = max(2, round(points ** (1 / len(atom)))) if atom else 1
            boxes = [(mp.mpf(0), top) for _, top in atom]
            for _ in range(2 if len(atom) > 1 else 1):
                grids = [[low + (high - low) * j / (side - 1) for j in range(side)] for low, high in boxes]
                value, betas = max((sum(w * mp.fprod(((1 + b * uw) / (1 + b * u[-1])) ** a
                                                     for (a, _), b in zip(atom, betas))
                                        for w, uw in zip(weights, u)), betas) for betas in product(*grids))
                best = max(best, value)
                boxes = [(max(low, b - (high - low) / (side - 1)), min(high, b + (high - low) / (side - 1)))
                         for b, (low, high) in zip(betas, boxes)]
        return best


def test_polar_support_bounds_the_dense_max():
    """`coord.polar_support` on random stated families (`coord.mix_atoms` of one or two tied reaches, coefficients 1/2,
    1 or −1/2, ratios 1.5 to 20, rates 1/2 or 1, lead 0 or −1: products of two factors among the atoms) and random c
    near the polar: its bound, decided, is at least the dense max at 30 digits (`_dense_support`) and within 10⁻⁴ Σ|c|
    of it (the dense grid's own resolution)."""
    rng = np.random.default_rng(2)
    ratios = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    for _ in range(12):
        rate = Fraction(str(rng.choice(["1/2", "1"])))
        reached = tuple(crossover.Reach(crossover.Crossover(f"t{k}", "delta", "width", "claim", "identity", Fraction(1),
                                                            1 - rate / 2, (), float(rng.uniform(1.5, 20)), 2, None, (),
                                                            True),
                                        crossover.LOWERS, Fraction(str(rng.choice(["1/2", "1", "-1/2"]))), tied=True)
                        for k in range(int(rng.integers(1, 3))))
        fit = {"ratios": ratios, "exponents": [0.0], "mix": {**coord.mix_atoms(reached),
                                                              "lead": str(rng.choice(["0", "-1"]))}}
        c = [Fraction(float(x)) for x in rng.normal(0, 1, len(ratios))]
        c[-1] -= Fraction(float(_dense_support(c, fit, 201)))       # about polar
        dense = _dense_support(c, fit)
        bound, decided = coord.polar_support(c, fit, 0.0, math.inf)
        assert decided and bound >= Fraction(*libmp.to_rational(dense._mpf_)) - Fraction(1, 10 ** 25)
        assert bound <= Fraction(*libmp.to_rational(dense._mpf_)) + Fraction(1, 10 ** 4) * sum(abs(x) for x in c)


def _tied_branches(count, coefficient=Fraction(1), ratio=MIX_CROSSOVER):
    """``count`` parallel linear branches tied on one claim each of power 2, gap 1/2, all alike."""
    return tuple(crossover.Reach(crossover.Crossover(f"branch{k}", "delta", "width", "claim", "identity", Fraction(1),
                                                     Fraction(1, 2), (), ratio, 2, None, (), True),
                                 crossover.LOWERS, coefficient, tied=True) for k in range(count))


def test_mix_atoms_combines_equal_factors_and_refuses_more_than_its_certifier_can_split():
    """Equal factors combine into multisets (k alike: (k + 1)(k + 2) / 2 atoms, each the set of 3^k read assignments
    sorted); twenty tied branches, 3^20 assignments, are refused as undetermined (more betas per atom than
    `polar_support` can halve once each within SUPPORT_SPLITS, `coord.MAX_FACTORS`) within 10 s."""
    alike = _tied_branches(coord.MAX_FACTORS)
    atoms = coord.mix_atoms(alike)["atoms"]
    assert len(atoms) == (len(alike) + 1) * (len(alike) + 2) // 2
    assert {tuple(map(tuple, atom)) for atom in atoms} == {
        tuple(sorted((str(s * Fraction(1, 2)), MIX_CROSSOVER) for s in reads if s))
        for reads in product(range(3), repeat=len(alike))}
    found = []
    worker = threading.Thread(target=lambda: found.append(coord.mix_atoms(_tied_branches(20))), daemon=True)
    worker.start()
    worker.join(10)
    assert not worker.is_alive() and found == [
        f"its path mix reads 20 crossovers: an atom reading each has 20 betas, past the {coord.MAX_FACTORS} whose box "
        f"`polar_support` can halve once each within its {coord.SUPPORT_SPLITS} splits"]
    assert coord.law_fit(_tied_branches(20), Fraction(0), _ratios("llama"), np.ones((10, 6))) == (found[0], [], False)
    assert 2 ** coord.MAX_FACTORS - 1 <= coord.SUPPORT_SPLITS < 2 ** (coord.MAX_FACTORS + 1) - 1


def test_mix_atoms_refuses_nine_distinct_reaches_before_allocating_their_grid():
    """Nine distinct crossovers (3^9 = 19,683 atoms, 22,428,179 grid columns: ~1.08 GB of floats at six widths) are
    refused with that count, quickly and allocating little; `family_atoms` checks the same way."""
    reaches = [r for k in range(coord.MAX_FACTORS)
               for r in _tied_branches(1, ratio=MIX_CROSSOVER * (1 + k))]
    tracemalloc.start()
    start = time.perf_counter()
    found = coord.mix_atoms(tuple(reaches))
    elapsed, (_, peak) = time.perf_counter() - start, tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert found == (f"its null family has up to 19683 atoms and 22428179 grid columns at 6 widths, past the "
                     f"{coord.FAMILY_BYTES} bytes of floats one copy of them may take")
    assert elapsed < 10 and peak < 50 * 2 ** 20
    assert 22428179 * 6 * 8 > 1.0e9 > coord.FAMILY_BYTES
    fit = {"ratios": _ratios("llama"), "mix": {"rate": "1", "lead": "0", "atoms": [[("1/2", 1.0)] * 9] * 19683}}
    with pytest.raises(ValueError, match="grid columns"):
        coord.family_atoms(fit)


def _end_looks(arch):
    """Seed counts at the first and last registered looks."""
    looks = coord.look_schedule(*coord.LOOKS[arch])
    return sorted({looks[0], looks[-1]})


def _skipped_screen_bound(cov, seeds):
    """A bound on the probability that `coord.lack_of_fit` skips its float screen at ``seeds`` Gaussian seeds of
    population covariance ``cov`` (2 x 2): λ_min(S) ≤ 2 ε tr S needs r = λ_min(W) / tr W ≤ 2 ε κ (W = Σ^-½ S Σ^-½
    Wishart, κ = cond Σ), and for p = 2 r has density ∝ (r (1 − r))^((m − 3) / 2) (1 − 2 r) on [0, ½], m = seeds − 1,
    independent of tr W."""
    eigenvalues = np.linalg.eigvalsh(cov)
    x = mp.mpf(2 * np.finfo(float).eps * eigenvalues[-1] / eigenvalues[0])
    with mp.workdps(30):
        density = lambda r: (r * (1 - r)) ** (mp.mpf(seeds - 4) / 2) * (1 - 2 * r)     # noqa: E731
        return float(mp.quad(density, [0, x]) / mp.quad(density, [0, mp.mpf(1) / 2]))


@pytest.mark.slow
@EACH_MODEL
@pytest.mark.parametrize("family", ["tie", "two reaches", "cycle"])
def test_coord_mixed_lack_of_fit_fails_a_null_row_only_past_its_outer_wedge(arch, family):
    """The failure event, certificate exhaustion included, at the registered looks' ends (`_end_looks`) and levels: the
    gate fails a mix (a certified rejection or a run-out certificate, `coord.lack_of_fit_fails`) only where T± against
    the certified outer wedge K⁺ ⊇ K (`coord.outer_section`) passes the threshold, or where it skips its float screen.
    K⁺'s T± is at most K's, so P(fail) ≤ α (p37 Theorem 9, any count and covariance) plus the skipped screen's
    probability, bounded at the rows' covariance (`_skipped_screen_bound`) below 10⁻⁶ α. Checked: K⁺ holds the
    reference section where `_slope_range` resolves the family; on each edge of the null cone (`_boundary`), strongly
    correlated noise, 60 draws at 0.05 and the registered level, every failing fit is past K⁺'s threshold, and the
    failures at 0.05 are within four binomial standard errors of the level."""
    draws, levels = 60, (0.05, REGISTERED_LEVEL)
    rng, cov = np.random.default_rng(7), _cov(arch, True)
    for n, end in product(_end_looks(arch), (0, 1)):
        mean = np.array([_boundary(arch, FAMILIES[family], end)(r) ** 2 for r in _ratios(arch)])
        failed = dict.fromkeys(levels, 0)
        for draw in range(draws):
            fit = _fit_on(arch, np.sqrt(mean * (1 + rng.multivariate_normal(np.zeros(len(mean)), cov, size=n))),
                          FAMILIES[family])
            if draw == 0:
                section = coord.outer_section(fit)[1]
                if max(len(atom) for atom in fit["mix"]["atoms"]) <= REFERENCE_FACTORS:
                    low, high = _slope_range(fit)
                    assert section[0] <= float(low) + 1e-15 and section[1] >= float(high) - 1e-15, (section, low, high)
                mapping = np.asarray(fit["map"])
                population = mapping.T @ (np.outer(mean, mean) * cov) @ mapping
                assert _skipped_screen_bound(population, n) < 1e-6 * REGISTERED_LEVEL
            outer = coord.outer_section(fit)
            past = n * min(coord.cone_distance(sign * np.asarray(fit["centre"]), fit["cov"], outer)[0]
                           for sign in (1, -1))
            for level in levels:
                found = coord.lack_of_fit(fit, level)
                failed[level] += coord.lack_of_fit_fails(found)
                assert not coord.lack_of_fit_fails(found) or past > coord.lack_of_fit_threshold(level, 1, n), (
                    n, end, level, found, past)
        assert failed[0.05] / draws <= 0.05 + 4 * math.sqrt(0.05 * 0.95 / draws), (n, end, failed)


@pytest.mark.parametrize("family", ["tie", "two reaches"])
def test_polar_direction_is_polar_on_the_dense_grid(family):
    """`coord.polar_direction` for 12 random w (w1 of both signs) whose shift is positive, on ``family``'s Llama
    design: it lowers c = M w at its last width and leaves c·f ≤ 0 on the dense grid (`_dense_support`); there the
    shifted c·f / f_W is w1 (g − a end), so the slope end that does not bound g would fail it."""
    rng = np.random.default_rng(41)
    tie = _gram_mix(*MIXES["tie"])
    ratios = _ratios("llama")
    law = np.array([tie(r) ** 2 for r in ratios])
    fit = _fit_on("llama", np.sqrt(law * (1 + NOISE * rng.standard_normal((10, len(ratios))))), FAMILIES[family])
    for k in range(12):
        w1 = (-1) ** k * abs(rng.normal())
        w = [-w1 * float(coord.family_slopes(fit)[w1 > 0][0]) + abs(rng.normal()), w1]
        c = [sum(Fraction(m) * Fraction(float(x)) for m, x in zip(row, w)) for row in fit["map"]]
        shifted, decided = coord.polar_direction(fit, w)
        assert decided and shifted[:-1] == c[:-1] and shifted[-1] < c[-1], (k, w)
        assert _dense_support(shifted, fit) <= 0, (k, w)


@pytest.mark.parametrize("family", FAMILIES)
def test_certified_distance_is_at_most_each_sides_exact_distance(family):
    """`coord.certified_distance` from each side's numerical direction, for rows outside and inside ``family``'s cone
    (both signs; the tie times n^-d at 10 seeds), is at most that side's distance to an outer cone at 50 digits
    (`_outer_two_cone`) and within 1 % of it where the reference resolves the family, else at most the numerical
    distance (the inner cone's, at least the exact one) with its polar direction (`coord.polar_direction`) c·f ≤ 0 on
    the dense grid (`_dense_support`)."""
    rng = np.random.default_rng(31)
    tie = _gram_mix(*MIXES["tie"])
    arch = "llama"
    ratios = _ratios(arch)
    law = np.array([tie(r) ** 2 for r in ratios])
    for decay in (0.0, 0.1, 0.3):
        ys = law * np.asarray(ratios) ** (-2 * decay) * (1 + NOISE * rng.standard_normal((10, len(ratios))))
        fit = _fit_on(arch, np.sqrt(ys), FAMILIES[family])
        generators = coord.cone_generators(fit, fit["map"])
        samples = [[Fraction(y) for y in seed] for seed in fit["samples"]]
        outer = _outer_two_cone(fit)
        for k, sign in enumerate((1, -1)):
            d2, w = coord.cone_distance(sign * np.asarray(fit["centre"]), fit["cov"], generators)
            bound = coord.certified_distance(fit, samples, w, sign)[0]
            if outer is None:
                assert bound <= float(d2) * (1 + 1e-9)
                assert _dense_support(coord.polar_direction(fit, w)[0], fit) <= 0
            else:
                assert bound <= Fraction(*libmp.to_rational(outer[k]._mpf_)) + Fraction(1, 10 ** 30)
                if d2 > 0:
                    assert bound > 0.99 * float(d2) * (1 - 1e-9)


@pytest.mark.parametrize("family", ["tie", "two reaches"])
def test_family_slopes_bound_every_directions_support(family):
    """The shared certificate (`coord.family_slopes`) bounds each direction's own support: for 200 random w (w1 of
    both signs) on ``family``'s Llama design, s = a (w0 + w1 (hi⁺ if w1 > 0 else lo⁺)) is at least the dense max of
    c·f / f_W, c = M w (`_dense_support`, a lower bound on the max), and at least `coord.polar_support`'s decided bound
    on it (budget −∞: no stop before its tolerance) less that search's stopping slack, SUPPORT_TOLERANCE Σ_w |c_w|
    (r_w / r_W)^lead (times 1 + 2⁻³⁰ for its intervals' outward rounding): a decided bound lies within it of a value
    the family attains."""
    rng = np.random.default_rng(37)
    tie = _gram_mix(*MIXES["tie"])
    ratios = _ratios("llama")
    law = np.array([tie(r) ** 2 for r in ratios])
    fit = _fit_on("llama", np.sqrt(law * (1 + NOISE * rng.standard_normal((10, len(ratios))))), FAMILIES[family])
    (low, decided_low), (high, decided_high) = coord.family_slopes(fit)
    assert decided_low and decided_high and low < high
    amplitude, lead = Fraction(fit["map"][-1][0]), Fraction(fit["mix"]["lead"])
    with mp.workdps(30):
        scale = [(mp.mpf(r) / ratios[-1]) ** (mp.mpf(lead.numerator) / lead.denominator) for r in ratios]
    for k in range(200):
        w = [Fraction(float(rng.normal())), (-1) ** k * Fraction(float(abs(rng.normal())))]
        c = [sum(Fraction(m) * x for m, x in zip(row, w)) for row in fit["map"]]
        shared = amplitude * (w[0] + w[1] * (high if w[1] > 0 else low))
        bound, decided = coord.polar_support(c, fit, -math.inf, math.inf)
        with mp.workdps(30):
            slack = coord.SUPPORT_TOLERANCE * mp.fsum(abs(mp.mpf(x.numerator) / x.denominator) * f
                                                     for x, f in zip(c, scale)) * (1 + mp.mpf(2) ** -30)
        assert decided and shared >= bound - Fraction(*libmp.to_rational(slack._mpf_)), (k, w)
        assert shared >= Fraction(*libmp.to_rational(_dense_support(c, fit, 201)._mpf_)), (k, w)


def test_cone_distance_is_the_nearest_point_of_the_cone():
    """`coord.cone_distance` (p = 1, the wedge in closed form) equals a quasi-Newton minimum over θ ≥ 0 of
    (x − Gθ)ᵀS⁻¹(x − Gθ) over all the generators; w is polar to each (wᵀg ≤ 0), with d² = (wᵀx)² / wᵀSw outside the
    wedge and w = 0 inside; over draws it is the per-draw value; K = {0} gives xᵀS⁻¹x."""
    rng = np.random.default_rng(7)
    generators = np.vstack([np.ones(9), rng.normal(0, 0.5, 9)])
    centre = rng.normal(0, 1, (8, 2)) + np.eye(2)[0]
    root = rng.standard_normal((8, 2, 2))
    cov = root @ root.transpose(0, 2, 1) + 0.5 * np.eye(2)
    found, w = coord.cone_distance(centre, cov, generators)
    for k in range(8):
        assert found[k] == pytest.approx(coord.cone_distance(centre[k], cov[k], generators)[0], rel=1e-12, abs=1e-15)
        best = optimize.minimize(lambda t: (g := centre[k] - generators @ t) @ np.linalg.solve(cov[k], g),
                                 np.zeros(9), bounds=[(0, None)] * 9, method="L-BFGS-B",
                                 options={"ftol": 1e-15, "gtol": 1e-12})
        assert found[k] == pytest.approx(best.fun, rel=1e-6, abs=1e-10) and found[k] <= best.fun + 1e-12
        assert (w[k] @ generators <= 1e-12).all()
        if found[k] > 0:
            assert found[k] == pytest.approx((w[k] @ centre[k]) ** 2 / (w[k] @ cov[k] @ w[k]), rel=1e-9)
        else:
            assert not w[k].any()
    zero = coord.cone_distance(centre, cov, None)[0]
    assert zero == pytest.approx(np.einsum("ki,ki->k", centre, np.linalg.solve(cov, centre[..., None])[..., 0]))


def test_coord_low_side_refuses_a_mix_at_another_number_of_lack_of_fit_df():
    """A path mix's null cone is derived at p = 1 (`coord.law_drops` reads a one-gap mix to one lack-of-fit df): a mix
    fitted to second order at Llama's six widths (p = 3) is refused, naming why."""
    ratios = _ratios("llama")
    rms = np.sqrt(1 + 1 / np.asarray(ratios)) * (1 + NOISE * np.random.default_rng(8).standard_normal((10, 6)))
    with pytest.raises(ValueError, match="derived at one lack-of-fit df .* not 3"):
        coord.low_side(0.0, 2, [0.5, 1.0], ratios, rms, coord.mix_atoms(_mix_reaches(2)))
