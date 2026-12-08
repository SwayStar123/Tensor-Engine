from fractions import Fraction
from itertools import product
import threading
import time
import tracemalloc
import numpy as np
import pytest
from scipy import optimize
from experiments.release import coord
from tensor_engine import crossover
from tests.release_coord import MIX_CROSSOVER, NOISE, _in_cones, _mix_reaches, _ratios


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
