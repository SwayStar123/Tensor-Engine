"""Which crossover reaches share a path (`path_composition`): the realizable-pair atoms against a brute-force
reference, Llama's tied rows, and serial against parallel reaches on small graphs."""
import argparse
from fractions import Fraction
from itertools import combinations, product
import time

import numpy as np
import pytest

from experiments.release import coord, seeds
from experiments.release.arms import predicted
from tensor_engine import Graph, crossover
from tensor_engine.path_composition import atoms, composing, provenance


def _brute(kinds, related):
    """{A ⊎ B} over every pair of cliques of ``related`` (subsets enumerated one by one), as `atoms` writes them."""
    m = len(kinds)
    cliques = [s for k in range(m + 1) for s in combinations(range(m), k)
               if all(pair in related for pair in combinations(s, 2))]
    return {tuple(sorted((kinds[k], (k in a) + (k in b)) for k in set(a) | set(b))) for a in cliques for b in cliques}


def test_atoms_are_the_products_of_realizable_pairs():
    """On random composition relations and factor kinds (m <= 6, twins of both kinds among them) the class-wise
    enumeration equals the brute-force one; twenty parallel reaches of one kind take well under a second and give
    the brute-force family, which two parallel reaches already saturate."""
    rng = np.random.default_rng(0)
    for _ in range(400):
        m = int(rng.integers(0, 7))
        kinds = [int(k) for k in rng.integers(0, 3, m)]
        density = rng.random()
        related = {pair for pair in combinations(range(m), 2) if rng.random() < density}
        assert atoms(kinds, related) == _brute(kinds, related), (kinds, related)
    assert _brute([0] * 2, set()) == _brute([0] * 3, set())
    start = time.perf_counter()
    found = atoms([0] * 20, set())
    assert time.perf_counter() - start < 1
    assert found == _brute([0] * 3, set())


@pytest.fixture(scope="module")
def llama():
    """Llama's engine arm at its registered widths, read as the gate reads it (`coord.held_reading`), with its width
    reaches."""
    widths = list(coord.WIDTHS["llama"])
    args = argparse.Namespace(log2_lr=-8, steps=coord.STEPS)
    d = coord.held_reading(predicted(coord._config(args, "llama", "engine", widths[0], 1, widths))[1])
    return d, d.crossover_reach("width")


def _applying(reach, key, steps):
    return tuple(r for r in reach[key] if r.crossover.applies(steps))


@pytest.mark.parametrize("steps", [1, coord.STEPS])
def test_llamas_glu_product_keeps_its_product_atom(llama, steps):
    """The GLU product's change reads both its branches' crossovers (w1 through the gate, w3 the up branch): they meet
    at the product's two inputs, so one term reads both, each twice in a pair of terms."""
    d, reach = llama
    reached = _applying(reach, ("delta", "mul"), steps)
    assert len(reached) == 2 and composing(d.graph, [r.path for r in reached], steps) == {(0, 1)}
    both = sorted([str(2 * Fraction(r.coefficient) / r.crossover.power), float(r.crossover.crossover)] for r in reached)
    assert both in coord.mix_atoms(reached, d.graph, steps)["atoms"]


@pytest.mark.parametrize("steps", [1, coord.STEPS])
def test_llamas_stream_reaches_all_compose_into_the_full_product_family(llama, steps):
    """Each of the residual stream's five reaches lies on the others' paths (the stream carries every block's writes
    into the next), so every pair composes and the family is every product over the reaches read 0, 1 or 2 times."""
    d, reach = llama
    reached = _applying(reach, ("delta", "blocks.stream"), steps)
    assert len(reached) == 5
    assert composing(d.graph, [r.path for r in reached], steps) == set(combinations(range(5), 2))
    factors = [(Fraction(r.coefficient) / r.crossover.power, float(r.crossover.crossover)) for r in reached]
    full = {tuple(sorted((str(s * kappa), ratio) for s, (kappa, ratio) in zip(reads, factors) if s))
            for reads in product(range(3), repeat=len(factors))}
    assert coord.mix_atoms(reached, d.graph, steps)["atoms"] == [[list(f) for f in atom]
                                                                 for atom in sorted(full, key=str)]


def _graph(parallel):
    """x -> linear A -> linear B = row (serial), or row = A(x) + B(x) (parallel); a frozen readout of the row feeds
    the loss."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d)
    a = g.linear(x, d, "A")
    row = g.add(a, g.linear(x, d, "B"), "row") if parallel else g.linear(a, d, "B")
    g.loss(g.linear(row, d, "readout"))
    g.freeze("readout")
    return g, row.name


def _reaches(graph, row):
    """Two tied reaches of coefficient 3 (power 2, gap 1/2) crossing at ratios 4 (A) and 9 (B), paths off ``graph``."""
    return tuple(crossover.Reach(crossover.Crossover(name, "delta", "width", "claim", "identity", Fraction(1),
                                                     Fraction(1, 2), (), ratio, 2, None, (), True),
                                 crossover.LOWERS, Fraction(3), tied=True, path=provenance(graph, name, row))
                 for name, ratio in (("A", 4.0), ("B", 9.0)))


def _fit(graph, row, steps):
    """The gate's low-side fit (`coord.law_fit`) of RMS = 1 + (1 + 4/r)^(3/2) (1 + 9/r)^(3/2), a constant path and
    one reading both claims, at 30 seeds of 0.1 % multiplicative noise on RMS² at Llama's widths."""
    ratios = np.asarray([w / coord.WIDTHS["llama"][0] for w in coord.WIDTHS["llama"]])
    law = (1 + (1 + 4 / ratios) ** 1.5 * (1 + 9 / ratios) ** 1.5) ** 2
    ys = law * (1 + 0.001 * np.random.default_rng(0).standard_normal((30, len(ratios))))
    why, (fit,) = coord.law_fit(_reaches(graph, row), Fraction(0), ratios.tolist(), np.sqrt(ys), None, graph, steps)
    assert why is None
    return fit, law


def test_a_path_reading_both_reaches_fits_only_where_they_compose():
    """In series (A feeds B) one term reads both claims, so the law's mean is in the null set (`coord.mix_atoms`) and
    its lack of fit is not rejected at 0.05; in parallel branches meeting only at an add, at one step, no term does: the product's square is
    outside the family and the lack of fit rejects. Over ten steps the parallel branches share the loss, so the
    product is back."""
    serial, row = _graph(parallel=False)
    fit, law = _fit(serial, row, 1)
    mapping = np.asarray(fit["map"])
    assert seeds.in_null((coord.cone_generators(fit, mapping), mapping.T @ law, None, mapping))
    assert coord.lack_of_fit(fit, 0.05)["D2_rejects"] is False
    parallel, row = _graph(parallel=True)
    assert composing(parallel, [r.path for r in _reaches(parallel, row)], 1) == set()
    fit, law = _fit(parallel, row, 1)
    mapping = np.asarray(fit["map"])
    assert not seeds.in_null((coord.cone_generators(fit, mapping), mapping.T @ law, None, mapping))
    assert coord.lack_of_fit(fit, 0.05)["D2_rejects"] is True
    family = coord.mix_atoms(_reaches(parallel, row), parallel, coord.STEPS)
    assert family == coord.mix_atoms(_reaches(serial, "B"), serial, 1)


def test_carriers_sharing_a_parameter_compose_at_one_step():
    """Two branches meeting at an add compose where their ops are one parameter (one update, nonlinear in the summed
    gradient), and not where they are two."""
    for tied, expected in ((True, True), (False, False)):
        g = Graph()
        d = g.dim("d", width=1)
        x = g.input("x", d)
        u = g.linear(x, d, "U")
        v = g.linear(x, d, "V", shared="U" if tied else None)
        row = g.add(u, v, "row")
        g.loss(g.linear(row, d, "readout"))
        g.freeze("readout")
        assert bool(composing(g, [provenance(g, "U", "row"), provenance(g, "V", "row")], 1)) is expected
