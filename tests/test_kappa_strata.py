"""`tp.strata`: a stream's exact stratum weights, each held position's stratum, and the post-stratified rows."""
import itertools
import math

import numpy as np
import pytest
import torch
from scipy import stats

from tensor_engine.assumptions import DataLaw
from tensor_engine.errors import LimitRefusal
from tensor_engine.tp import strata

from .tp_kappa_helpers import zipf_stream

BURSTY = (0, 0, 1, 0, 0, 2, 1)       # a window's pairs share tokens: the i.i.d.-bigram model misses its law


def _stratum(n_bg: int, n_in: int) -> tuple[int, int]:
    return (int(np.searchsorted(strata.BIGRAMS, n_bg, side="right") - 1),
            int(np.searchsorted(strata.INPUTS, n_in, side="right") - 1))


def _placements(ids: tuple, rows: int, seq_len: int) -> np.ndarray:
    """Every placement of the ``rows`` step windows' starts and the held position on the circular stream, tallied
    into strata in exact integers (the starts' multisets weighted by their multinomial counts)."""
    n = len(ids)
    pair = [(ids[t], ids[(t + 1) % n]) for t in range(n)]
    c_x = [[sum(pair[(s + u) % n][0] == pair[t][0] for u in range(seq_len)) for t in range(n)] for s in range(n)]
    c_xy = [[sum(pair[(s + u) % n] == pair[t] for u in range(seq_len)) for t in range(n)] for s in range(n)]
    found = np.zeros((len(strata.BIGRAMS), len(strata.INPUTS)), dtype=object)
    for starts in itertools.combinations_with_replacement(range(n), rows):
        ways = math.factorial(rows) // math.prod(math.factorial(starts.count(s)) for s in set(starts))
        for t in range(n):
            found[_stratum(sum(c_xy[s][t] for s in starts), sum(c_x[s][t] for s in starts))] += ways
    return (found / n ** (rows + 1)).astype(float)


@pytest.mark.parametrize("ids, rows, seq_len", [(BURSTY, 2, 3), ((0, 1, 1, 2, 0), 3, 2), ((2, 0, 1, 0, 0, 1, 2), 5, 3),
                                                ((0, 0, 0, 0, 1, 0), 16, 5), ((0, 1, 0, 1, 0, 0), 20, 4)])
def test_the_weights_are_the_brute_force_law_of_window_sampling_over_every_placement(ids, rows, seq_len):
    """Both expansions (R <= 15: around F_x to order R; above: around H, exactly) against every placement."""
    found, radius = strata.weights(DataLaw(stream=ids, vocab=3), rows, seq_len)
    assert np.allclose(found, _placements(ids, rows, seq_len), rtol=0, atol=1e-12)
    assert radius == 0.0


def test_windows_longer_than_the_last_input_bin_keep_the_brute_force_law():
    """seq_len 140: a window's c_x passes the saturation bin at 129 and a bigram's c_xy every n_bg bin."""
    ids = tuple([0] * 120 + [1, 0, 2] * 10)
    found, radius = strata.weights(DataLaw(stream=ids, vocab=3), 1, 140)
    assert np.allclose(found, _placements(ids, 1, 140), rtol=0, atol=1e-12) and radius == 0.0


def test_the_saturating_product_is_the_brute_force_convolution_with_mass_beyond_the_saturation_bin():
    """`_times` of (c_x, c_xy) laws with mass up to c_x = 150 against the direct double sum, c_x saturated at 129 and
    c_xy cut below 16."""
    gen = np.random.default_rng(0)
    a, b = gen.random((2, 151, 5)), gen.random((2, 140, 20))
    expected = np.zeros((2, strata.INPUTS[-1] + 1, strata.BIGRAMS[-1]))
    for i, j, k, m in itertools.product(range(151), range(5), range(140), range(20)):
        if j + m < strata.BIGRAMS[-1]:
            expected[:, min(i + k, strata.INPUTS[-1]), j + m] += a[:, i, j] * b[:, k, m]
    assert np.allclose(strata._times(a, b), expected, rtol=1e-12, atol=0)


def test_the_iid_bigram_model_misses_a_bursty_streams_law():
    """The old model (the R P step positions i.i.d. bigram draws: n_bg ~ Bin(RP, p_xy), the rest of n_in
    ~ Bin(RP - n_bg, (p_x - p_xy) / (1 - p_xy))) against the same placements the weights match."""
    rows, seq_len, n = 2, 3, len(BURSTY)
    exact = _placements(BURSTY, rows, seq_len)
    pairs = [(BURSTY[t], BURSTY[(t + 1) % n]) for t in range(n)]
    model = np.zeros_like(exact)
    for pair in set(pairs):
        p, p_x = pairs.count(pair) / n, BURSTY.count(pair[0]) / n
        for n_bg in range(rows * seq_len + 1):
            rest = stats.binom.pmf(np.arange(rows * seq_len - n_bg + 1), rows * seq_len - n_bg, (p_x - p) / (1 - p))
            for extra, mass in enumerate(rest):
                model[_stratum(n_bg, n_bg + extra)] += p * stats.binom.pmf(n_bg, rows * seq_len, p) * mass
    assert np.abs(model - exact).max() > 1e-2
    assert np.allclose(strata.weights(DataLaw(stream=BURSTY, vocab=3), rows, seq_len)[0], exact, rtol=0, atol=1e-12)


def test_the_truncated_expansion_lies_within_its_proved_radius_of_the_exact_law():
    """A bursty Zipf stream (L = 1e5): the shipped tolerance's radius is below 1e-10 and encloses the exact weights
    (every bigram expanded exactly, tolerance 0); a loose tolerance's larger radius still encloses them."""
    gen = np.random.default_rng(0)
    draws = gen.zipf(1.3, 60_000) % 400
    ids = np.concatenate([draws[s:s + 40] for s in gen.integers(0, len(draws) - 40, 2500)])
    stream = DataLaw(stream=ids, vocab=400).stream
    exact, none = strata._weights(stream, 64, 16, 0.0)
    assert none == 0.0
    for tolerance, ceiling in ((strata.TOLERANCE, 1e-10), (1e-4, 1.0)):
        found, radius = strata._weights(stream, 64, 16, tolerance)
        assert 0 < radius <= ceiling
        assert np.abs(found - exact).sum() <= radius + 1e-13
    assert np.abs(found - exact).sum() > 1e-9                      # the loose expansion does truncate


def test_a_held_positions_stratum_counts_its_bigram_and_input_among_the_step_positions():
    step_tokens, step_targets = torch.tensor([[0, 1, 1], [2, 0, 1]]), torch.tensor([[1, 1, 2], [0, 1, 1]])
    held_tokens, held_targets = torch.tensor([[1, 0, 2]]), torch.tensor([[1, 2, 2]])
    found = strata.cells(step_tokens, step_targets, held_tokens, held_targets, 3)
    expected = [_stratum(2, 3), _stratum(0, 2), _stratum(0, 1)]       # (1, 1) twice, input 1 three times; ...
    assert found.tolist() == [a * len(strata.INPUTS) + b for a, b in expected]


@pytest.mark.parametrize("n_bg, bg", list(zip((0, 1, 2, 3, 4, 7, 8, 15, 16), (0, 1, 2, 2, 3, 3, 4, 4, 5))))
def test_counts_on_every_bin_edge_land_in_their_bins(n_bg, bg):
    """The held pair (0, 1): n_bg step pairs (0, 1), n_in - n_bg pairs (0, 2), filler (3, 3)."""
    for n_in, inputs in zip((0, 1, 2, 3, 8, 9, 32, 33, 128, 129), (0, 1, 1, 2, 2, 3, 3, 4, 4, 5)):
        if n_in >= n_bg:
            tokens = torch.tensor([0] * n_in + [3] * (130 - n_in))[None]
            targets = torch.tensor([1] * n_bg + [2] * (n_in - n_bg) + [3] * (130 - n_in))[None]
            found = strata.cells(tokens, targets, torch.tensor([[0]]), torch.tensor([[1]]), 4)
            assert found.tolist() == [bg * len(strata.INPUTS) + inputs], (n_bg, n_in)


def _post(rows: list[torch.Tensor], labels: list[torch.Tensor], weight: np.ndarray) -> torch.Tensor:
    """sum_s w_s T_s / n_s over the given replicas, from scratch."""
    x, s = torch.cat(rows), torch.cat(labels)
    w = torch.as_tensor(weight.reshape(-1))
    return sum(w[c] * x[s == c].mean(0) for c in torch.unique(s).tolist() if w[c] > 0)


def _weight(**cells) -> np.ndarray:
    weight = np.zeros((len(strata.BIGRAMS), len(strata.INPUTS)))
    for cell, w in cells.items():
        weight.reshape(-1)[int(cell[1:])] = w
    return weight


def test_the_pseudo_values_are_the_delete_one_replica_jackknife_of_the_post_stratified_mean():
    """Replicas of random strata and two-column rows: each pseudo-value is R theta - (R - 1) theta_(-r), theta_(-r)
    the post-stratified mean recomputed without replica r; the strata's parts sum to their mean, and the reported
    correction is its distance from theta in standard errors."""
    gen = torch.Generator().manual_seed(0)
    weight = _weight(c0=0.4, c1=0.3, c2=0.2, c7=0.1)
    live = torch.tensor([0, 1, 2, len(strata.INPUTS) + 1])
    labels = [live[torch.randint(0, 4, (int(torch.randint(3, 9, (1,), generator=gen)),), generator=gen)]
              for _ in range(40)]
    rows = [torch.randn(len(s), 2, generator=gen, dtype=torch.float64) + s[:, None] for s in labels]
    found, parts, bound, correction = strata.pseudo(rows, labels, weight, 0.0)
    theta = _post(rows, labels, weight)
    left = torch.stack([_post(rows[:r] + rows[r + 1:], labels[:r] + labels[r + 1:], weight) for r in range(40)])
    assert torch.allclose(found, 40 * theta - 39 * left, rtol=0, atol=1e-12) and bound is None
    assert torch.allclose(parts[:, 1:].sum(0), found.mean(0), rtol=0, atol=1e-12)
    assert parts[:, 0].tolist() == pytest.approx(weight.reshape(-1).tolist())
    assert correction == pytest.approx(((found.mean(0) - theta).abs() / (found.std(0) / math.sqrt(40))).max().item())
    with pytest.raises(ValueError, match="recorded stream"):
        strata.weights(DataLaw(stream=DataLaw(stream=BURSTY, vocab=3).stream.record, vocab=3), 3, 2)
    with pytest.raises(ValueError, match="windows of 7 pairs"):
        strata.weights(DataLaw(stream=BURSTY, vocab=3), 3, 7)


def test_the_pseudo_values_rounding_bounds_their_shift_and_can_exceed_every_rows_own():
    """Per-position shifts bounded by ``rounding`` move each pseudo-value by at most its bound (random sign patterns),
    and a heavy stratum held unevenly scales a pseudo-value's shift beyond any position's own bound."""
    weight = _weight(c0=0.1, c7=0.9)
    gen, seven = torch.Generator().manual_seed(0), len(strata.INPUTS) + 1
    labels = [torch.tensor([0, 0, 0, seven]), torch.tensor([0, seven, seven, seven]), torch.tensor([0, 0, 0, seven])]
    rows = [torch.randn(4, 2, generator=gen, dtype=torch.float64) for _ in labels]
    delta = [torch.full((4, 2), 1e-3, dtype=torch.float64) for _ in rows]
    found, _, bound, _ = strata.pseudo(rows, labels, weight, 0.0, delta)
    for _ in range(200):
        shifted = [x + d * torch.randint(0, 2, x.shape, generator=gen) * 2 - d for x, d in zip(rows, delta)]
        assert ((strata.pseudo(shifted, labels, weight, 0.0)[0] - found).abs() <= bound * (1 + 1e-12)).all()
    assert bound.min().item() > 1e-3 and bound[1].min().item() > 2e-3


def test_the_jackknife_removes_the_pooled_ratio_bias_at_several_positions_per_replica():
    """Two held positions per replica, 50 replicas: a replica is A (probability 1/3: both in stratum 0, rows 1) or B
    (one in stratum 0, one in stratum 7, rows 0), so w = (2/3, 1/3), mu_0 = 1/2, E[row] = 1/3. Given M B-replicas,
    stratum 0's pooled mean is 2(50 - M) / (100 - M), concave in M: the post-stratified mean is biased by -2.5e-3 given
    coverage (M >= 2); the jackknife's mean, exact over M, by below 1e-5 (O(1/R^2))."""
    weight, seven, replicas = _weight(c0=2 / 3, c7=1 / 3), len(strata.INPUTS) + 1, 50
    plain = jackknifed = mass = 0.0
    for m in range(2, replicas + 1):
        p = stats.binom.pmf(m, replicas, 2 / 3)
        rows = [torch.ones(2, 1, dtype=torch.float64)] * (replicas - m) + [torch.zeros(2, 1, dtype=torch.float64)] * m
        labels = [torch.tensor([0, 0])] * (replicas - m) + [torch.tensor([0, seven])] * m
        theta = _post(rows, labels, weight).item()
        assert theta == pytest.approx(2 / 3 * 2 * (replicas - m) / (2 * replicas - m), abs=1e-15)
        plain, jackknifed, mass = (plain + p * theta, jackknifed + p * strata.pseudo(rows, labels, weight, 0.0)[0]
                                   .mean().item(), mass + p)
    assert plain / mass - 1 / 3 < -2e-3
    assert abs(jackknifed / mass - 1 / 3) < 1e-5


def test_a_bin_one_replica_dominates_refuses_however_many_replicas_hold_it():
    """64 replicas of 32 positions; a 5% stratum held by 32 positions of one replica and one of another. Its pooled
    mean is the first replica's, whose residual the pooled mean cancels: its effective replicas n^2 / sum n_r^2 are
    33^2 / (32^2 + 1) = 1.06, so the estimate refuses; held by one replica, however many positions, or by none, it
    refuses too: no neighbour's mean stands in for it."""
    weight, seven = _weight(c0=0.95, c7=0.05), len(strata.INPUTS) + 1
    rows = [torch.ones(32, 1, dtype=torch.float64) for _ in range(64)]
    labels = [torch.full((32,), seven), torch.tensor([seven] + [0] * 31)] + [torch.zeros(32, dtype=torch.int64)] * 62
    with pytest.raises(LimitRefusal, match="bins of weight 0.05 had fewer than 2 effective replicas.*0.25"):
        strata.pseudo(rows, labels, weight, 0.25)
    with pytest.raises(LimitRefusal, match="bins of weight 0.05"):
        strata.pseudo(rows, [labels[0]] + labels[2:] + [labels[2]], weight, 0.25)
    with pytest.raises(LimitRefusal, match="bins of weight 0.05"):
        strata.pseudo(rows, labels[2:] + labels[2:4], weight, 0.25)        # held by none
    balanced = [torch.tensor([seven] * 16 + [0] * 16)] * 2 + labels[2:]
    assert strata.pseudo(rows, balanced, weight, 0.25)[0].mean().item() == pytest.approx(1.0)


def test_the_jackknife_standard_error_is_calibrated_on_unevenly_held_clustered_bins():
    """400 draws of 64 replicas of 8 positions, each replica's rows sharing a cluster effect: a third of the replicas
    put all their positions in stratum 7, the rest each with probability 0.05. Over the draws the estimate's error in
    jackknife standard errors falls within 2 of them at the normal rate (0.954, binomial 3-sigma band)."""
    weight, seven = _weight(c0=0.75, c7=0.25), len(strata.INPUTS) + 1
    gen, inside = torch.Generator().manual_seed(0), []
    for _ in range(400):
        heavy = torch.rand(64, generator=gen) < 1 / 3
        labels = [torch.where(h | (torch.rand(8, generator=gen) < 0.05), seven, 0) for h in heavy]
        rows = [(torch.randn(1, generator=gen) + (s == seven) * 2.0 + 0.5 * torch.randn(8, generator=gen)
                 ).to(torch.float64)[:, None] for s in labels]
        found = strata.pseudo(rows, labels, weight, 0.0)[0][:, 0]
        inside.append(abs(found.mean().item() - 0.25 * 2.0) < 2 * found.std().item() / 8)
    assert 0.954 - 3 * 0.0105 < np.mean(inside) < 0.954 + 3 * 0.0105, np.mean(inside)


def test_a_bin_joins_its_nearest_cell_of_weight_same_n_bg_bin_first_until_every_bin_is_covered():
    """At 200 replicas only (1, 3) fails the floor: it joins (1, 1), two n_in bins away in its n_bg bin, not (0, 3)
    one n_bg bin away; the bin is named by its heavier cell and holds both weights."""
    weight = np.zeros((len(strata.BIGRAMS), len(strata.INPUTS)))
    weight[0, 0], weight[0, 3], weight[1, 1], weight[1, 3] = 0.3, 0.2, 0.49, 0.01
    of, binned, failure = strata.bins(weight, 0.0, 200, 1)
    cell = len(strata.INPUTS)
    assert of.tolist() == [cell + 1 if c == cell + 3 else c for c in range(weight.size)]
    assert binned[1, 1] == pytest.approx(0.5) and binned[1, 3] == 0 and binned[0, 3] == 0.2
    tails = stats.binom.cdf(strata.needed(1) - 1, 200, binned[binned > 0])
    assert failure == pytest.approx(tails.sum()) and tails.max() <= strata.FAILURE / 4


def test_bins_cover_a_zipf_stream_over_the_gpt2_vocabulary_at_192_replicas_and_merge_to_one_at_64():
    """Arm (d)'s operating point, 1 window of 32 positions over K = 50304 (an i.i.d. Zipf stream, p_i ~ 1 / i): 12
    cells, the lightest below 1e-6. A bin needs 15 replicas holding it before every split of 32 positions gives it two
    effective replicas, so at 64 replicas the cells merge into one bin (the plain mean); at 192 into two bins (a
    coarsening of the cells, weight kept), each covered except with probability below FAILURE / 12, and 192 sampled
    replicas cover both."""
    data = zipf_stream()
    weight, radius = strata.weights(data, 1, 32)
    w = weight.reshape(-1)
    assert (w > 0).sum() == 12 and w[w > 0].min() < 1e-6 and strata.needed(32) == 15
    assert (strata.bins(weight, radius, 64, 32)[1] > 0).sum() == 1
    of, binned, failure = strata.bins(weight, radius, 192, 32)
    b = binned.reshape(-1)
    assert np.allclose([w[of.numpy() == h].sum() for h in np.flatnonzero(b)], b[b > 0], rtol=0, atol=1e-15)
    assert (of.numpy()[np.flatnonzero(b)] == np.flatnonzero(b)).all() and (b[w == 0] == 0).all()
    assert (b > 0).sum() == 2 and failure <= strata.FAILURE
    gen, ids = np.random.default_rng(1), torch.tensor(data.stream.ids)
    def window(start):
        at = (start + torch.arange(33)) % len(ids)
        return ids[at[:-1]][None], ids[at[1:]][None]
    labels = [of[strata.cells(*window(s), *window(t), 50304)] for s, t in gen.integers(0, len(ids), (192, 2))]
    rows = [torch.randn(32, 1, dtype=torch.float64) for _ in labels]
    assert strata.pseudo(rows, labels, binned, failure)[1][:, 0].sum().item() == pytest.approx(1)


def test_the_effective_replicas_floor_holds_at_every_split_once_needed_replicas_hold_a_bin():
    """`needed`: k replicas each holding 1..P of a bin's positions have n^2 / sum n_r^2 >= 2 at k = needed(P) for every
    split (enumerated), and some split falls below 2 at needed(P) - 1."""
    for positions in (1, 2, 4, 8, 16):
        k = strata.needed(positions)
        def least(k):
            return min(sum(n) ** 2 / sum(v * v for v in n)
                       for n in itertools.combinations_with_replacement(range(1, positions + 1), k))
        assert least(k) >= strata.CONTRIBUTORS and (k == strata.CONTRIBUTORS or least(k - 1) < strata.CONTRIBUTORS)


def test_post_stratifying_on_the_bins_is_unbiased_given_coverage_against_every_placement():
    """One held position per replica, four replicas, the row an arbitrary function of the (step, held) starts, the
    bins the rule draws at 30 replicas (any partition fixed before sampling): over every placement, the bins'
    jackknifed estimate averaged over the covered draws is E[row], the exact strata's sum_c w_c mu_c (given the bins'
    counts each bin's mean, with or without one replica, is an average of draws from it); the others refuse."""
    ids, replicas = (0, 1, 1, 2, 0, 2, 1), 4
    n, data = len(ids), DataLaw(stream=(0, 1, 1, 2, 0, 2, 1), vocab=3)
    weight, radius = strata.weights(data, 1, 2)
    of, binned, _ = strata.bins(weight, radius, 30, 1)
    assert (weight > 0).sum() > (binned > 0).sum() > 1
    value = np.random.default_rng(0).integers(0, 3, (n, n)).astype(float)     # per (step start, held start)
    pair = lambda t: (torch.tensor([[ids[t % n]]]), torch.tensor([[ids[(t + 1) % n]]]))
    step = lambda s: tuple(torch.tensor([[ids[(s + u) % n] for u in range(k, k + 2)]]) for k in (0, 1))
    draws = {}
    for s, t in itertools.product(range(n), repeat=2):
        key = (int(strata.cells(*step(s), *pair(t), 3)), value[s, t])
        draws[key] = draws.get(key, 0) + 1 / n ** 2
    cells = np.zeros(weight.size)
    means = np.zeros(weight.size)
    for (cell, v), p in draws.items():
        cells[cell] += p
        means[cell] += p * v
    assert np.allclose(cells, weight.reshape(-1), rtol=0, atol=1e-12)
    truth = value.mean()
    assert (means[cells > 0] / cells[cells > 0]) @ cells[cells > 0] == pytest.approx(truth, abs=1e-12)
    outcomes = list(draws.items())
    covered = mass = 0.0
    for chosen in itertools.combinations_with_replacement(range(len(outcomes)), replicas):
        p = math.factorial(replicas) / math.prod(math.factorial(chosen.count(c)) for c in set(chosen))
        p *= math.prod(outcomes[c][1] for c in chosen)
        labels = [of[torch.tensor([outcomes[c][0][0]])] for c in chosen]
        try:
            found = strata.pseudo([torch.tensor([[outcomes[c][0][1]]]) for c in chosen], labels, binned, 0.0)[0]
        except LimitRefusal:
            continue
        covered, mass = covered + p * found.mean().item(), mass + p
    assert 0 < mass < 1
    assert covered / mass == pytest.approx(truth, abs=1e-12)
