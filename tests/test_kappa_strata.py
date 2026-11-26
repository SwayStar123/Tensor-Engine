"""`tp.strata`: a stream's exact stratum weights, each held position's stratum, and the post-stratified rows."""
import itertools
import math

import numpy as np
import pytest
import torch
from scipy import stats

from tensor_engine.assumptions import DataLaw
from tensor_engine.tp import strata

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


def test_the_pseudo_rows_mean_is_the_post_stratified_estimate_and_empty_strata_collapse_and_say_so():
    weight = np.zeros((len(strata.BIGRAMS), len(strata.INPUTS)))
    weight[0, 0], weight[0, 2], weight[1, 1] = 0.5, 0.3, 0.2       # [0, 2] never sampled: onto [0, 0], its row's
    rows = [torch.tensor([[1.0], [3.0]], dtype=torch.float64), torch.tensor([[5.0]], dtype=torch.float64)]
    labels = [torch.tensor([0, len(strata.INPUTS) + 1]), torch.tensor([0])]
    found, moved, parts, _ = strata.pseudo(rows, labels, weight)
    assert moved == pytest.approx(0.3)
    assert found.mean(0).item() == pytest.approx(0.8 * (1 + 5) / 2 + 0.2 * 3)
    assert parts[:, 0].tolist() == pytest.approx([0.8, 0, 0, 0, 0, 0, 0, 0.2] + [0] * 28)   # [0, 2] onto [0, 0]
    assert parts[:, 1].sum().item() == pytest.approx(found.mean(0).item()) and parts[2, 1].item() == 0
    with pytest.raises(ValueError, match="recorded stream"):
        strata.weights(DataLaw(stream=DataLaw(stream=BURSTY, vocab=3).stream.record, vocab=3), 3, 2)
    with pytest.raises(ValueError, match="windows of 7 pairs"):
        strata.weights(DataLaw(stream=BURSTY, vocab=3), 3, 7)


def test_the_pseudo_rows_are_the_delta_method_influence_of_the_post_stratified_mean():
    """Replicas of random strata and two-column rows: the rows' variance / R is the delta-method variance of
    sum_s w_s T_s / n_s (T_s, n_s the replica means of a stratum's row sum and count), their mean the estimate."""
    gen = torch.Generator().manual_seed(0)
    weight = np.zeros((len(strata.BIGRAMS), len(strata.INPUTS)))
    weight[0, :3], weight[1, 1] = torch.tensor([0.4, 0.3, 0.2]).numpy(), 0.1
    live = torch.tensor([0, 1, 2, len(strata.INPUTS) + 1])
    labels = [live[torch.randint(0, 4, (int(torch.randint(3, 9, (1,), generator=gen)),), generator=gen)]
              for _ in range(40)]
    rows = [torch.randn(len(s), 2, generator=gen, dtype=torch.float64) + s[:, None] for s in labels]
    found, moved, parts, _ = strata.pseudo(rows, labels, weight)
    w = torch.as_tensor(weight.reshape(-1))[live]
    counts = torch.stack([(s[:, None] == live).sum(0) for s in labels]).to(torch.float64)
    totals = torch.stack([(s[:, None] == live).to(torch.float64).T @ x for x, s in zip(rows, labels)])
    n_s, t_s = counts.mean(0), totals.mean(0)
    for column in range(2):
        gradient = torch.cat((w / n_s, -w * t_s[:, column] / n_s ** 2))
        delta = gradient @ torch.cov(torch.cat((totals[:, :, column], counts), 1).T) @ gradient / len(rows)
        assert (torch.var(found[:, column]) / len(rows)).item() == pytest.approx(delta.item(), rel=1e-10)
    assert moved == 0.0
    assert torch.allclose(found.mean(0), (w[:, None] * t_s / n_s[:, None]).sum(0), rtol=0, atol=1e-12)


def test_the_pseudo_rows_rounding_bounds_their_shift_and_can_exceed_every_rows_own():
    """Per-position shifts bounded by ``rounding`` move each replica's pseudo row by at most its bound (random sign
    patterns), and a stratum of large weight and few positions scales a row's shift beyond any position's own bound,
    so the largest row's rounding would understate it."""
    weight = np.zeros((len(strata.BIGRAMS), len(strata.INPUTS)))
    weight[0, 0], weight[1, 1] = 0.1, 0.9          # stratum 7 holds 0.9 of the weight and one of eight positions
    gen = torch.Generator().manual_seed(0)
    rows = [torch.randn(4, 2, generator=gen, dtype=torch.float64) for _ in range(2)]
    labels = [torch.tensor([0, 0, 0, len(strata.INPUTS) + 1]), torch.tensor([0, 0, 0, 0])]
    delta = [torch.full((4, 2), 1e-3, dtype=torch.float64) for _ in rows]
    found, _, _, bound = strata.pseudo(rows, labels, weight, delta)
    for _ in range(200):
        shifted = [x + d * torch.randint(0, 2, x.shape, generator=gen) * 2 - d for x, d in zip(rows, delta)]
        assert ((strata.pseudo(shifted, labels, weight)[0] - found).abs() <= bound * (1 + 1e-12)).all()
    assert bound[0].min().item() > 1e-3        # replica 0's pseudo row reads its one stratum-7 position at 0.9 R


def test_a_bin_joins_its_nearest_cell_of_weight_same_n_bg_bin_first_until_every_bin_is_covered():
    """At 200 replicas only (1, 3) fails the floor: it joins (1, 1), two n_in bins away in its n_bg bin, not (0, 3)
    one n_bg bin away; the bin is named by its heavier cell and holds both weights."""
    weight = np.zeros((len(strata.BIGRAMS), len(strata.INPUTS)))
    weight[0, 0], weight[0, 3], weight[1, 1], weight[1, 3] = 0.3, 0.2, 0.49, 0.01
    of, binned, failure = strata.bins(weight, 0.0, 200)
    cell = len(strata.INPUTS)
    assert of.tolist() == [cell + 1 if c == cell + 3 else c for c in range(weight.size)]
    assert binned[1, 1] == pytest.approx(0.5) and binned[1, 3] == 0 and binned[0, 3] == 0.2
    tails = stats.binom.cdf(strata.CONTRIBUTORS - 1, 200, binned[binned > 0])
    assert failure == pytest.approx(tails.sum()) and tails.max() <= strata.FAILURE / 4


def _zipf_stream(vocab: int, length: int) -> DataLaw:
    p = 1 / np.arange(1, vocab + 1)
    return DataLaw(stream=np.random.default_rng(0).choice(vocab, length, p=p / p.sum()), vocab=vocab)


def test_bins_cover_a_zipf_stream_over_the_gpt2_vocabulary_at_64_replicas():
    """Arm (d)'s operating point, 1 window of 32 positions over K = 50304 (an i.i.d. Zipf stream, p_i ~ 1 / i): 12
    cells, the lightest below 1e-6, so covering each cell by two replicas at the shipped failure would take over 1e7
    replicas; at 64 the bins (a coarsening of the cells, weight kept) are each covered but with probability below
    FAILURE / 12, and 64 sampled replicas (32 held positions each) cover every bin: nothing collapses."""
    data = _zipf_stream(50304, 1 << 18)
    weight, radius = strata.weights(data, 1, 32)
    w = weight.reshape(-1)
    assert (w > 0).sum() == 12 and w[w > 0].min() < 1e-6
    assert stats.binom.cdf(strata.CONTRIBUTORS - 1, 10 ** 7, w[w > 0].min()) > strata.FAILURE / 12
    of, binned, failure = strata.bins(weight, radius, 64)
    b = binned.reshape(-1)
    assert np.allclose([w[of.numpy() == h].sum() for h in np.flatnonzero(b)], b[b > 0], rtol=0, atol=1e-15)
    assert (of.numpy()[np.flatnonzero(b)] == np.flatnonzero(b)).all() and (b[w == 0] == 0).all()
    assert (b > 0).sum() == 2 and failure <= strata.FAILURE
    gen, ids = np.random.default_rng(1), torch.tensor(data.stream.ids)
    def window(start):
        at = (start + torch.arange(33)) % len(ids)
        return ids[at[:-1]][None], ids[at[1:]][None]
    labels = [of[strata.cells(*window(s), *window(t), 50304)] for s, t in gen.integers(0, len(ids), (64, 2))]
    rows = [torch.randn(32, 1, dtype=torch.float64) for _ in labels]
    assert strata.pseudo(rows, labels, binned)[1] == 0.0


def test_a_bin_held_by_one_replica_is_uncovered_however_many_positions_it_holds():
    """A 5% stratum hit by eight positions of one replica: its pooled mean is that replica's, its centred influence
    sums to zero and it would enter with no spread (curvature 1 or 5 equally likely reads 1.00 for kappa 1.10). It
    collapses onto the covered stratum, so its weight counts as uncovered."""
    weight = np.zeros((len(strata.BIGRAMS), len(strata.INPUTS)))
    weight[0, 0], weight[1, 1] = 0.95, 0.05
    rows = [torch.ones(8, 1, dtype=torch.float64) for _ in range(10)]
    labels = [torch.zeros(8, dtype=torch.int64) for _ in range(9)] + [torch.full((8,), len(strata.INPUTS) + 1)]
    found, moved, parts, _ = strata.pseudo(rows, labels, weight)
    assert moved == pytest.approx(0.05)
    assert parts[:, 0].tolist() == pytest.approx([1.0] + [0] * 35)


def test_post_stratifying_on_the_bins_is_unbiased_given_coverage_against_every_placement():
    """One held position per replica, four replicas, the row an arbitrary function of the (step, held) starts, the
    bins the rule draws at 30 replicas (any partition fixed before sampling): over every placement, the bins' estimate averaged over the covered draws is E[row], the exact strata's sum_c w_c mu_c;
    the collapsed estimate over all draws, its bins read off the sample, is not."""
    ids, replicas = (0, 1, 1, 2, 0, 2, 1), 4
    n, data = len(ids), DataLaw(stream=(0, 1, 1, 2, 0, 2, 1), vocab=3)
    weight, radius = strata.weights(data, 1, 2)
    of, binned, _ = strata.bins(weight, radius, 30)
    assert (weight > 0).sum() > (binned > 0).sum() > 1
    value = np.random.default_rng(0).integers(0, 3, (n, n)).astype(float)     # per (step start, held start)
    pair = lambda t: (torch.tensor([[ids[t % n]]]), torch.tensor([[ids[(t + 1) % n]]]))
    step = lambda s: (torch.tensor([[ids[s], ids[(s + 1) % n]]]), torch.tensor([[ids[(s + 1) % n], ids[(s + 2) % n]]]))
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
    covered = mass = total = 0.0
    for chosen in itertools.combinations_with_replacement(range(len(outcomes)), replicas):
        p = math.factorial(replicas) / math.prod(math.factorial(chosen.count(c)) for c in set(chosen))
        p *= math.prod(outcomes[c][1] for c in chosen)
        labels = [of[torch.tensor([outcomes[c][0][0]])] for c in chosen]
        found, moved, _, _ = strata.pseudo([torch.tensor([[outcomes[c][0][1]]]) for c in chosen], labels, binned)
        total += p * found.mean().item()
        if moved == 0:
            covered, mass = covered + p * found.mean().item(), mass + p
    assert 0 < mass < 1
    assert covered / mass == pytest.approx(truth, abs=1e-12)
    assert abs(total - truth) > 1e-3
