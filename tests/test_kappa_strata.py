"""`tp.strata`: a stream's exact stratum weights, each held position's stratum, and the post-stratified rows."""
import itertools

import numpy as np
import pytest
import torch

from tensor_engine.assumptions import DataLaw
from tensor_engine.tp import strata

TOY = DataLaw(stream=(0, 1, 1, 2, 0), vocab=3)


def _stratum(n_bg: int, n_in: int) -> tuple[int, int]:
    return (int(np.searchsorted(strata.BIGRAMS, n_bg, side="right") - 1),
            int(np.searchsorted(strata.INPUTS, n_in, side="right") - 1))


@pytest.mark.parametrize("positions", [1, 3, 5])
def test_the_weights_are_the_brute_force_law_of_the_model_over_every_placement(positions):
    """`STREAM_STRATA`'s model enumerated: every placement of the step positions' and the held position's bigram
    windows on the circular stream (5^(N+1) of them, equally likely) tallied into strata, against the weights."""
    ids = TOY.stream.ids
    pair = [(int(ids[t]), int(ids[(t + 1) % len(ids)])) for t in range(len(ids))]
    found = np.zeros((len(strata.BIGRAMS), len(strata.INPUTS)))
    for *step, held in itertools.product(range(len(ids)), repeat=positions + 1):
        n_bg = sum(pair[t] == pair[held] for t in step)
        n_in = sum(pair[t][0] == pair[held][0] for t in step)
        found[_stratum(n_bg, n_in)] += 1
    found /= len(ids) ** (positions + 1)
    assert np.allclose(strata.weights(TOY, positions), found, rtol=0, atol=1e-12)


def test_a_held_positions_stratum_counts_its_bigram_and_input_among_the_step_positions():
    step_tokens, step_targets = torch.tensor([[0, 1, 1], [2, 0, 1]]), torch.tensor([[1, 1, 2], [0, 1, 1]])
    held_tokens, held_targets = torch.tensor([[1, 0, 2]]), torch.tensor([[1, 2, 2]])
    found = strata.cells(step_tokens, step_targets, held_tokens, held_targets, 3)
    expected = [_stratum(2, 3), _stratum(0, 2), _stratum(0, 1)]       # (1, 1) twice, input 1 three times; ...
    assert found.tolist() == [a * len(strata.INPUTS) + b for a, b in expected]


def test_the_pseudo_rows_mean_is_the_post_stratified_estimate_and_empty_strata_collapse_and_say_so():
    weight = np.zeros((len(strata.BIGRAMS), len(strata.INPUTS)))
    weight[0, 0], weight[0, 2], weight[1, 1] = 0.5, 0.3, 0.2       # [0, 2] never sampled: onto [0, 0], its row's
    rows = [torch.tensor([[1.0], [3.0]], dtype=torch.float64), torch.tensor([[5.0]], dtype=torch.float64)]
    labels = [torch.tensor([0, len(strata.INPUTS) + 1]), torch.tensor([0])]
    found, moved = strata.pseudo(rows, labels, weight)
    assert moved == pytest.approx(0.3)
    assert found.mean(0).item() == pytest.approx(0.8 * (1 + 5) / 2 + 0.2 * 3)
    with pytest.raises(ValueError, match="recorded stream"):
        strata.weights(DataLaw(stream=TOY.stream.record, vocab=3), 3)
