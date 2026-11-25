"""First-step conditioning when the gates share a draw across uses."""
import numpy as np
import pytest
import torch

from tensor_engine import latent as latent_module
from tensor_engine.latent import TOLERANCE, mixed_law
from tensor_engine.step_constants import GradientLaw, Stat, dense_columns
from tests import bands
from tests.first_step_mhc_cases import _assert_listed_misses, _predict


@pytest.mark.parametrize("name", ["sgd", "adam"])
def test_gates_whose_inputs_share_a_component_across_uses_derive_within_budget(name):
    """The gates' inputs share the shift's direction, so their pre-activations share W_post (shift) at every use: read
    as independent draws per use Adam's W_post was 1.32x of measured; drawn in groups of `latent.GROUP` per-use draws
    sharing the common part, it derives within budget (1.004x at 1024 seeds: the slow test below). Every other gain
    against the listed misses."""
    predicted = _predict("written_shared", name, 8, 16)
    assert 0 < max(predicted.quadrature_error.values()) <= TOLERANCE
    _assert_listed_misses("written_shared", name, predicted, 8, 16)


@pytest.mark.slow
def test_a_shared_gate_source_matches_the_executed_step_at_many_seeds():
    """`written_shared` under Adam at 1024 seeds (relative SE 1.1%): the latent reading over 8 -> 64 groups of 8
    per-use draws sharing a common draw (the root jackknifed per group, each draw's coherent excess at the amplitude
    product) puts W_post at 1.004x and S_post at 1.005x of measured, within 15% + 2 SE (round 2's two-level Gamma match
    was 1.18x); every other gain against the listed misses."""
    predicted = _predict("written_shared", "adam", 8, 16)
    _assert_listed_misses("written_shared", "adam", predicted, 8, 16, 1024)


def test_mixed_law_reads_a_shared_sigmoid_gate_scale():
    """The shared level is integrated over the draws, not Gamma-matched: a signal scale s = sigmoid'(4 z), z ~ N(0, 1)
    shared by every use (`written_shared`'s sharpened gate), 128 uses of Gaussian signals and inputs, against Monte
    Carlo of the uses' process (a two-level Gamma match was 13.6% high on this law)."""
    k, size, group = 128, 2, latent_module.GROUP
    s = torch.sigmoid(torch.tensor(4.0 * np.random.default_rng(0).standard_normal(4096))).numpy()
    scale = s * (1 - s) / np.sqrt(np.mean((s * (1 - s)) ** 2))

    def law(value):
        x = Stat(1.0)
        return GradientLaw(size, dense_columns(size, k, x), 1.0, Stat(value), k, True, x)
    mixed = mixed_law([law(float(v)) for v in scale for _ in range(group)])
    rng = np.random.default_rng(2)
    sums = np.abs((rng.standard_normal((100000, k)) * rng.standard_normal((100000, k))).sum(1))
    sampled = float(np.mean(scale) * sums.mean())
    # `scale` is common to both sides: the Monte Carlo spread is that of the iid |sums|
    assert mixed.grad_l1() / size ** 2 == pytest.approx(sampled, rel=bands.mean_rel(sums))
