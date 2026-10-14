"""`experiments.attention_coherence`: Q_l is `depth_coherence.decompose`'s init-map family on the shipped path, the
prefix statistic is the stated ratio, and it fires (grows like L) on a stack made coherent by construction."""
import pytest
import torch

from experiments import attention_coherence as ac
from experiments import depth_coherence as dc


def test_prefix_ratio_is_the_partial_depth_ratio():
    V = torch.tensor([[1.0, 0.0], [1.0, 2.0], [-2.0, 0.0]], dtype=torch.float64)
    D2 = torch.tensor([1.0, 4.0, 2.0], dtype=torch.float64)
    expected = torch.tensor([3 * 1 / 1, 3 * 8 / 5, 3 * 4 / 7], dtype=torch.float64)
    torch.testing.assert_close(ac.prefix_ratio(V, D2), expected, rtol=1e-14, atol=0)


@pytest.mark.slow
def test_q_is_the_decomposition_init_map_family():
    model, optimizer = dc.build("transformer", "B", "adam", 4, 0)
    batch = dc.make_batch("transformer", 8, 1000)
    us = dc.units(model)
    dc.stepper(model, optimizer, 0.003)(batch)
    flat, _, _ = dc.decompose(model, batch, us)
    Q, _, S = ac.changes(model, batch, us)
    torch.testing.assert_close(Q.flatten(1), flat["prop0"], rtol=1e-12, atol=1e-14)
    assert len(S) == len(us) and (S.flatten(1).norm(dim=1) > 0).all()


@pytest.mark.slow
def test_the_statistic_fires_on_a_coherent_stack():
    small, large = (ac.measure(64, L, 0, 1, 0.003) for L in (4, 16))
    assert large["control"] > 3 * small["control"]
    assert large["control"] > 3 * large["null"]
