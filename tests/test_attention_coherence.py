"""`experiments.attention_coherence`: Q_l / P_l / own_l are `depth_coherence.decompose`'s families on the shipped path,
the statistics are the stated ratios, and the prefix statistic fires (grows like L) on a stack made coherent by
construction."""
import pytest
import torch

from experiments import attention_coherence as ac
from experiments import depth_coherence as dc

D = torch.float64


def test_prefix_ratio_is_the_partial_depth_ratio():
    V = torch.tensor([[1.0, 0.0], [1.0, 2.0], [-2.0, 0.0]], dtype=D)
    D2 = torch.tensor([1.0, 4.0, 2.0], dtype=D)
    expected = torch.tensor([3 * 1 / 1, 3 * 8 / 5, 3 * 4 / 7], dtype=D)
    torch.testing.assert_close(ac.prefix_ratio(V, D2), expected, rtol=1e-14, atol=0)


def test_cumulative_cross_is_lean_s_ratio():
    # two writes, one sample, one token, two features: S_1 = V_0, so the J = 2 ratio is 2 <V_0, V_1>_n / (√mxs s_1 √ms V_0)
    V = torch.tensor([[1.0, 1.0], [2.0, -1.0]], dtype=D).reshape(2, 1, 1, 2)
    s_mxs = torch.tensor([[1.0], [4.0]], dtype=D)
    expected = 2 * ((1 * 2 + 1 * -1) / 2) / (2.0 * 1.0)
    assert abs(ac.cumulative_cross(V, s_mxs) - expected) < 1e-15
    torch.testing.assert_close(ac.mxs(V), torch.tensor([[1.0], [2.5]], dtype=D))


@pytest.mark.slow
def test_changes_are_the_decomposition_families():
    model, optimizer = dc.build("transformer", "B", "adam", 4, 0)
    batch = dc.make_batch("transformer", 8, 1000)
    us = dc.units(model)
    dc.stepper(model, optimizer, 0.003)(batch)
    flat, change, _ = dc.decompose(model, batch, us)
    ch = ac.changes(model, batch, us)
    for key, family in (("Q", "prop0"), ("P", "prop"), ("own", "own")):
        torch.testing.assert_close(ch[key].flatten(1), flat[family], rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(ch["S"][-1].flatten() + (ch["P"][-1] + ch["own"][-1]).flatten(), change.flatten(),
                               rtol=1e-12, atol=1e-14)


@pytest.mark.slow
def test_the_statistic_fires_on_a_coherent_stack():
    small, large = (ac.measure(64, L, 0, 1, 0.003) for L in (4, 16))
    assert large["control"] > 3 * small["control"]
    assert large["control"] > 3 * large["null"]
