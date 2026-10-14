"""`experiments.attention_coherence` on the shipped path: Q_j is `depth_coherence.decompose`'s init-map family, and the
statistic fires (grows like L) on a stack made coherent by construction."""
import pytest
import torch

from experiments import attention_coherence as ac
from experiments import depth_coherence as dc

pytestmark = pytest.mark.slow


def test_q_is_the_decomposition_init_map_family():
    model, optimizer = dc.build("transformer", "B", "adam", 4, 0)
    batch = dc.make_batch("transformer", 8, 1000)
    us = dc.units(model)
    dc.stepper(model, optimizer, 0.003)(batch)
    flat, _, _ = dc.decompose(model, batch, us)
    Q, _, D = ac.changes(model, batch, us)
    attn = [k for k, u in enumerate(us) if u.residual.output.name == ac.ATTN]
    torch.testing.assert_close(Q, flat["prop0"][attn], rtol=1e-12, atol=1e-14)
    assert len(D) == 4 and (D > 0).all()


def test_the_statistic_fires_on_a_coherent_stack():
    small, large = (ac.measure(64, L, 0, 1, 0.003)["control"] for L in (4, 16))
    assert large > 3 * small
