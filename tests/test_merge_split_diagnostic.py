"""`experiments.merge_split_diagnostic`: one tiny run, and its per-term decomposition sums to the measured change."""
import pytest
import torch

import experiments.merge_split_diagnostic as msd
from tensor_engine.model_zoo.hdit import HDiT

pytestmark = pytest.mark.usefixtures("one_thread")



def test_a_tiny_run_records_every_quantity_and_each_layers_terms_sum_to_its_measured_change(monkeypatch):
    seen = []
    real = msd.layer_terms

    def spy(w, dw, x, dx):
        measured, terms = real(w, dw, x, dx)
        seen.append((measured, terms))
        return measured, terms

    monkeypatch.setattr(msd, "layer_terms", spy)
    def diagonal(s):
        return HDiT(width_outer=s, width_mid=2 * s)

    rules = msd.rules_for(diagonal, {"s": (32, 64)})
    out = msd.run(diagonal, rules, {"s": 32}, seed=0, steps=2, record={2})
    assert list(out) == [2] and set(out[2]) == set(msd.QUANTITIES)
    assert all(torch.isfinite(torch.tensor(v)) for v in out[2].values())
    assert len(seen) == 2                                              # merge and split, once at the recorded step
    for measured, terms in seen:
        assert set(terms) == {"dW.x0", "W0.dx", "dW.dx"} and measured.abs().max() > 0
        torch.testing.assert_close(sum(terms.values()), measured, rtol=1e-4, atol=1e-5 * measured.abs().max().item())
