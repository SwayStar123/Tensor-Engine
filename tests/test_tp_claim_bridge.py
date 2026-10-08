"""The TP calculator reads its width powers from the single-source claims."""
from fractions import Fraction

import torch

from tensor_engine.claims import MLP_GAUSSIAN_PROCESS_LIMIT, SUM_OF_MEAN_PLUS_NOISE
from tensor_engine.tp import claim_bridge
from tensor_engine.tp.series import Series
from tensor_engine.tp.tape import Tape


class _Layout:
    def sum_factor(self, dims):
        return 1.0, len(dims)

    def along(self, parity, dims):
        return parity


def _changed(claim, terms):
    return claim.__class__(**{**claim.__dict__, "terms": terms})


def test_tp_sums_read_the_sum_claim(monkeypatch):
    tape = Tape(_Layout())
    x = Series.of(torch.tensor([2.0]), parity={"source": -1})
    assert tape._summed(x, ("width",)).lead == Fraction(1, 2)

    changed = _changed(SUM_OF_MEAN_PLUS_NOISE,
                       ((('size', Fraction(1)), ('mean', Fraction(1))),
                        (('size', Fraction(1, 3)), ('noise', Fraction(1)))))
    monkeypatch.setattr(claim_bridge, "SUM_OF_MEAN_PLUS_NOISE", changed)
    assert tape._summed(x, ("width",)).lead == Fraction(1, 3)


def test_tp_gaussian_normalisation_reads_the_limit_claim(monkeypatch):
    assert claim_bridge.gaussian_weight_power(2) == 1
    terms = ((('sigma', Fraction(1)), ('fan_in', Fraction(1, 3)),
              ('x', Fraction(1)), ('factor', Fraction(1))),)
    monkeypatch.setattr(claim_bridge, "MLP_GAUSSIAN_PROCESS_LIMIT",
                        _changed(MLP_GAUSSIAN_PROCESS_LIMIT, terms))
    assert claim_bridge.gaussian_weight_power(2) == Fraction(2, 3)


def test_non_claim_policy_is_explicit():
    assert claim_bridge.NOT_BRIDGED
    assert all("policy" in reason or "read through" in reason for reason in claim_bridge.NOT_BRIDGED)
