"""Claim perturbations reach each TP calculator consumer."""
from fractions import Fraction

import torch

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.claims import MLP_GAUSSIAN_PROCESS_LIMIT, SUM_OF_MEAN_PLUS_NOISE
from tensor_engine.tp import claim_bridge
from tensor_engine.tp.program import GrownMatrix, LimitModel
from tensor_engine.tp.series import Scalar, Series
from tensor_engine.tp.tape import Node, Tape
from tensor_engine.tp.updates import AdamPairs, FiniteRank, Hyper, muon_core

from .models import mlp


class _Layout:
    def sum_factor(self, dims):
        return 4.0, len(dims)

    def along(self, parity, dims):
        return parity

    def grows(self, dim):
        return True


class _Resolution:
    def __init__(self, resolved):
        self.value = torch.tensor(resolved)

    def resolved(self, *args):
        return self.value


def _changed(claim, terms):
    return claim.__class__(**{**claim.__dict__, "terms": terms})


def _sum_claim(mean=2, noise=Fraction(1, 3)):
    return _changed(SUM_OF_MEAN_PLUS_NOISE,
                    ((('size', Fraction(mean)), ('mean', Fraction(1))),
                     (('size', Fraction(noise)), ('noise', Fraction(1)))))


def test_tape_mean_and_odd_sums_read_the_sum_claim(monkeypatch):
    tape = Tape(_Layout())
    even = Series.of(torch.tensor([2.0]))
    odd = Series.of(torch.tensor([3.0]), parity={"source": -1})
    assert (tape._summed(even, ("width",)).lead,
            tape._summed(even, ("width",)).coef(1).item()) == (1, 8.0)
    assert (tape._summed(odd, ("width",)).lead,
            tape._summed(odd, ("width",)).coef(Fraction(1, 2)).item()) == (Fraction(1, 2), 6.0)

    monkeypatch.setattr(claim_bridge, "SUM_OF_MEAN_PLUS_NOISE", _sum_claim())
    assert (tape._summed(even, ("width",)).lead,
            tape._summed(even, ("width",)).coef(2).item()) == (2, 8.0)
    assert (tape._summed(odd, ("width",)).lead,
            tape._summed(odd, ("width",)).coef(Fraction(1, 3)).item()) == (Fraction(1, 3), 6.0)


def test_null_split_reads_both_sum_channels(monkeypatch):
    tape = Tape(_Layout(), resolution=_Resolution([True, False]))
    before = Series()
    tape._split_null(before, 0, torch.tensor([2.0, 3.0]), torch.ones(2), 4.0, 1, {}, terms=8)
    assert torch.equal(before.coef(1), torch.tensor([8.0, 0.0]))
    assert torch.equal(before.coef(Fraction(1, 2)), torch.tensor([0.0, 6.0]))

    monkeypatch.setattr(claim_bridge, "SUM_OF_MEAN_PLUS_NOISE", _sum_claim())
    after = Series()
    tape._split_null(after, 0, torch.tensor([2.0, 3.0]), torch.ones(2), 4.0, 1, {}, terms=8)
    assert torch.equal(after.coef(2), torch.tensor([8.0, 0.0]))
    assert torch.equal(after.coef(Fraction(1, 3)), torch.tensor([0.0, 6.0]))


def test_bilinear_fluctuation_reads_both_sum_channels(monkeypatch):
    tape = Tape(_Layout(), fluctuations=True)
    a = Node(Series.of(torch.ones(2), parity={"s": -1}), ("width",), (2,), "a")
    b = Node(Series.of(torch.ones(2)), ("width",), (2,), "b")
    fn = lambda x, y: (x * y).sum().reshape(1)
    before = tape.bilinear(fn, a, b, (), moment=("width",)).value
    assert (before.lead, before.coef(Fraction(1, 2)).item()) == (Fraction(1, 2), 4.0)

    monkeypatch.setattr(claim_bridge, "SUM_OF_MEAN_PLUS_NOISE", _sum_claim())
    after = tape.bilinear(fn, a, b, (), moment=("width",)).value
    assert (after.lead, after.coef(Fraction(1, 3)).item()) == (Fraction(1, 3), 4.0)


def test_finite_rank_and_entrywise_actions_read_sum_claim(monkeypatch):
    vector = Series.of(torch.tensor([[1.0], [2.0]]))
    rank = FiniteRank(Series.of(torch.tensor([[2.0], [3.0]])), Series.of(torch.ones(2, 1)),
                      torch.ones(1, 1), Fraction(0), 4.0, 4.0)
    hyper = Hyper(None, Scalar(2.0), None, Scalar(3.0))
    pairs = AdamPairs(2, 2, 4.0, 4.0, hyper, 2, torch.Generator().manual_seed(0))
    pairs.add_step((torch.ones(2, 1), torch.ones(2, 1), Fraction(0), Fraction(0), {}, {}))
    before_rank, before_entry = rank.apply(vector), pairs.apply(vector)
    assert before_rank.lead == before_entry.lead == 1
    assert before_rank.coef(1).tolist() == [[12.0], [18.0]]
    assert before_entry.coef(1).tolist() == [[-36.0], [-36.0]]

    monkeypatch.setattr(claim_bridge, "SUM_OF_MEAN_PLUS_NOISE", _sum_claim())
    after_rank, after_entry = rank.apply(vector), pairs.apply(vector)
    assert after_rank.lead == after_entry.lead == 2
    assert after_rank.coef(2).tolist() == [[12.0], [18.0]]
    assert after_entry.coef(2).tolist() == [[-36.0], [-36.0]]


def test_initialized_weight_and_output_read_gaussian_claim(monkeypatch):
    def matrix():
        graph = mlp(depth=2)
        derivation = derive_for(graph, ADAM)
        model = LimitModel(graph, derivation, parameterize(derivation, ADAM), ADAM,
                           {"in": 8, "hidden": 16, "out": 8}, virtual=16, seed=0)
        return next(p for p in model.params.values() if isinstance(p, GrownMatrix) and p.scale is not None)

    before = matrix()
    before_out = before.act(Series.of(torch.ones(before.c_in, 1, dtype=torch.float64)), False)
    assert before_out.lead == before.scale.exp
    terms = ((('sigma', Fraction(1)), ('fan_in', Fraction(1, 3)),
              ('x', Fraction(1)), ('factor', Fraction(1))),)
    monkeypatch.setattr(claim_bridge, "MLP_GAUSSIAN_PROCESS_LIMIT",
                        _changed(MLP_GAUSSIAN_PROCESS_LIMIT, terms))
    after = matrix()
    after_out = after.act(Series.of(torch.ones(after.c_in, 1, dtype=torch.float64)), False)
    assert after.scale.exp - before.scale.exp == Fraction(-1, 6)
    assert after_out.lead - before_out.lead == Fraction(-1, 6)
    assert after_out.terms[after_out.lead].coef.abs().sum() > 0


def test_muon_norm_reads_sum_claim_for_each_growing_side(monkeypatch):
    d = x = torch.ones(2, 1, dtype=torch.float64)
    coefs = torch.ones(1, dtype=torch.float64)
    baseline = [muon_core(d, x, Fraction(2), Fraction(3), coefs, 1, 1, gi, go, None)[1]
                for gi, go in ((1, 0), (0, 1), (1, 1))]
    assert baseline == [Fraction(-11, 2), Fraction(-11, 2), Fraction(-6)]
    monkeypatch.setattr(claim_bridge, "SUM_OF_MEAN_PLUS_NOISE", _sum_claim())
    changed = [muon_core(d, x, Fraction(2), Fraction(3), coefs, 1, 1, gi, go, None)[1]
               for gi, go in ((1, 0), (0, 1), (1, 1))]
    assert changed == [Fraction(-6), Fraction(-6), Fraction(-7)]


def test_unbridged_mathematics_inventory_is_exact():
    assert claim_bridge.NOT_BRIDGED == (
        "gaussian.py:GaussianMatrix._apply_unit - Gaussian conditional covariance (unclaimed; unproved)",
        "gaussian.py:GaussianMatrix._zdot - transpose/Z-dot correction (unclaimed; unproved)",
        "select.py:topk_mask - lexicographic top-k limit (unclaimed; unproved)",
        "series.py:smooth - truncated-series asymptotics (unclaimed; unproved)",
        "updates.py:newton_schulz_core - finite-rank polynomial update algebra (unclaimed; unproved)",
        "updates.py:AdamPairs.apply - entrywise-update integral limit (unclaimed; unproved)",
    )
    assert claim_bridge.NUMERICAL_POLICY == (
        "series truncation windows and parity-component caps",
        "Monte Carlo sample counts, null-test error budgets, and numerical tolerances (estimation policy)",
        "unreachable-width and unphysical-step cutoffs (diagnostic policy)",
        "optimizer filters and Newton--Schulz coefficients (read through calculus and newton_schulz)",
        "primitive values and derivatives (read through Primitive.limit and torch.func)",
    )
