"""Claim perturbations reach each TP calculator consumer."""
from fractions import Fraction

import torch

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.claims import MLP_GAUSSIAN_PROCESS_LIMIT, SUM_OF_MEAN_PLUS_NOISE
from tensor_engine.tp import claim_bridge
from tensor_engine.tp.gaussian import Draws
from tensor_engine.tp.program import GrownMatrix, LimitModel
from tensor_engine.tp.series import Origin, Scalar, Series
from tensor_engine.tp.tape import Node, Tape
from tensor_engine.tp.updates import AdamPairs, FiniteRank, Hyper, muon_core

from tensor_engine.model_zoo.models import mlp

FLAT = (Draws.flat(2), Draws.flat(2))     # AdamPairs' unnested particle draws


class _Layout:
    def sum_factor(self, dims):
        return 4.0, len(dims)

    def along(self, parity, dims, kept):
        return parity

    def sum_of(self, parity, dims, kept):
        """`Layout.sum_of` at base / V = 4 per summed dim, CLT where the part is odd."""
        clt = -1 in parity.values()
        return (2.0 if clt else 4.0) ** len(dims), len(dims) * claim_bridge.sum_power(1, zero_mean=clt), clt

    def particles(self, dims):
        return 8

    def collapsed(self, parity, kept):
        return {}

    def grows(self, dim):
        return True

    def _names(self, dims):
        return frozenset(d for d in dims if isinstance(d, str))

    def keeps_unmapped_axes(self, value, lost, name):
        pass


class _Resolution:
    def __init__(self, resolved):
        self.value = torch.tensor(resolved)

    def resolved(self, *args):
        return self.value

    def nonzero(self, name, total, second, terms):
        return torch.ones_like(total, dtype=torch.bool)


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
    assert (tape._summed(even, ("width",), ()).lead,
            tape._summed(even, ("width",), ()).coef(1).item()) == (1, 8.0)
    assert (tape._summed(odd, ("width",), ()).lead,
            tape._summed(odd, ("width",), ()).coef(Fraction(1, 2)).item()) == (Fraction(1, 2), 6.0)

    monkeypatch.setattr(claim_bridge, "SUM_OF_MEAN_PLUS_NOISE", _sum_claim())
    assert (tape._summed(even, ("width",), ()).lead,
            tape._summed(even, ("width",), ()).coef(2).item()) == (2, 8.0)
    assert (tape._summed(odd, ("width",), ()).lead,
            tape._summed(odd, ("width",), ()).coef(Fraction(1, 3)).item()) == (Fraction(1, 3), 6.0)


def test_layout_sum_split_reads_the_sum_claim(monkeypatch):
    """The real `Layout.sum_of`: a part odd under a source varying along a reads the noise channel along a and the mean
    channel along the copied dim b."""
    from tensor_engine import Graph
    from tensor_engine.tp.tape import Layout

    graph = Graph()
    a, b = graph.dim("a", width=1), graph.dim("b", width=1)
    layout = Layout(graph, {"a": 1, "b": 1}, 4)
    layout.add_source("S", (a,))
    assert layout.sum_of({"S": -1}, (a, b), ()) == (0.5 * 0.25, Fraction(3, 2), True)
    assert layout.sum_of({}, (a, b), ()) == (0.25 * 0.25, Fraction(2), False)

    monkeypatch.setattr(claim_bridge, "SUM_OF_MEAN_PLUS_NOISE", _sum_claim())
    assert layout.sum_of({"S": -1}, (a, b), ()) == (0.5 * 0.25, Fraction(1, 3) + 2, True)
    assert layout.sum_of({}, (a, b), ()) == (0.25 * 0.25, Fraction(4), False)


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
    before = tape.bilinear(fn, a, b, ("fixed",), moment=("width",)).value
    assert (before.lead, before.coef(Fraction(1, 2)).item()) == (Fraction(1, 2), 4.0)

    monkeypatch.setattr(claim_bridge, "SUM_OF_MEAN_PLUS_NOISE", _sum_claim())
    after = tape.bilinear(fn, a, b, ("fixed",), moment=("width",)).value
    assert (after.lead, after.coef(Fraction(1, 3)).item()) == (Fraction(1, 3), 4.0)

    even = Node(Series.of(torch.ones(2)), ("width",), (2,), "even")
    mean = tape.bilinear(fn, even, b, ("fixed",), moment=("width",)).value
    assert (mean.lead, mean.coef(2).item()) == (2, 8.0)


def test_mapped_odd_and_gradient_sums_read_the_sum_claim(monkeypatch):
    tape = Tape(_Layout())
    monkeypatch.setattr(claim_bridge, "SUM_OF_MEAN_PLUS_NOISE", _sum_claim())
    odd = Series.of(torch.tensor([2.0]), parity={"source": -1})
    mapped = tape._summed_map(odd, lambda x: x * 3, ("width",), ())
    assert (mapped.lead, mapped.coef(Fraction(1, 3)).item()) == (Fraction(1, 3), 12.0)

    out = Series()
    growing = next(dim for dim in mlp(depth=2).dims.values() if dim.size.get("width") == 1)
    node = Node(Series(), ("batch", growing), (2, 2), "out")
    inp = Node(Series(), ("batch",), (2,), "in")
    tape._add_gradient(out, node, inp, 0, torch.tensor([3.0, 4.0]),
                       {"source": -1}, {}, torch.tensor([9.0, 16.0]))
    assert (out.lead, out.coef(Fraction(1, 3)).tolist()) == (Fraction(1, 3), [6.0, 8.0])


def test_untested_lln_sum_reads_the_sum_claim(monkeypatch):
    tape = Tape(_Layout())
    monkeypatch.setattr(claim_bridge, "SUM_OF_MEAN_PLUS_NOISE", _sum_claim())
    out = Series()
    tape._split_null(out, 0, torch.tensor([3.0]), None, 4.0, 1, {})
    assert (out.lead, out.coef(2).item()) == (2, 12.0)


def test_program_moment_fluctuation_reads_the_sum_claim(monkeypatch):
    program = object.__new__(LimitModel)
    program.layout = _Layout()
    monkeypatch.setattr(claim_bridge, "SUM_OF_MEAN_PLUS_NOISE", _sum_claim())
    result = program.moment_fluctuation(
        lambda a, b: a * b, Series.of(torch.tensor([2.0])),
        Series.of(torch.tensor([3.0])), ("width",))
    assert result == (Fraction(1, 3), 12.0)


def test_update_fluctuation_branches_read_the_sum_claim(monkeypatch):
    unresolved = _Resolution([False])
    monkeypatch.setattr(claim_bridge, "SUM_OF_MEAN_PLUS_NOISE", _sum_claim())
    vector = Series.of(torch.tensor([[2.0], [1.0]]))
    rank = FiniteRank(Series.of(torch.ones(2, 1)), Series.of(torch.tensor([[1.0], [2.0]])),
                      torch.ones(1, 1), Fraction(0), 4.0, 4.0, unresolved)
    rank_out = rank.apply(vector)
    assert rank_out.lead == Fraction(1, 3)
    # X^T y = 1*2 + 2*1; D and K are one, with sqrt(base / particles) scaling.
    rank_expected = torch.tensor([[1.0 * 2.0 + 2.0 * 1.0]]).repeat(2, 1) * (4.0 / 2) ** 0.5
    assert torch.equal(rank_out.coef(Fraction(1, 3)), rank_expected)

    hyper = Hyper(None, Scalar(2.0), None, Scalar(3.0))
    pairs = AdamPairs(2, 2, 4.0, 4.0, hyper, 2, torch.Generator().manual_seed(0), FLAT, unresolved)
    pairs.add_step((torch.ones(2, 1), torch.ones(2, 1), Fraction(0), Fraction(0), {}, {}, frozenset(), frozenset(),
                    Origin.ALGEBRAIC, None))
    adam_out = pairs.apply(vector)
    assert adam_out.lead == Fraction(1, 3)
    # The unit gradient gives a unit first Adam direction; the update is -lr * mult.
    adam_expected = torch.tensor([[2.0 + 1.0]]).repeat(2, 1) * (-2.0 * 3.0) * (4.0 / 2) ** 0.5
    assert torch.equal(adam_out.coef(Fraction(1, 3)), adam_expected)


def test_finite_rank_and_entrywise_actions_read_sum_claim(monkeypatch):
    vector = Series.of(torch.tensor([[1.0], [2.0]]))
    rank = FiniteRank(Series.of(torch.tensor([[2.0], [3.0]])), Series.of(torch.ones(2, 1)),
                      torch.ones(1, 1), Fraction(0), 4.0, 4.0)
    hyper = Hyper(None, Scalar(2.0), None, Scalar(3.0))
    pairs = AdamPairs(2, 2, 4.0, 4.0, hyper, 2, torch.Generator().manual_seed(0), FLAT)
    pairs.add_step((torch.ones(2, 1), torch.ones(2, 1), Fraction(0), Fraction(0), {}, {}, frozenset(), frozenset(),
                    Origin.ALGEBRAIC, None))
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
    baseline = [muon_core(d, x, Fraction(2), Fraction(3), coefs, 1, 1, gi, go, None)[0][0]
                for gi, go in ((1, 0), (0, 1), (1, 1))]
    assert baseline == [Fraction(-11, 2), Fraction(-11, 2), Fraction(-6)]
    monkeypatch.setattr(claim_bridge, "SUM_OF_MEAN_PLUS_NOISE", _sum_claim())
    changed = [muon_core(d, x, Fraction(2), Fraction(3), coefs, 1, 1, gi, go, None)[0][0]
               for gi, go in ((1, 0), (0, 1), (1, 1))]
    assert changed == [Fraction(-6), Fraction(-6), Fraction(-7)]


def test_unbridged_mathematics_inventory_covers_audited_rules():
    audited = [
        "gaussian.py:GaussianMatrix._apply_unit", "gaussian.py:GaussianMatrix._zdot",
        "nulltest.py:threshold", "nulltest.py:resolution_floor", "nulltest.py:Resolution.level",
        "select.py:topk_mask", "series.py:bilinear", "series.py:smooth", "tape.py:Tape._summed", "tape.py:Tape._radial",
        "tape.py:Tape._weighted",
        "updates.py:AdamRunning.push",
        "updates.py:newton_schulz_core", "updates.py:polar_core", "updates.py:AdamPairs.apply",
    ]
    inventoried = [entry.split(" - ", 1)[0] for entry in claim_bridge.NOT_BRIDGED]
    assert inventoried == audited
    assert all("unclaimed; unproved" in entry for entry in claim_bridge.NOT_BRIDGED)


def test_the_particle_fluctuation_contraction_is_applied_after_step_zero(monkeypatch):
    """The `NOT_BRIDGED` statement that the contraction runs at every step (fresh-reader theorem: step 0 only): at
    each forward pass some odd pair's CLT contraction adds a nonzero term the LLN-only product lacks."""
    from tensor_engine import SGD
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.tp import tape

    graph = mlp(depth=2)
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, {"in": 8, "hidden": 16, "out": 8},
                       base_lr=0.5, virtual=32, seed=3)
    contracted = set()
    bilinear = tape.series_bilinear

    def record(*args, **kwargs):
        out = bilinear(*args, **kwargs)
        if kwargs.get("fluctuations") and kwargs.get("moment") is not None:     # the contraction kept (`series.bilinear`)
            lln = bilinear(*args, **{**kwargs, "fluctuations": False, "dropped": None})
            clt = {e: t.coef for e, t in out.terms.items()
                   if e not in lln.terms or not torch.equal(t.coef, lln.terms[e].coef)}
            if any(c.abs().sum() > 0 for c in clt.values()):
                contracted.add(model._fluct_step)
        return out

    monkeypatch.setattr(tape, "series_bilinear", record)
    steps = 2
    model.train(torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]]), steps)
    assert contracted == set(range(steps + 1))
