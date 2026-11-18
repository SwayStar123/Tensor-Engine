"""`Norm.first_step` of a clamped L2 norm (`F.normalize`, x / max(||x||, eps) over its group): the RMS norm's rule per
mean square m = ||x||^2 / n, divided by max(m, eps^2 / n) where the clamp binds, its branch linear (no radial part
removed), the output n^-1/2 of the RMS norm's; averaged over the chi^2 law of Gaussian rows. Checked on the executed op,
against closed forms, and on the shipped first step, each against a mutant: the clamp read as eps^2 added under the
root, the RMS norm's scale. A refusal at one op refuses only the parameter uses whose forward input or gradient reads it
(`step_constants.Refusal`)."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import special

from tensor_engine import ADAM, SGD, Graph, derive_for
from tensor_engine.errors import FirstStepRefused
from tensor_engine.primitives import norm as norm_module
from tensor_engine.primitives.norm import Norm
from tensor_engine.step_constants import GAUSSIAN_ROWS, Stat
from tensor_engine.validate import measure_first_step
from tests.step_constants_cases import hashed_seeds, predict, sampling_sds

SEED_BLOCK = 19                     # `hashed_seeds` block of this file
BASE = {"feats": 32, "heads": 4, "head": 8, "d": 32, "out": 16}
BATCH, SEQ, SEEDS = 4, 8, 48
GAIN_BUDGET = 0.05                  # `test_first_step_norm_statistic`'s per-head norm budget
ROWS = 400_000
# (entries, eps) on unit mean-square Gaussian entries: the clamp binds with probability P(chi^2_n < eps^2): 0, 0.14, 0.48
CLAMPS = [(8, 1e-12), (8, 2.0), (3, 1.5)]


def rule(n, eps, kind="l2", clamp=True):
    graph = Graph()
    op = graph.norm(graph.input("x", graph.dim("d", width=1)), "norm", gain=False, kind=kind, eps=eps,
                    clamp=clamp).producer
    stated = []
    sc = SimpleNamespace(ctx=SimpleNamespace(numel=lambda dims: n), state=stated.append)
    return Norm().first_step(op, [Stat(1.0, row=GAUSSIAN_ROWS)], None, sc), stated


def moments(n, eps, **variant):
    """The rule's ms(dx) / ms(u), E y^2 and E y^4 per entry on unit mean-square Gaussian rows."""
    step, stated = rule(n, eps, **variant)
    assert stated == []                         # the chi^2 law is derived, not assumed
    return np.array([step.backward(Stat(1.0))[0].rms ** 2, step.rms ** 2, step.kurt * step.rms ** 4])


def executed(n, eps):
    """Per row: the input gradient's mean square under an independent unit cotangent, y^2 and y^4, of `F.normalize`."""
    generator = torch.Generator().manual_seed(n)
    x = torch.randn(ROWS, n, dtype=torch.float64, generator=generator, requires_grad=True)
    u = torch.randn(ROWS, n, dtype=torch.float64, generator=generator)
    y = F.normalize(x, dim=-1, eps=eps)
    y.backward(u)
    return np.stack([x.grad.square().mean(-1).numpy(), y.detach().square().mean(-1).numpy(),
                     y.detach().pow(4).mean(-1).numpy()])


@pytest.mark.parametrize(("n", "eps"), CLAMPS)
def test_the_rule_matches_the_executed_normalize(n, eps):
    """Backward mean square, output mean square and fourth moment within sampling; the clamp read as eps^2 added under the
    root misses where it binds (by 20-40%), the RMS norm's scale everywhere (by n)."""
    rows = executed(n, eps)
    measured = rows.mean(1)
    # sampling, and rounding where a moment does not vary (y^2 at a clamp that never binds: exactly 1 / n per row)
    margin = sampling_sds(ROWS, 3 * len(CLAMPS)) * rows.std(1) / np.sqrt(ROWS) + 1e-12 * measured
    assert np.all(abs(moments(n, eps) - measured) <= margin)
    added = moments(n, eps * eps, clamp=False)
    assert abs(added - measured)[0] > margin[0] if eps > 1e-6 else np.all(abs(added - measured) <= margin)
    assert np.all(abs(moments(n, eps * eps / n, kind="rms", clamp=False) - measured)[:2] > margin[:2])


@pytest.mark.parametrize(("n", "eps"), [c for c in CLAMPS if c[0] > 2] + [(5, 0.5), (64, 9.0)])
def test_the_chi2_average_matches_its_closed_forms(n, eps):
    """With S = ||x||^2 ~ chi^2_n and a = eps^2 / 2: E y^2 = (n / eps^2 P(n/2 + 1, a) + Q(n/2, a)) / n (P118 (4.11),
    j = 2), and ms(dx) / ms(u) = (1 - 1/n) Q(n/2 - 1, a) / (n - 2) + P(n/2, a) / eps^2 (u = 1 off the clamp's branch)."""
    a = eps * eps / 2
    forward = (n / eps ** 2 * special.gammainc(n / 2 + 1, a) + special.gammaincc(n / 2, a)) / n
    backward = (1 - 1 / n) * special.gammaincc(n / 2 - 1, a) / (n - 2) + special.gammainc(n / 2, a) / eps ** 2
    assert moments(n, eps)[:2] == pytest.approx([backward, forward], rel=1e-8)


def heads(eps):
    """x -> RMSNorm -> W (heads x head) -> F.normalize over each head at ``eps`` -> merged -> readout: Gaussian rows."""
    g = Graph()
    feats, heads_, head, d, out = (g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1),
                                   g.dim("out"))
    q = g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), (heads_, head), "W")
    q = g.norm(q, "head_norm", over=(head,), gain=False, kind="l2", eps=eps, clamp=True)
    g.loss(g.linear(g.reshape(q, (d,), "merge"), out, "readout"))
    return g


def measured_gains(g, optimizer, name):
    derivation = derive_for(g, optimizer, init_independent_of=("depth",))
    return np.array([measure_first_step(g, optimizer, BASE, {}, batch=BATCH, seq=SEQ, seed=s,
                                        derivation=derivation).gain[(name, 0)]
                     for s in hashed_seeds(SEEDS, SEED_BLOCK)])


def beyond(predicted, values, comparisons):
    k = sampling_sds(SEEDS, comparisons)
    return abs(predicted / values.mean() - 1) > GAIN_BUDGET + k * values.std() / np.sqrt(SEEDS) / values.mean()


def clamp_as_added(monkeypatch):
    """Mutant: x / sqrt(||x||^2 + eps^2), the clamp's smooth twin."""
    first_step = Norm.first_step

    def mutant(self, op, xs, y, sc):
        attrs = {k: v for k, v in op.attrs.items() if k != "clamp"}
        return first_step(self, replace(op, attrs={**attrs, "eps": op.attrs["eps"] ** 2}), xs, y, sc)
    monkeypatch.setattr(Norm, "first_step", mutant)


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_clamped_head_norm_predicts_the_gain_of_the_map_before_it(optimizer, monkeypatch):
    """W's first-step gain through `F.normalize` per head, at eps 1e-12 and at an eps whose clamp binds on a quarter of
    the rows (eps^2 = 0.64 E ||q||^2): within budget; the clamp read as eps^2 added misses the binding one."""
    ms = predict(heads(1e-12), optimizer, BASE, {"width": 1.0}, BATCH, SEQ).forward["W"][0].rms ** 2
    binding = heads(float(np.sqrt(0.64 * BASE["head"] * ms)))
    measured = {}
    for g in (heads(1e-12), binding):
        measured[g] = measured_gains(g, optimizer, "W")
        assert not beyond(predict(g, optimizer, BASE, {"width": 1.0}, BATCH, SEQ).params[("W", 0)].gain,
                          measured[g], 3)
    clamp_as_added(monkeypatch)
    assert beyond(predict(binding, optimizer, BASE, {"width": 1.0}, BATCH, SEQ).params[("W", 0)].gain,
                  measured[binding], 3)


def branches(head):
    """x -> RMSNorm, then W_a (heads x head) -> RMSNorm over each head -> merged, plus W_b -> summed -> readout."""
    g = Graph()
    feats, heads_, size, d, out = (g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1),
                                   g.dim("out"))
    x = g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False)
    a = g.reshape(g.norm(g.linear(x, (heads_, size), "W_a"), "head_norm", over=(size,), gain=False), (d,), "merge")
    g.loss(g.linear(g.add(a, g.linear(x, d, "W_b"), "sum"), out, "readout"))
    return g, {**BASE, "head": head, "d": BASE["heads"] * head}


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_refused_backward_refuses_only_the_uses_it_reaches(optimizer, monkeypatch):
    """A head norm over 2 Gaussian entries has E 1/m infinite without eps: W_a's gradient through it is refused, while
    W_b's (beside it) and the readout's (after it, reading only its derived forward law) are derived, exactly as when
    the refusal is lifted; a total over every group refuses rather than leaving W_a out. Over 4 entries W_a is derived;
    a refusal of the norm's forward law, which the logits read, still refuses every use."""
    g, base = branches(2)
    constants = predict(g, optimizer, base, {"width": 1.0}, BATCH, SEQ)
    assert set(constants.refused) == {("W_a", 0)}
    assert "E 1/m infinite without eps" in str(constants.refused[("W_a", 0)])
    with pytest.raises(type(constants.refused[("W_a", 0)]), match="E 1/m infinite without eps"):
        constants.gain()
    g4, base4 = branches(4)
    assert not predict(g4, optimizer, base4, {"width": 1.0}, BATCH, SEQ).refused
    monkeypatch.setattr(norm_module, "inverse_bounded", lambda dof, eps, ms: True)
    lifted = predict(g, optimizer, base, {"width": 1.0}, BATCH, SEQ)
    assert set(lifted.params) == {("W_a", 0), ("W_b", 0), ("readout", 0)} and not lifted.refused
    assert {key: constants.params[key].gain for key in constants.params} == {
        key: lifted.params[key].gain for key in (("W_b", 0), ("readout", 0))}
    first_step = Norm.first_step

    def forward_refused(self, op, xs, y, sc):
        if op.output.name == "head_norm":
            raise FirstStepRefused("a refused forward law")
        return first_step(self, op, xs, y, sc)
    monkeypatch.setattr(Norm, "first_step", forward_refused)
    with pytest.raises(FirstStepRefused, match="a refused forward law"):
        predict(g, optimizer, base, {"width": 1.0}, BATCH, SEQ)
