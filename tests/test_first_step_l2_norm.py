"""`Norm.first_step` of a clamped L2 norm (`F.normalize`, x / max(||x||, eps) over its group): the RMS norm's rule per
mean square m = ||x||^2 / n, divided by max(m, eps^2 / n) where the clamp binds, its branch linear (no radial part
removed), the output n^-1/2 of the RMS norm's; averaged over the chi^2 law of Gaussian rows. Checked on the executed op,
against closed forms, and on the shipped first step, each against a mutant: the clamp read as eps^2 added under the
root, the RMS norm's scale. A refusal at one op refuses only the parameter uses whose forward input or gradient reads it
(`step_constants.Refusal`)."""
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import special

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, parameterize, torch_ops
from tensor_engine.assumptions import DataLaw
from tensor_engine.along import Along
from tensor_engine.errors import FirstStepRefused
from tensor_engine.lost import Projection
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import norm as norm_module
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.norm import FIXED_EPS, NORM_STATISTIC_AT_MEAN, Norm
from tensor_engine.step_constants import (GAUSSIAN_ROWS, NORMALISED_COORDINATES, Refusal, Stat, StepContext,
                                          step_constants)
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of, measure_first_step
from tests.step_constants_cases import hashed_seeds, predict, sampling_sds
from tests.test_first_step_norm_statistic import BASE, BATCH, GAIN_BUDGET, SEQ

SEED_BLOCK = 19                     # `hashed_seeds` block of this file
SEEDS = 48
ROWS = 400_000
# (entries, eps) on unit mean-square Gaussian entries: the clamp binds with probability P(chi^2_n < eps^2): 0, 0.14,
# 0.48
CLAMPS = [(8, 1e-12), (8, 2.0), (3, 1.5)]


def rule(n, eps, kind="l2", clamp=True, x=Stat(1.0, row=GAUSSIAN_ROWS)):
    graph = Graph()
    op = graph.norm(graph.input("x", graph.dim("d", width=1)), "norm", gain=False, kind=kind, eps=eps,
                    clamp=clamp).producer
    sc = StepContext(torch_ops.Context(lambda d: n, lambda d: n, lambda op: 1.0, lambda op: 1.0, lambda op: 1.0,
                                       lambda op: 1, {}), 1, 1, frozenset())
    return Norm().first_step(op, [x], None, sc), sc.stated


def moments(n, eps, **variant):
    """The rule's ms(dx) / ms(u), E y^2 and E y^4 per entry on unit mean-square Gaussian rows."""
    step, stated = rule(n, eps, **variant)
    assert not stated                           # the chi^2 law is derived, not assumed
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
    """Backward mean square, output mean square and fourth moment within sampling; the clamp read as eps^2 added under
    the root misses where it binds (by 20-40%), the RMS norm's scale everywhere (by n)."""
    rows = executed(n, eps)
    measured = rows.mean(1)
    # sampling, and rounding where a moment does not vary (y^2 at a clamp that never binds: exactly 1 / n per row)
    margin = sampling_sds(ROWS, 3 * len(CLAMPS)) * rows.std(1) / np.sqrt(ROWS) + 1e-12 * measured
    assert np.all(abs(moments(n, eps) - measured) <= margin)
    added = moments(n, eps * eps, clamp=False)
    assert abs(added - measured)[0] > margin[0] if eps > 1e-6 else np.all(abs(added - measured) <= margin)
    assert np.all(abs(moments(n, eps * eps / n, kind="rms", clamp=False) - measured)[:2] > margin[:2])


# (kind, entries, eps, clamp): the floor binds on a fair share of the rows in each
RADIAL_CASES = [("l2", 8, 2.0, True), ("l2", 3, 1.5, True), ("rms", 4, 1.0, False), ("layer", 4, 1.0, False),
                ("layer", 6, 0.5, False), ("l2", 5, 0.6, False)]


def radial_moment(n, eps, **variant):
    """The rule's second moment of the input gradient along the (centred) row direction under a unit cotangent, from
    the lost directions its backward carries (`lost.Projection`)."""
    step, _ = rule(n, eps, **variant)
    (dx,) = step.backward(Stat(1.0, along=Along(0.0)))
    one = np.ones((1, 1))
    return Projection(dx.lost, dx.base_ms * dx.along.second(1), one, one).shares().item()


@pytest.mark.parametrize(("kind", "n", "eps", "clamp"), RADIAL_CASES)
def test_the_radial_share_passed_matches_the_executed_norm(kind, n, eps, clamp):
    """Under an isotropic unit cotangent the input gradient's moment along the (centred) row direction, E (dx . x^)^2,
    is the lost directions' (`Stat.lost`), as executed by the shipped op; the clamp read as eps^2 added misses it."""
    generator = torch.Generator().manual_seed(n)
    x = torch.randn(ROWS, n, dtype=torch.float64, generator=generator, requires_grad=True)
    torch_ops.norm(x, (-1,), eps=eps, kind=kind, clamp=clamp).backward(
        torch.randn(ROWS, n, dtype=torch.float64, generator=generator))
    rows = x.detach() - x.detach().mean(-1, keepdim=True) if kind == "layer" else x.detach()
    along = (x.grad * F.normalize(rows, dim=-1)).sum(-1).square().numpy()
    margin = sampling_sds(ROWS, 2 * len(RADIAL_CASES)) * along.std() / np.sqrt(ROWS)
    assert abs(radial_moment(n, eps, kind=kind, clamp=clamp) - along.mean()) <= margin
    if clamp:
        assert abs(radial_moment(n, eps * eps, kind=kind, clamp=False) - along.mean()) > margin


@pytest.mark.parametrize(("n", "eps"), [c for c in CLAMPS if c[0] > 2] + [(5, 0.5), (64, 9.0)])
def test_the_chi2_average_matches_its_closed_forms(n, eps):
    """With S = ||x||^2 ~ chi^2_n and a = eps^2 / 2: E y^2 = (n / eps^2 P(n/2 + 1, a) + Q(n/2, a)) / n (P118 (4.11),
    j = 2), and ms(dx) / ms(u) = (1 - 1/n) Q(n/2 - 1, a) / (n - 2) + P(n/2, a) / eps^2 (u = 1 off the clamp's
    branch)."""
    a = eps * eps / 2
    forward = (n / eps ** 2 * special.gammainc(n / 2 + 1, a) + special.gammaincc(n / 2, a)) / n
    backward = (1 - 1 / n) * special.gammaincc(n / 2 - 1, a) / (n - 2) + special.gammainc(n / 2, a) / eps ** 2
    assert moments(n, eps)[:2] == pytest.approx([backward, forward], rel=1e-8)


def clamped_heads(eps):
    """x -> RMSNorm -> W (heads x head) -> F.normalize over each head at ``eps`` -> merged -> readout: Gaussian rows."""
    g = Graph()
    feats, heads_, head, d, out = (g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1),
                                   g.dim("out"))
    q = g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), (heads_, head), "W")
    q = g.norm(q, "head_norm", over=(head,), gain=False, kind="l2", eps=eps, clamp=True)
    g.loss(g.linear(g.reshape(q, (d,), "merge"), out, "readout"), CROSS_ENTROPY)
    return g


def measured_gains(g, optimizer, name, batch=BATCH, seq=SEQ):
    derivation = derive_for(g, optimizer, init_independent_of=("depth",))
    return np.array([measure_first_step(g, optimizer, BASE, {}, batch=batch, seq=seq, seed=s,
                                        derivation=derivation).gain[(name, 0)]
                     for s in hashed_seeds(SEEDS, SEED_BLOCK)])


def beyond(predicted, values, comparisons):
    k = sampling_sds(len(values), comparisons)
    return abs(predicted / values.mean() - 1) > GAIN_BUDGET + k * values.std() / np.sqrt(len(values)) / values.mean()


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
    ms = predict(clamped_heads(1e-12), optimizer, BASE, {"width": 1.0}, BATCH, SEQ).forward["W"][0].rms ** 2
    binding = clamped_heads(float(np.sqrt(0.64 * BASE["head"] * ms)))
    measured = {}
    for g in (clamped_heads(1e-12), binding):
        measured[g] = measured_gains(g, optimizer, "W")
        assert not beyond(predict(g, optimizer, BASE, {"width": 1.0}, BATCH, SEQ).params[("W", 0)].gain,
                          measured[g], 3)
    clamp_as_added(monkeypatch)
    assert beyond(predict(binding, optimizer, BASE, {"width": 1.0}, BATCH, SEQ).params[("W", 0)].gain,
                  measured[binding], 3)


def gained_clamp(eps):
    """x -> RMSNorm -> W -> a gain G -> a gained `F.normalize` over d at ``eps`` -> readout: Gaussian rows reach the
    clamp, whose population pullback G's population mean reads."""
    g = Graph()
    feats, d, out = g.dim("feats"), g.dim("d", width=1), g.dim("out")
    q = g.gain(g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), d, "W"), "G", dims=(d,))
    g.loss(g.linear(g.norm(q, "out_norm", kind="l2", eps=eps, clamp=True), out, "readout"), CROSS_ENTROPY)
    return g


def test_a_binding_clamps_population_pullback_averages_its_branch_over_the_chi2_law(monkeypatch):
    """The clamp at eps^2 = 0.95 E ||q||^2 binds on 45% of the rows (P(chi^2_32 < 30.4)): the population pullback
    d E y^2 / d E m = E[m 1{m <= floor}] / (floor E m) (`_energy_pullback`) gives G's population mean, within budget of
    the executed step at 64 x 32 under Adam; read at E m (above the floor: 0) G's gain misses."""
    batch, seq = 64, 32
    ms = predict(gained_clamp(1e-12), ADAM, BASE, {"width": 1.0}, batch, seq).forward["G"][0].rms ** 2
    g = gained_clamp(float(np.sqrt(0.95 * BASE["d"] * ms)))
    measured = measured_gains(g, ADAM, "G", batch, seq)
    assert not beyond(predict(g, ADAM, BASE, {"width": 1.0}, batch, seq).params[("G", 0)].gain, measured, 2)
    pullback = norm_module._energy_pullback
    monkeypatch.setattr(norm_module, "_energy_pullback", lambda op, ctx, ms, dof, *rest: pullback(op, ctx, ms, None,
                                                                                                  *rest))
    assert beyond(predict(g, ADAM, BASE, {"width": 1.0}, batch, seq).params[("G", 0)].gain, measured, 2)


def branches(head):
    """x -> RMSNorm, then W_a (heads x head) -> RMSNorm over each head -> merged, beside W_b -> concatenated ->
    readout (a concatenation keeps each part's law, which a sum with the norm's coordinates would read as Gaussian)."""
    g = Graph()
    feats, heads_, size, d, out = (g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1),
                                   g.dim("out"))
    both = g.dim("both", width=1)
    x = g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False)
    a = g.reshape(g.norm(g.linear(x, (heads_, size), "W_a"), "head_norm", over=(size,), gain=False), (d,), "merge")
    g.loss(g.linear(g.concat([a, g.linear(x, d, "W_b")], (both,), "joined"), out, "readout"), CROSS_ENTROPY)
    d_size = BASE["heads"] * head
    return g, {**BASE, "head": head, "d": d_size, "both": 2 * d_size}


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


def refusing_backward(monkeypatch, name, when):
    """Mutant: the ``name`` norms' rules whose creation index (forward order) and output gradient satisfy ``when``
    refuse their backward."""
    first_step, made = Norm.first_step, []

    def mutant(self, op, xs, y, sc):
        step = first_step(self, op, xs, y, sc)
        if op.output.name != name:
            return step
        index = len(made)
        made.append(index)

        def backward(g):
            if when(index, g):
                raise FirstStepRefused("a refused backward")
            return step.backward(g)
        return replace(step, backward=backward)
    monkeypatch.setattr(Norm, "first_step", mutant)


def _zipf(classes):
    """Targets Zipf-distributed over ``classes`` (p_i proportional to 1 / i)."""
    weights = [1 / (i + 1) for i in range(classes)]
    return DataLaw(targets=tuple(w / math.fsum(weights) for w in weights))


def test_a_backward_refused_on_the_iid_seed_alone_refuses_its_uses(monkeypatch):
    """Under skewed targets the uses' Gram matrix comes from a second sweep of an i.i.d. loss gradient (rho 0): a
    backward refusing only there refuses W_a as well."""
    g, base = branches(4)
    refusing_backward(monkeypatch, "head_norm", lambda index, g: g.rho == 0)
    constants = predict(g, ADAM, base, {"width": 1.0}, BATCH, SEQ, data=_zipf(base["out"]))
    assert set(constants.refused) == {("W_a", 0)} and set(constants.params) == {("W_b", 0), ("readout", 0)}


def stacked():
    """A residual stream of two blocks, each RMSNorm -> W -> back into the stream, then a readout."""
    g = Graph()
    feats, d, out = g.dim("feats"), g.dim("d", width=1), g.dim("out")
    h = g.stream(g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), d, "embed"), "stream",
                 depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.norm(h, "block_norm", gain=False), d, "W"), "res")
    g.loss(g.linear(g.norm(h, "out_norm", gain=False), out, "readout"), CROSS_ENTROPY)
    return g


def test_per_instance_statistics_keep_their_refused_instances(monkeypatch):
    """The second layer's norm refuses its backward: every per-layer list keeps one entry per layer (in the backward,
    the refused stream gradient's `Refusal`), and only the uses before it are refused."""
    g = stacked()
    refusing_backward(monkeypatch, "block_norm", lambda index, g: index == 1)
    derivation = derive_for(g, ADAM)
    base = {"feats": 32, "d": 32, "out": 16}
    model = GraphModel(g, derivation, parameterize(derivation, ADAM),
                       Shape(base, _ratios_of({"width": 1.0, "depth": 1.0}), {"stream": 2}))
    constants = step_constants(model, ADAM, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)
    assert set(constants.refused) == {("W", 0), ("embed", 0)}
    assert set(constants.params) == {("W", 1), ("readout", 0)}
    for name in ("block_norm", "W", "res"):
        assert len(constants.forward[name]) == len(constants.backward[name]) == 2, name
    assert [isinstance(v, Refusal) for v in constants.backward["W"]] == [False, True]


def cut_branch():
    """x -> RMSNorm -> W (heads x head); a head norm of its stopped copy beside it, concatenated -> readout."""
    g = Graph()
    feats, heads_, size, d, out = (g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1),
                                   g.dim("out"))
    both = g.dim("both", width=1)
    q = g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), (heads_, size), "W")
    normed = g.reshape(g.norm(g.stop_gradient(q, "cut"), "head_norm", over=(size,), gain=False), (d,), "merge")
    g.loss(g.linear(g.concat([normed, g.reshape(q, (d,), "flat")], (both,), "joined"), out, "readout"), CROSS_ENTROPY)
    return g, {**BASE, "both": 2 * BASE["d"]}


def test_a_refusal_does_not_pass_an_op_that_sends_no_gradient(monkeypatch):
    """The head norm refuses its backward; the stop_gradient before it sends W a zero gradient, not the refusal: W
    (through its other reader) and the readout are derived."""
    g, base = cut_branch()
    refusing_backward(monkeypatch, "head_norm", lambda index, g: True)
    constants = predict(g, ADAM, base, {"width": 1.0}, BATCH, SEQ)
    assert isinstance(constants.backward["cut"][0], Refusal) and not constants.refused
    assert set(constants.params) == {("W", 0), ("readout", 0)}


@pytest.mark.parametrize("n", [1, 8])
def test_a_norm_output_statistic_is_fixed_where_its_executed_spread_is_negligible(n):
    """RMSNorm at eps 1e-6 over Gaussian rows: t = m / (m + eps) varies by E (1 - t)^2 ~ (eps / ms)^(1/2) over one entry
    (not settled: no row law), ~1e-12 over eight (settled), as executed."""
    step, _ = rule(n, 1e-6, kind="rms", clamp=False)
    x = torch.randn(ROWS, n, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    m = x.square().mean(-1)
    spread = (1e-6 / (m + 1e-6)).square().mean().item()
    assert (step.row is not None) == (spread <= FIXED_EPS ** 2) == (n == 8)


def test_an_eps_near_the_mean_square_averages_the_output_over_the_chi2_law():
    """RMSNorm over 4 Gaussian entries at eps = E m: E y^2 = E m / (m + eps) and E y^4 as executed; the at-mean
    reading ms / (ms + eps) = 1/2 misses."""
    n, eps = 4, 1.0
    step, _ = rule(n, eps, kind="rms", clamp=False)
    x = torch.randn(ROWS, n, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    y = F.rms_norm(x, (n,), eps=eps)
    rows = np.stack([y.square().mean(-1).numpy(), y.pow(4).mean(-1).numpy()])
    margin = sampling_sds(ROWS, 3) * rows.std(1) / np.sqrt(ROWS)
    assert np.all(abs(np.array([step.rms ** 2, step.kurt * step.rms ** 4]) - rows.mean(1)) <= margin)
    assert abs(0.5 - rows[0].mean()) > margin[0]


@pytest.mark.parametrize(("graph", "base", "name"), [(clamped_heads(1e-12), BASE, "head_norm"),
                                                      (*branches(8), "joined")], ids=["norm", "concat"])
def test_an_executed_output_scale_scales_a_rules_own_rms(graph, base, name):
    """`StepRule.rms` (a norm's output RMS over the chi^2 law, a feature concatenation's size-weighted one) times an
    executed output scale of 2."""
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM), Shape(base, _ratios_of({"width": 1.0}), {}))
    original = step_constants(model, ADAM, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)
    model.op_scale[(graph.tensors[name].producer, 0)] = 2.0
    scaled = step_constants(model, ADAM, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)
    assert scaled.forward[name][0].rms == pytest.approx(2 * original.forward[name][0].rms, rel=1e-12)


def test_a_clamp_within_reach_of_an_underived_statistic_is_refused():
    """Non-Gaussian rows over a growing group read at their mean: a clamp at E m (the Jacobian's jump inside the
    statistic's spread) is refused; at eps 1e-12 the reading is stated, and the row probes, no derived rows, keep only
    their removed mean square (`Lost.opaque`)."""
    rows = Stat(1.0, kurt=2.0)
    with pytest.raises(UnsupportedFirstStepError, match="its clamp at 1 .*within a factor 1/FIXED_EPS"):
        rule(64, 8.0, x=rows)
    step, stated = rule(64, 1e-12, x=rows)
    (gradient,) = step.backward(Stat(1.0))
    assert list(stated) == [NORM_STATISTIC_AT_MEAN]
    assert gradient.lost.opaque and gradient.lost_reason == "the normalisation's row Gram is underived"


def tanh_heads(eps):
    """`clamped_heads` with a tanh before the head norm: rows neither Gaussian nor of a fixed statistic."""
    g = Graph()
    feats, heads_, head, d, out = (g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1),
                                   g.dim("out"))
    q = g.act(g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), (heads_, head), "W"),
              "tanh", "before")
    q = g.norm(q, "head_norm", over=(head,), gain=False, kind="l2", eps=eps, clamp=True)
    g.loss(g.linear(g.reshape(q, (d,), "merge"), out, "readout"), CROSS_ENTROPY)
    return g


def test_an_at_mean_clamp_at_the_statistic_is_refused():
    """tanh rows read at the mean (`NORM_STATISTIC_AT_MEAN`): with the clamp at E m the kink of max(m, eps^2 / n) leaves
    an O(n^-1/2) gap the at-mean reading misses (the readout's SGD gain was 11% high at head 8), refused; at eps 1e-12
    (binding at no use) the readout is within budget."""
    ms = predict(tanh_heads(1e-12), SGD, BASE, {"width": 1.0}, BATCH, SEQ).forward["before"][0].rms ** 2
    with pytest.raises(UnsupportedFirstStepError, match=r"head_norm: its clamp at .* within a factor 1/FIXED_EPS"):
        predict(tanh_heads(float(np.sqrt(BASE["head"] * ms))), SGD, BASE, {"width": 1.0}, BATCH, SEQ)
    g = tanh_heads(1e-12)
    assert not beyond(predict(g, SGD, BASE, {"width": 1.0}, BATCH, SEQ).params[("readout", 0)].gain,
                      measured_gains(g, SGD, "readout"), 1)


def qk_normalised(head_grows):
    """Attention whose q and k are clamped-L2-normalised over each head (`F.normalize`, GDN's form), scores q . k."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    heads_, head = (g.dim("heads"), g.dim("head", width=1)) if head_grows else (g.dim("heads", width=1), g.dim("head"))
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "x_norm", gain=False)
    q, k = (g.norm(g.linear(x, (heads_, head), f"W_{c}"), f"{c}_norm", over=(head,), gain=False, kind="l2", clamp=True)
            for c in "qk")
    scores = g.contract(q, k, over=head, name="scores", scale=Mono.of(width=-1) if head_grows else Mono())
    o = g.attend(g.softmax(scores, "probs"), g.linear(x, (heads_, head), "W_v"), "attn")
    g.loss(g.linear(g.reshape(o, (d,), "merge"), vocab, "readout"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_scores_of_normalised_q_k_are_stated(optimizer):
    """q . k over a head of 8 normalised coordinates (fixed, GDN's form) or a growing one is not Gaussian: the scores'
    rule reads it as Gaussian and states so (`NORMALISED_COORDINATES`); every use is derived."""
    base = {"vocab": 64, "d": 32, "heads": 4, "head": 8}
    for head_grows in (False, True):
        constants = predict(qk_normalised(head_grows), optimizer, base, {"width": 1.0}, 2, 4)
        assert NORMALISED_COORDINATES in constants.stated and not constants.refused
        assert set(constants.params) == {(n, 0) for n in ("embed", "W_q", "W_k", "W_v", "readout")}
