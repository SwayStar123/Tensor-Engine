"""`tp.kernel`: the exact first-order gain a_h against `tp.kappa`'s particle estimator of the same quantity at the same
replica draws (paired per replica, and unpaired against its mean), a negative control showing the check fires, and the
kernel's refusals."""
import math
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, LION, MUON, SGD, Graph
from tensor_engine.assumptions import ATOM_READING_BOUND, IN_BATCH_SCORES
from tensor_engine.exponents import Mono
from tensor_engine.graph import Count, Reduction
from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine.tp import kappa
from tensor_engine.tp.kernel import ExactGain, first_order_gains, row_kernels
from tensor_engine.tp.law import Law, Recursion
from tensor_engine.tp.program import LimitModel

from .test_tp_kappa import MLP_BASE, PROBE, Z, _model, mlp
from .tp_models import mlp_zero_readout

REPLICAS = 16
VIRTUAL = 32        # the particle estimate is read at 2 VIRTUAL, its O(1/V) bias from VIRTUAL to 2 VIRTUAL


def linear_mlp() -> Graph:
    """`mlp` without its activations: every gradient factor is Gaussian or deterministic (Adam's first step exact)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    g.loss(g.linear(g.linear(g.linear(g.input("x", d_in), n, "W_in"), n, "W_h"), d_out, "W_out"))
    return g


def normed() -> Graph:
    """An embedding through an RMSNorm with its gain, a biased tanh branch gated by a sigmoid one, a residual add."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.norm(g.linear(g.input("x", d_in), n, "W_in"), "ln")
    a = g.act(g.bias(g.linear(h, n, "W_a"), "b_a"), "tanh", name="a")
    b = g.act(g.linear(h, n, "W_b"), "sigmoid", name="b")
    g.loss(g.linear(g.add(g.mul(a, b, name="m"), h, name="s"), d_out, "W_out"))
    return g


CASES = {"tanh-sgd": (mlp, SGD), "linear-adam": (linear_mlp, ADAM), "normed-sgd": (normed, SGD)}
# groups the particle estimator refuses where the kernel bounds them: Adam's derived eps sits at the gradient's order,
# so W_in's one-hot columns are sign atoms that may move a (one token at 8 rows labelled with every class); the kernel
# reads them at their leading value with their bound in its error (`ATOM_READING_BOUND`)
BOUNDED = {"linear-adam": {"W_in"}}


def _particles(model, optimizer, group: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Per replica, `kappa.first_steps`' Richardson-extrapolated a (its `FirstStep.a` is their mean) at VIRTUAL and
    2 VIRTUAL: its runs (`kappa._run`) at the same seeds and batches, the step piloted on the first replica."""
    rules = {name: rule if name == group else replace(rule, lr=None) for name, rule in model.rules.items()}
    out, step = [], None
    for v in (VIRTUAL, 2 * VIRTUAL):
        runs = []
        for r in range(REPLICAS):
            gen = torch.Generator().manual_seed(r)
            batches = [kappa.probe(model.graph, model.shape.base, PROBE["batch"], PROBE["seq_len"], PROBE["data"], gen)
                       for _ in range(2)]
            runs.append(kappa._run(model, group, rules, optimizer, PROBE["betas"], v, 2 * VIRTUAL, r, PROBE["data"],
                                   batches, step, {}))
            step = runs[0].step
        x = torch.tensor([run.row for run in runs], dtype=torch.float64)
        out.append((4 * x[:, 2] - x[:, 0]) / 3)
    return out[0], out[1]


@lru_cache(maxsize=None)
def _case(name: str) -> tuple:
    build, optimizer = CASES[name]
    model = _model(build(), optimizer, MLP_BASE)
    exact = first_order_gains(model, optimizer, **PROBE, replicas=REPLICAS)
    return exact, {h: _particles(model, optimizer, h) for h in exact if h not in BOUNDED.get(name, ())}


def _paired_miss(exact: ExactGain, at_v: torch.Tensor, at_2v: torch.Tensor) -> float:
    """How far the mean paired difference (particle at 2V minus exact, per replica) lies beyond Z standard errors plus
    the particle bias |a_V - a_2V| (`KAPPA_PARTICLE_BIAS`) and the exact value's error bound (> 0: outside)."""
    d = at_2v - torch.tensor(exact.per_replica, dtype=torch.float64)
    band = Z * d.std().item() / math.sqrt(len(d)) + abs((at_v - at_2v).mean().item()) + exact.error
    return abs(d.mean().item()) - band


@pytest.mark.parametrize("name", [n if n != "normed-sgd" else pytest.param(n, marks=pytest.mark.slow) for n in CASES])
def test_the_exact_gain_matches_the_particle_estimate(name):
    """Every group's exact a against kappa's particle a: paired per replica within Z standard errors plus the particle
    bias, and unpaired within Z of the particle mean's standard error (`FirstStep.a`, `FirstStep.a_se`)."""
    exact, particles = _case(name)
    for h, found in exact.items():
        if h in BOUNDED.get(name, ()):
            assert isinstance(found, ExactGain) and ATOM_READING_BOUND in found.stated, (h, found)
            continue
        assert isinstance(found, ExactGain), (h, found)
        at_v, at_2v = particles[h]
        assert _paired_miss(found, at_v, at_2v) <= 0, (h, found.a, at_2v.mean().item())
        assert abs(found.a - at_2v.mean().item()) <= Z * at_2v.std().item() / math.sqrt(REPLICAS), h


@pytest.mark.parametrize("name", ["tanh-sgd", "linear-adam"])
def test_the_paired_check_fires_on_a_twenty_percent_lr_error(name):
    """Each group's exact a at 1.2 times its lr (a is linear in it: SGD's step and Adam's first step are) falls outside
    the paired band."""
    exact, particles = _case(name)
    for h, (at_v, at_2v) in particles.items():
        wrong = replace(exact[h], a=1.2 * exact[h].a, per_replica=tuple(1.2 * a for a in exact[h].per_replica))
        assert _paired_miss(wrong, at_v, at_2v) > 0, h


def _refusals(graph: Graph, optimizer) -> dict:
    found = first_order_gains(_model(graph, optimizer, MLP_BASE), optimizer, **PROBE, replicas=1)
    assert all(not isinstance(v, ExactGain) for v in found.values()), found
    return {h: v.reason for h, v in found.items()}


def _two_tanh() -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="a"), "tanh", name="b")
    g.loss(g.linear(h, d_out, "W_out"))
    return g


def _fixed_axis_norm() -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="a")
    g.loss(g.norm(g.linear(h, d_out, "W_out"), "ln_f"))
    return g


def _fixed_axis_normalize() -> Graph:
    """F.normalize over a fixed axis: under SGD with coincident rows its tangent goes like |q|^-2, uniformly integrable
    only for d > 4 + 2 delta (`TANGENT_UNIFORM_INTEGRABILITY`), so the kernel must keep refusing it."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="a")
    g.loss(g.norm(g.linear(h, d_out, "W_out"), "qn", gain=False, kind="l2", clamp=True))
    return g


def _tied_readout() -> Graph:
    """The readout's weight R also read upstream of its input (through a fixed bottleneck fed back into the width)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h0 = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h0")
    h1 = g.add(g.act(g.linear(g.linear(h0, d_out, "R"), n, "W_z"), "tanh", name="h1"), h0, name="s")
    g.loss(g.linear(h1, d_out, "R2", shared="R"))
    return g


@pytest.mark.parametrize("graph, optimizer, reason", [
    (mlp, ADAM, "over a non-Gaussian law of dimension 64"),
    (_two_tanh, SGD, "act b@0: its input is not a centred Gaussian"),
    (mlp_zero_readout, SGD, "activation relu declares no analytic strip"),
    (_fixed_axis_norm, SGD, "norm ln_f@0: a normaliser over ['out'], not one growing axis: over a fixed axis"),
    (_fixed_axis_normalize, SGD, "norm qn@0: a normaliser over ['out'], not one growing axis: over a fixed axis"),
    (_tied_readout, SGD, "R2@0: a readout whose input may depend on its weight (tied"),
    (mlp, MUON, "an orthogonalised first step is not entrywise"),
], ids=["adam-non-gaussian", "act-non-gaussian", "kinked-act", "fixed-axis-norm", "fixed-axis-normalize",
        "tied-readout", "muon"])
def test_what_the_kernel_does_not_derive_is_refused_with_its_reason(graph, optimizer, reason):
    for h, why in _refusals(graph(), optimizer).items():
        assert reason in why, (h, why)


def _batch_norm(coupled: bool) -> Graph:
    """The tanh MLP's hidden layer through a gainless RMSNorm whose statistic is over the batch (``coupled``) or per
    example."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h")
    over = Reduction.of(g, (Count(Mono.of(batch=1), "batch"),), "bn", ((0,), 3)) if coupled else None
    g.loss(g.linear(g.norm(h, "bn", gain=False, over=over), d_out, "W_out"))
    return g


@pytest.mark.parametrize("coupled", [True, False])
def test_an_op_coupling_the_batchs_examples_refuses_the_kernel(coupled):
    """A statistic over the batch makes each element's rows read the others': the exact a and the row kernel are
    refused for every group, naming the op; the per-example norm (control) is not refused for it."""
    model = _model(_batch_norm(coupled), SGD, MLP_BASE)
    for found in (first_order_gains(model, SGD, **PROBE, replicas=1), row_kernels(model, SGD, **PROBE, replicas=1)):
        assert found and all(("bn couple the batch's examples" in getattr(v, "reason", "")) == coupled
                             for v in found.values()), found


def test_in_batch_scores_refuse_the_kernel():
    """The frontend's in-batch scores (`IN_BATCH_SCORES`) fold the batch into one sequence's positions without a
    `Reduction`: the exact a and the row kernel are refused for every group (the per-example graph above is the
    control)."""
    g = _batch_norm(False)
    g.stated.append(IN_BATCH_SCORES)
    model = _model(g, SGD, MLP_BASE)
    for found in (first_order_gains(model, SGD, **PROBE, replicas=1), row_kernels(model, SGD, **PROBE, replicas=1)):
        assert found and all("in-batch scores" in getattr(v, "reason", "") for v in found.values()), found


def _zero_into_norm() -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h")
    g.loss(g.linear(g.norm(g.linear(h, n, "Z", zero_init=True), "ln"), d_out, "W_out"))
    return g


def test_a_norm_of_an_exactly_zero_input_refuses_the_steps_moving_it():
    """R1: the steps reaching the norm's input are refused for its zero statistic; its gain, whose gradient g y is
    formed apart from the input's, and the readout reading its zero output do not move the logits."""
    found = _refusals(_zero_into_norm(), SGD)
    for h in ("W_in", "Z"):
        assert "ln@0: its mean square is zero at init (its input is exactly zero)" in found[h], found[h]
    for h in ("ln", "W_out"):
        assert "does not move the logits at leading order" in found[h], found[h]


def test_a_split_carries_independent_copies_of_the_law():
    """`Recursion.split` (a growing axis reshaped into a growing and a fixed one): each copy has the original's pair law,
    distinct copies are independent (their pair moment the product of the means: sigmoid's are not zero)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    m, copy = g.dim("split", width=1), g.dim("copy")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "sigmoid", name="h")
    g.loss(g.linear(g.reshape(g.reshape(h, (m, copy), "split"), (n,), "merge"), d_out, "W_out"))
    model = _model(g, SGD, {**MLP_BASE, "split": 2, "copy": 8})
    limit = LimitModel(model.graph, model.derivation, model.rules, SGD, dict(model.shape.base), {},
                       dict(model.shape.ratios), base_lr=1.0, base_eps=DEFAULT_EPS, virtual=1)
    tokens, _, _ = kappa.probe(model.graph, model.shape.base, 2, 2, PROBE["data"], torch.Generator().manual_seed(0))
    kernel = Recursion(limit, *tokens.shape)
    x = next(t for t in limit.graph.tensors.values() if t.producer is None)
    kernel.forward({x.name: Law.constant(torch.nn.functional.one_hot(tokens, MLP_BASE["in"]).double().numpy(),
                                         limit.act_axes(x))})
    h = kernel.values[("h", 0)]
    split = kernel.split(h, limit.act_axes(limit.graph.tensors["split"]), 8)
    pair = kernel.expect(split, split).v.reshape(*split.sizes, *split.sizes)
    same = kernel.expect(h, h).v.reshape(*h.sizes, *h.sizes)
    mean = kernel.expect(h, h.ones(), diagonal=True).v.reshape(h.sizes)
    for k in range(8):
        assert np.allclose(pair[..., k, :, :, k], same, rtol=0, atol=1e-12)
        assert np.allclose(pair[..., k, :, :, (k + 1) % 8], np.multiply.outer(mean, mean), rtol=0, atol=1e-12)


def _eps_norm(eps: float) -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.norm(g.linear(g.input("x", d_in), n, "W_in"), "ln", gain=False, eps=eps)
    g.loss(g.linear(h, d_out, "W_out"))
    return g


def test_eps_of_the_statistics_order_stays_in_the_exact_gain():
    """An RMSNorm with eps 2 (r^0, like its mean square, which it exceeds on some rows): the readout's exact a reads
    x / sqrt(ms + eps) and matches the particle estimate, not x / sqrt(eps); W_in's, through its exact backward
    (which the particles refuse), matches the executed first step at width 1024 on the same seeds."""
    model = _model(_eps_norm(2.0), SGD, MLP_BASE)
    found = first_order_gains(model, SGD, **PROBE, replicas=REPLICAS)
    assert all(isinstance(v, ExactGain) for v in found.values()), found
    at_v, at_2v = _particles(model, SGD, "W_out")
    assert _paired_miss(found["W_out"], at_v, at_2v) <= 0, (found["W_out"].a, at_2v.mean().item())
    wide = _model(_eps_norm(2.0), SGD, MLP_BASE, 1024 / MLP_BASE["hidden"])
    executed = kappa.executed(wide, SGD, "W_in", **PROBE, seeds=range(REPLICAS))
    assert abs(found["W_in"].a - executed.a) <= Z * executed.a_se + found["W_in"].error, (found["W_in"].a, executed)


def _shared_hidden(detached: bool) -> Graph:
    """W_h used twice; its second use's parameter ``detached`` (no gradient flows into W_h from it)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h0 = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h0")
    h2 = g.linear(g.act(g.linear(h0, n, "W_h"), "tanh", name="h1"), n, "W_h2", shared="W_h")
    if detached:
        h2.producer.attrs["parameter_detached"] = True
    g.loss(g.linear(g.act(h2, "tanh", name="h3"), d_out, "W_out"))
    return g


def test_a_detached_use_refuses_its_parameters_group():
    """Its step moves the detached use, which the recorded gradient omits: W_h is refused, the others are exact; the
    same graph without the detach gives W_h an exact a."""
    found = first_order_gains(_model(_shared_hidden(True), SGD, MLP_BASE), SGD, **PROBE, replicas=1)
    assert "W_h2@0: a detached use of W_h" in found["W_h"].reason, found["W_h"]
    assert all(isinstance(found[h], ExactGain) for h in ("W_in", "W_out")), found
    attached = first_order_gains(_model(_shared_hidden(False), SGD, MLP_BASE), SGD, **PROBE, replicas=1)
    assert isinstance(attached["W_h"], ExactGain), attached["W_h"]


def _mlp_growing(power) -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=power), g.dim("out")
    g.loss(g.linear(g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h"), d_out, "W_out"))
    return g


@pytest.mark.parametrize("graph, optimizer, reason", [
    (mlp, LION, "limit of transform Elementwise(power=1, damped=False"),
    (lambda: _mlp_growing(2), SGD, "dim hidden grows like width^2; only fixed or linear dims are supported"),
], ids=["lion", "width-squared"])
def test_what_the_limit_has_no_rule_for_is_undetermined_with_its_reason(graph, optimizer, reason):
    """No limit rule (an optimizer without one, a dim growing other than linearly): every group Undetermined with the
    reason, nothing raised; the same graph under SGD at linear growth is exact."""
    for h, why in _refusals(graph(), optimizer).items():
        assert why.startswith("the limit has no rule for this model: ") and reason in why, (h, why)
    control = first_order_gains(_model(_mlp_growing(1), SGD, MLP_BASE), SGD, **PROBE, replicas=1)
    assert all(isinstance(v, ExactGain) for v in control.values()), control


def _fixed_into_hidden(upstream: str) -> Graph:
    """A fixed tensor read by W_in, made from the input by ``upstream``: "add" (x + x) or "bias" (x + b, b on the input
    axis)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    x = g.input("x", d_in)
    x = g.add(x, x, name="xx") if upstream == "add" else g.bias(x, "b")
    g.loss(g.linear(g.act(g.linear(x, n, "W_in"), "tanh", name="h"), d_out, "W_out"))
    return g


def test_a_refused_input_gradient_refuses_only_what_is_upstream_of_it():
    """W_in's gradient into its fixed input is refused (its Z-dot is not derived): W_in's own gradient 2x (x) g is
    exact and matches the particle estimate; a bias upstream of that input, which reads the refused gradient, is
    refused with its reason."""
    model = _model(_fixed_into_hidden("add"), SGD, MLP_BASE)
    found = first_order_gains(model, SGD, **PROBE, replicas=REPLICAS)
    assert all(isinstance(v, ExactGain) for v in found.values()), found
    at_v, at_2v = _particles(model, SGD, "W_in")
    assert _paired_miss(found["W_in"], at_v, at_2v) <= 0, (found["W_in"].a, at_2v.mean().item())
    upstream = first_order_gains(_model(_fixed_into_hidden("bias"), SGD, MLP_BASE), SGD, **PROBE, replicas=1)
    assert "W_in@0: a gradient into a fixed tensor through a Gaussian matrix" in upstream["b"].reason, upstream["b"]
    assert all(isinstance(upstream[h], ExactGain) for h in ("W_in", "W_out")), upstream
