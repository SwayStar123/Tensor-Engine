"""Gradient attainment by dominance (`solve.gradient_attainment`): a gradient is attained only where its attained
part (`solve.gradient_parts`) dominates the rest on the whole cone, not wherever an attained path reaches it."""
from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, rules
from tensor_engine.calculus import Sphere
from tensor_engine.assumptions import (Assumptions, GradientScale, attained_part_uncancelled,
                                       one_sided_gradient_coefficients)
from tensor_engine.bounds import UPPER, bounds
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo import models
from tensor_engine.solve import gradient_attainment, gradient_parts, unattained_gradients
from tests.test_regimes import _cut_input_1_of_mul


def _gated(deep: bool = False) -> Graph:
    """b = W_b x reaches the loss through prod = a * b, the mul's cut input 1, and gated = b * s, its attained input 0;
    ``deep``: b reads h = W_h x, whose gradient comes through W_b alone."""
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.input("x", fixed)
    a, s = g.linear(x, width, "W_a"), g.linear(x, width, "W_s")
    b = g.linear(g.linear(x, width, "W_h"), width, "W_b") if deep else g.linear(x, width, "W_b")
    g.loss(g.linear(g.add(g.mul(a, b, "prod"), g.mul(b, s, "gated"), "sum"), fixed, "W_out"))
    return g


def _structural(d):
    return unattained_gradients(d.graph, d.assumptions, {n for n, p in d.graph.params.items() if p.zero_init})


def _at_init(small: str | None, deep: bool = False):
    return derive_for(_gated(deep), ADAM, Assumptions(gradient_scale=GradientScale.INIT),
                      init={} if small is None else {small: Mono.of(width=-1)})


@pytest.mark.parametrize("small", ["W_s", None, "W_a"])
def test_a_gradient_is_attained_only_where_its_attained_part_dominates(monkeypatch, small):
    """W_b's attained part exceeds its rest by the gates' forward ratio s / a (read at init). The structural pre-pass
    reads W_b attained throughout. W_s small: the cut path dominates, so W_b is weak (before: attained) and its eps and
    update are stated one-sided; equal gates: a tie, stated not cancelled; W_a small: attained, stated nowhere."""
    _cut_input_1_of_mul(monkeypatch)
    d = _at_init(small)
    assert _structural(d)[0] == {"W_s"}
    gate = d.forward["W_s"] - d.forward["W_a"]     # the gates s and a are the linears' outputs
    attained, rest = gradient_parts(d)["param", "W_b"]
    assert attained - rest == gate and d.params["W_b"].grad == attained.max(rest)
    assert gradient_parts(d)["param", "W_s"] == (None, d.params["W_s"].grad)
    weak, tied = gradient_attainment(d)
    kind = "weak" if not ONE.le(gate) else "tied" if gate == ONE else "attained"
    assert kind == {"W_s": "weak", None: "tied", "W_a": "attained"}[small]
    assert (("param", "W_b") in weak, ("param", "W_b") in tied) == (kind == "weak", kind == "tied")
    assert ("param", "W_s") in weak
    readers = {"W_s": ("eps",)} | ({"W_b": ("eps", "update")} if kind == "weak" else {})
    (one_sided,) = [s for s in d.stated if s.name == "one-sided gradient coefficients"]
    assert one_sided == one_sided_gradient_coefficients(readers)
    assert (one_sided in d.param_stated["W_b"]) == (kind == "weak")
    uncancelled = [s for s in d.stated if s.name == "attained part not cancelled"]
    assert uncancelled == ([attained_part_uncancelled(["W_b's gradient (read by eps, update)"])]
                           if kind == "tied" else [])
    assert kind != "tied" or uncancelled[0] in d.param_stated["W_b"]
    found = bounds(d, d, "width", False)
    assert (found[("param", "W_b")].side == UPPER) if kind == "weak" else ("param", "W_b") not in found
    assert found[("param", "W_s")].side == UPPER


def test_a_rule_not_additive_in_the_gradient_puts_its_whole_result_in_the_rest(monkeypatch):
    """W_h's gradient comes through W_b alone. A W_b backward bent on gradients below b's whole (so its parts' results
    no longer make up its result on the whole) leaves W_h no attained part; unbent, W_h has one."""
    _cut_input_1_of_mul(monkeypatch)
    d = _at_init("W_s", deep=True)
    assert gradient_parts(d)["grad", "W_h"][0] is not None
    real, whole = rules.backward, d.grad["W_b"]

    def bent(op, xs, g, *rest):
        out = real(op, xs, g, *rest)
        if op.output.name == "W_b" and g.le(whole) and g != whole:
            return [None if v is None else v + Mono.of(width=2) for v in out]
        return out
    monkeypatch.setattr(rules, "backward", bent)
    assert gradient_parts(replace(d, grad_parts=None))["grad", "W_h"] == (None, d.grad["W_h"])


def test_copies_split_their_centered_parts_and_only_the_structural_cut_has_no_attained_part():
    """mHC's streams start as copies (centered parts along the copy axis): the parts make up every gradient
    (`gradient_parts` checks), the gradients with no attained part are exactly the structural pre-pass's, and the
    stream's output's two consumers (the head's mixing weights and the collapse it mixes) co-lead, so every parameter
    below it ties (`solve._summed_rest`)."""
    from tensor_engine import copies
    from tensor_engine.primitives.hyper_residual import conformance_graph
    g = conformance_graph()
    assert copies.flows(g)
    d = derive_for(g, ADAM)
    weak_params, weak_tensors = _structural(d)
    parts = gradient_parts(d)
    assert {name for (q, name), (a, _) in parts.items() if q == "grad" and a is None} == {t.name for t in weak_tensors}
    weak, tied = gradient_attainment(d)
    assert {name for q, name in weak if q == "param"} == weak_params
    assert parts["grad", "res"][1] == parts["grad", "res"][0]
    assert {name for q, name in tied if q == "param"} == {"embed", "ln", "W_up", "W_down", "W_pre", "S_pre", "W_post",
                                                          "S_post"}
    for key in (k for k in tied if k[0] == "param"):
        attained, rest = parts[key]
        assert rest == attained


def test_a_residual_stream_s_zero_init_branch_ties_the_gradients_it_shares_at_fixed_depth():
    """readout_into_stack: mid.down is zero-init, so the mid.up branch has no attained gradient (weak) and its rest
    reaches the stream's other parameters a depth factor below their attained part, equal at fixed depth: a tie for
    merge and mid.down, stated not cancelled on each, mid.up's coefficients one-sided."""
    d = derive_for(models.readout_into_stack(), SGD)
    weak, tied = gradient_attainment(d)
    assert {name for q, name in weak if q == "param"} == {"mid.up"} == _structural(d)[0]
    assert {name for q, name in tied if q == "param"} == {"merge", "mid.down"}
    for name in ("merge", "mid.down"):
        attained, rest = gradient_parts(d)["param", name]
        assert rest.le(attained) and rest.get("depth") < attained.get("depth")
        assert all(rest.get(axis) == attained.get(axis) for axis in attained.axes - {"depth"})
    (uncancelled,) = [s for s in d.stated if s.name == "attained part not cancelled"]
    (one_sided,) = [s for s in d.stated if s.name == "one-sided gradient coefficients"]
    assert all(uncancelled in d.param_stated[name] for name in ("merge", "mid.down"))
    assert one_sided in d.param_stated["mid.up"] and uncancelled not in d.param_stated["mid.up"]


def test_derive_without_an_optimizer_states_the_update_a_weak_gradient_was_read_attained_for(monkeypatch):
    """`derive` (no optimizer reads a coefficient): W_b, weak by dominance but structurally strong, still has its
    update stated one-sided; W_s, weak structurally, was never read attained and gets nothing."""
    from tensor_engine import derive
    _cut_input_1_of_mul(monkeypatch)
    d = derive(_gated(), Assumptions(gradient_scale=GradientScale.INIT), init={"W_s": Mono.of(width=-1)})
    (one_sided,) = [s for s in d.stated if s.name == "one-sided gradient coefficients"]
    assert one_sided == one_sided_gradient_coefficients({"W_b": ("update",)})
    assert one_sided in d.param_stated["W_b"] and one_sided not in d.param_stated.get("W_s", ())


def test_an_unsettled_derivation_has_no_gradient_parts_and_states_so(monkeypatch):
    """Unsettled: `gradient_parts` refuses and the attainment statement is an issue, not a verdict."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.solve import _state_gradient_attainment
    _cut_input_1_of_mul(monkeypatch)
    d = replace(_at_init("W_s"), unsettled=("a stream did not settle",), grad_parts=None, issues=[],
                stated=(), param_stated={})
    with pytest.raises(DerivationError, match="did not settle"):
        gradient_parts(d)
    _state_gradient_attainment(d, ADAM)
    assert d.issues == ["gradient attainment not certified: the derivation did not settle (`gradient_parts`)"]
    assert d.stated == () and d.param_stated == {}


def test_parts_that_do_not_make_up_the_derivation_s_gradients_are_refused(monkeypatch):
    """A W_b backward moved on every call (the re-run then differs from the derivation's own gradients) is refused."""
    from tensor_engine.errors import DerivationError
    _cut_input_1_of_mul(monkeypatch)
    d = _at_init("W_s", deep=True)
    real = rules.backward

    def moved(op, xs, g, *rest):
        out = real(op, xs, g, *rest)
        return [None if v is None else v + Mono.of(width=1) for v in out] if op.output.name == "W_b" else out
    monkeypatch.setattr(rules, "backward", moved)
    with pytest.raises(DerivationError, match="do not make up the derivation's gradients"):
        gradient_parts(replace(d, grad_parts=None))


def _executed_step(optimizer, graph, name, scale):
    """The weight change of one executed step (`EngineOptimizer`, the group `update_config` gives) of ``name`` on a fixed
    random gradient times ``scale``."""
    import torch
    from tensor_engine.param_geometry import param_geometry
    from tensor_engine.torch_optim import DEFAULT_EPS, EngineOptimizer, update_config
    param = graph.params[name]
    gen = torch.Generator().manual_seed(5)
    shape = (4, 4) if param.is_matrix else (4,)
    p = torch.nn.Parameter(torch.randn(shape, generator=gen, dtype=torch.float64))
    p.grad = scale * torch.randn(shape, generator=gen, dtype=torch.float64)
    start = p.detach().clone()
    group = {"betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [p], "lr": 0.1,
             **update_config(optimizer, param, param_geometry(graph)[name])}
    EngineOptimizer([group], momentum=None).step()
    return p.detach() - start


@pytest.mark.parametrize("optimizer", [SGD, Sphere(SGD), Sphere(SGD, step="raw")], ids=lambda o: o.name)
def test_the_lr_is_read_from_the_gradient_exactly_where_the_executed_step_scales_with_it(optimizer):
    """A normalised sphere step is the same whatever the gradient's size (its lr is mu - sigma), a raw or plain SGD step
    scales with it: the lr (and the decay read from it) is labelled a gradient coefficient exactly where the executed step
    moves (the decay too where the optimizer keeps one), and no SGD step is damped, so eps is never labelled."""
    from tensor_engine.solve import _gradient_coefficients
    graph = models.mlp()
    d = derive_for(graph, optimizer)
    for name, r in d.params.items():
        if r.mu is None:
            continue
        scales = _executed_step(optimizer, graph, name, 1.0), _executed_step(optimizer, graph, name, 7.0)
        scaled = not scales[0].allclose(scales[1], rtol=1e-9, atol=0)
        decayed = scaled and optimizer.weight_decay(r, ONE) is not None     # (a fixed radius replaces decay)
        expected = (("lr",) if scaled else ()) + (("weight_decay",) if decayed else ())
        assert _gradient_coefficients(r, optimizer) == expected, name


def test_a_clipped_gradient_linear_step_with_a_weak_gradient_derives_and_states_its_lr_one_sided(monkeypatch):
    """The coefficients' probe of the gradient must not trip the clip's guard (`calculus.clip_binds`): a clipped SGD
    derives on the weak-gradient graph, W_b's lr and decay stated one-sided with its update."""
    from tensor_engine.calculus import Chain, Identity
    from tensor_engine.update_norms import Clipped
    _cut_input_1_of_mul(monkeypatch)
    d = derive_for(_gated(), Chain(Clipped(Identity()), "sgd_clipped"), Assumptions(gradient_scale=GradientScale.INIT),
                   init={"W_s": Mono.of(width=-1)})
    (one_sided,) = [s for s in d.stated if s.name == "one-sided gradient coefficients"]
    assert one_sided == one_sided_gradient_coefficients(
        {"W_s": ("lr", "weight_decay"), "W_b": ("lr", "weight_decay", "update")})


def test_the_coefficients_read_from_a_gradient_follow_the_executed_rules_gradient_scales():
    """Adam's damping eps is read from the gradient, its lr is not; SGD's lr is sized by the largest gradient of the run
    (`grad_peak`), which at two_stage_stack's merge (a gradient larger at init than in training) is not the training one."""
    from tensor_engine.solve import _gradient_coefficients
    d = derive_for(models.mlp(), ADAM)
    assert {_gradient_coefficients(r, ADAM) for r in d.params.values() if r.mu is not None} == {("eps",)}
    d = derive_for(models.two_stage_stack(), SGD)
    r = d.params["merge"]
    assert r.grad_init is not None and r.grad_peak != r.grad
    assert SGD.lr(r, ONE) == r.mu - r.grad_peak
    assert _gradient_coefficients(r, SGD) == ("lr", "weight_decay")


class _Cancelled(nn.Module):
    """``shared``: head(W x + u - W x), W's two uses' cotangents cancel; else head(h + (u - h)), h = W x, h's two
    consumers' cotangents cancel. Either way W's executed gradient is exactly zero."""

    def __init__(self, width: int, shared: bool):
        super().__init__()
        self.width, self.shared = width, shared
        self.W, self.head = nn.Linear(16, width, bias=False), nn.Linear(width, 8, bias=False)

    def forward(self, x, u):
        if self.shared:
            return self.head(self.W(x) + u - self.W(x))
        h = self.W(x)
        return self.head(h + (u - h))


class _Dominated(nn.Module):
    """head(W x + W x' / width): W's second use is a width factor below its first."""

    def __init__(self, width: int, second: bool = True):
        super().__init__()
        self.width, self.second = width, second
        self.W, self.head = nn.Linear(16, width, bias=False), nn.Linear(width, 8, bias=False)

    def forward(self, x, x2):
        return self.head(self.W(x) + (self.W(x2) / self.width if self.second else 0))


def _inputs(module) -> tuple:
    return torch.randn(4, 16), torch.randn(4, module.width) if isinstance(module, _Cancelled) else torch.randn(4, 16)


def _derived(build):
    from tensor_engine.frontend import trace
    return derive_for(trace(build, _inputs, (16, 32), {"x": "BF", "u": "BF", "x2": "BF"}).graph, ADAM)


def _w_grad(module) -> torch.Tensor:
    torch.manual_seed(0)
    module(*_inputs(module)).square().sum().backward()
    return module.W.weight.grad


@pytest.mark.parametrize("shared", [False, True], ids=["one_use_two_consumers", "two_uses"])
def test_co_leading_attained_contributions_that_cancel_are_not_certified_attained(shared):
    """Both backward paths into W are attained and co-lead, and torch's W.grad is exactly zero: W's gradient is tied
    (stated not cancelled at W), never certified attained."""
    torch.manual_seed(0)
    assert torch.count_nonzero(_w_grad(_Cancelled(32, shared))) == 0
    d = _derived(lambda w: _Cancelled(w, shared))
    attained, rest = gradient_parts(d)["param", "W.weight"]
    assert attained is not None and rest == attained
    weak, tied = gradient_attainment(d)
    assert ("param", "W.weight") in tied and ("param", "W.weight") not in weak
    (uncancelled,) = [s for s in d.stated if s.name == "attained part not cancelled"]
    assert "W.weight's gradient" in uncancelled.statement and uncancelled in d.param_stated["W.weight"]


def test_a_strictly_dominant_use_of_a_shared_weight_stays_attained():
    """W's second use is a width factor below its first (in torch too: its share of W.grad falls with width): W's
    gradient is attained, with no rest and nothing stated at W."""
    torch.manual_seed(0)
    shares = []
    for w in (16, 256):
        both, first = _w_grad(_Dominated(w)), _w_grad(_Dominated(w, second=False))
        shares.append(((both - first).norm() / both.norm()).item())
    assert shares[1] < shares[0] / 4
    d = _derived(_Dominated)
    assert gradient_parts(d)["param", "W.weight"] == (d.params["W.weight"].grad, None)
    weak, tied = gradient_attainment(d)
    assert ("param", "W.weight") not in weak | tied
    assert not any(s.name == "attained part not cancelled" for s in d.param_stated.get("W.weight", ()))


def test_a_gradient_parts_rerun_that_does_not_settle_is_refused_and_stated_as_an_issue(monkeypatch):
    """Mocked (no natural graph settles whole but not split): a split re-run that unsettles its own context is
    refused (`Unsettled`), though the derivation itself settled; the attainment statement is then an issue, no verdict."""
    from tensor_engine import solve
    d = derive_for(_gated(), ADAM)
    assert d.settled
    real = solve._gradients

    def unsettling(graph, scales, ctx, *rest):
        ctx.unsettle("a split stream did not settle")
        return real(graph, scales, ctx, *rest)
    monkeypatch.setattr(solve, "_gradients", unsettling)
    with pytest.raises(solve.Unsettled, match="a split stream did not settle"):
        gradient_parts(replace(d, grad_parts=None))
    d = replace(d, grad_parts=None, issues=[], stated=(), param_stated={})
    solve._state_gradient_attainment(d, ADAM, None)
    assert d.issues == ["gradient attainment not certified: its split re-run did not settle (`gradient_parts`): "
                        "a split stream did not settle"]
    assert d.stated == () and d.param_stated == {}


class _Erasing(nn.Module):
    """x + g * x with the gain g starting at -1: the branch erases the skip."""

    def __init__(self, width: int):
        super().__init__()
        self.gain = nn.Parameter(-torch.ones(width))

    def forward(self, x):
        return x + self.gain * x


class _Erased(nn.Module):
    """A residual stack of `_Erasing` blocks between an embedding and a head."""

    def __init__(self, width: int, depth: int):
        super().__init__()
        self.width = width
        self.embed, self.head = nn.Linear(16, width, bias=False), nn.Linear(width, 8, bias=False)
        self.blocks = nn.ModuleList([_Erasing(width) for _ in range(depth)])

    def forward(self, x):
        h = self.embed(x)
        for block in self.blocks:
            h = block(h)
        return self.head(h)


def test_a_branch_that_cancels_its_skip_ties_the_stream_s_gradient():
    """The stream start's skip edge (its update's input) and branch co-lead at fixed depth, and torch's embed gradient
    is exactly zero: embed's gradient is tied, never certified attained."""
    from tensor_engine.frontend import trace
    torch.manual_seed(0)
    module = _Erased(32, 1)
    module(torch.randn(4, 16)).square().sum().backward()
    assert torch.count_nonzero(module.embed.weight.grad) == 0
    traced = trace(_Erased, lambda m: (torch.randn(4, 16),), None, {"x": "BF"},
                   axes={"width": (16, 32), "depth": (1, 2)})
    assert [op.kind for op in traced.graph.ops] == ["linear", "stream", "gain", "residual", "linear"]
    d = derive_for(traced.graph, ADAM)
    attained, rest = gradient_parts(d)["param", "embed.weight"]
    assert attained is not None and rest == attained
    assert ("param", "embed.weight") in gradient_attainment(d)[1]
