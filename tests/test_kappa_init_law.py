"""The κ limit's init and decay against the trained proxy's, both from the trace (`Traced.init_plan`,
`Traced.base_values`, the rules): dense, GDN and KDA at the demos' proxy (nn.Linear's uniform base read as a draw of
variance 1/(3 fan_in) and redrawn Gaussian, GDN / KDA's decay_bias a kept constant, AdamW's decoupled weight decay)."""
from dataclasses import replace

import pytest
import torch
from scipy import stats

from experiments.demos import architecture_part, plan
from experiments.release import arms
from tensor_engine import ADAM
from tensor_engine.frontend import original_parameter_name
from tensor_engine.torch_model import GraphModel
from tensor_engine.primitives.base import base_value
from tensor_engine.tp.kappa import line_decay
from tensor_engine.tp.program import GroupedMatrix, GrownMatrix, LimitModel

pytestmark = [pytest.mark.slow, pytest.mark.usefixtures("one_thread")]
ALPHA = 1e-9    # each variance test's two-sided false-alarm rate (entries N(0, std^2) under the null)


def _gaussian(x: torch.Tensor, std: float) -> bool:
    """Whether x's entries pass as N(0, std^2): sum x^2 / std^2 inside chi^2_n's two-sided ALPHA interval."""
    n, q = x.numel(), float(x.double().pow(2).sum()) / std ** 2
    return stats.chi2.ppf(ALPHA / 2, n) <= q <= stats.chi2.isf(ALPHA / 2, n)


def _matches(value: torch.Tensor, kind: str, target: float) -> bool:
    return bool(torch.all(value == target)) if kind == "const" else _gaussian(value, target)


def _limit_init(limit: LimitModel, key: str) -> tuple[str, object]:
    """("matrix", entry std at r = 1) of a grown matrix's Gaussian, or ("explicit", its init array at r = 1)."""
    p = limit.params[key]
    m = p.members[0] if isinstance(p, GroupedMatrix) else p
    if isinstance(m, GrownMatrix):
        return "matrix", m.scale.coef / m.base_in ** 0.5
    (order,) = p.value.terms
    return "explicit", p.value.coef(order)


@pytest.fixture(scope="module", params=sorted(plan.VARIANTS))
def proxy(request):
    cfg = replace(architecture_part.proxy(request.param), log2_lr=0.0)    # base lr 1: the limit line's c = 1
    module = arms.construct(cfg)
    info = arms.initialize(cfg, module)
    groups = arms.make_groups(cfg, module, info)
    traced, rules = info["traced"], info["rules"]
    plan_ = {traced.engine_name(name): (kind, value) for name, kind, value in
             traced.init_plan(arms.construct(cfg), rules, arms.target_scale(cfg))}
    stored = {traced.engine_name(original_parameter_name(name)): p.detach() for name, p in module.named_parameters()}
    return cfg, traced, plan_, stored, groups


def test_trained_proxy_runs_the_trace_init(proxy):
    """The trained module's init is the plan's: kept constants exact (decay_bias -4), draws Gaussian at the trace's std
    times the rule's (nn.Linear's 1/sqrt(3 fan_in) base, not the CLT 1/sqrt(fan_in))."""
    _, _, plan_, stored, _ = proxy
    assert {kind for kind, _ in plan_.values()} <= {"const", "normal", "zero"}
    assert all(_matches(stored[name], kind, value) for name, (kind, value) in plan_.items() if kind != "zero")


def _limit(model, cfg) -> LimitModel:
    """The limit as `tp.kappa._stepped` builds it at base lr 1, under the run's eps (`architecture_part.run`)."""
    shape = model.shape
    return LimitModel(model.graph, model.derivation, model.rules, ADAM, dict(shape.base), dict(shape.base_depth),
                      dict(shape.ratios), base_lr=1.0, base_eps=architecture_part.run(cfg).eps, betas=tuple(cfg.betas),
                      virtual=2, base_init=model.base_init)


def _detectable(kind: str, ratio: float, n: int) -> bool:
    """Whether the variance test (or a constant's equality) must reject a base off by ``ratio``: a constant at any
    difference, a draw of n entries when its expected chi^2 shift n |ratio^2 - 1| clears ALPHA's quantile by 12 sd."""
    if kind == "const":
        return ratio != 1
    return n * abs(ratio ** 2 - 1) > stats.chi2.isf(ALPHA / 2, n) - n + 12 * (2 * n) ** 0.5


def _misses(stored: dict, plan_: dict) -> set[str]:
    return {name for name, (kind, value) in plan_.items() if kind != "zero" and not _matches(stored[name], kind, value)}


def test_graph_model_and_limit_init_are_the_trained_proxys(proxy):
    """`architecture_part.graph_model` and the `LimitModel` built from it start where the trained proxy does, parameter
    by parameter (the limit's effective weights, multiplier folded in); the model without the trace's base values (the
    law the limit ran before) fails the same tests wherever its base differs from the trace's (every hidden matrix,
    decay_bias)."""
    cfg, _, plan_, _, _ = proxy
    model = architecture_part.graph_model(cfg)
    limit = _limit(model, cfg)
    stored = {key.rsplit("__", 1)[0]: p.detach() for key, p in model.params.items()}
    assert not _misses(stored, plan_)
    misses = []
    for key in model.params:
        name = key.rsplit("__", 1)[0]
        kind, value = plan_[name]
        if kind == "zero":
            continue
        value *= model.ctx.multiplier(next(op for op in model.graph.ops
                                           if op.param is not None and op.param.name == name))
        found, init = _limit_init(limit, key)
        if not (abs(init / value - 1) < 1e-12 if found == "matrix" else _matches(init, kind, value)):
            misses.append(name)
    assert not misses, misses
    master = GraphModel(model.graph, model.derivation, model.rules, model.shape)
    ops = {op.param.name: op for op in reversed(model.graph.ops) if op.param is not None}
    stored = {key.rsplit("__", 1)[0]: p.detach() for key, p in master.params.items()}
    differs = {name for name, (kind, value) in plan_.items() if kind != "zero" and _detectable(
        kind, base_value(ops[name], master.ctx) / model.base_init[name], stored[name].numel())}
    fired = _misses(stored, plan_)
    assert differs and differs <= fired, sorted(differs - fired)


def test_limit_eps_and_decay_are_the_trained_proxys(proxy):
    """The limit's Adam eps is the proxy's groups' at width ratio 1 (base 1e-8 times the rule's), and along the line
    it decays each parameter by c lr wd, AdamW's decoupled decay there at base lr 1 (wd 0.1 times the rule's):
    Theta(1) in the width on every parameter here."""
    cfg, traced, _, _, groups = proxy
    limit = _limit(architecture_part.graph_model(cfg), cfg)
    assert (cfg.eps, cfg.weight_decay) == (1e-8, 0.1)
    found = {}
    for g in groups:
        name = traced.engine_name(g["name"])
        found[name] = (g["eps"], limit.hyper[name].eps, g["lr"] * g["weight_decay"],
                       line_decay(limit, name, cfg.weight_decay))
    assert all(abs(eps.coef / trained_eps - 1) < 1e-12 and decay > 0 and abs(lam / decay - 1) < 1e-12
               for trained_eps, eps, decay, lam in found.values()), found
