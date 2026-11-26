"""The κ limit's init, eps and decay against the trained proxy's, both from the trace (`Traced.init_plan`,
`Traced.base_values`, the rules) and read off the limit the shipped κ path builds (`tp.kappa._stepped`): dense, GDN and
KDA at the demos' proxy (nn.Linear's uniform base read by its recorded sample std, about 1/sqrt(3 fan_in), and redrawn
Gaussian; GDN / KDA's decay_bias a kept constant; AdamW's decoupled weight decay). The chi-square interval is a scale
check of each draw (its second moment at the stated std), not a test of its law."""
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
from tensor_engine.tp import kappa
from tensor_engine.tp.kappa import line_decay
from tensor_engine.tp.program import GroupedMatrix, GrownMatrix, LimitModel

pytestmark = [pytest.mark.slow, pytest.mark.usefixtures("one_thread")]
ALPHA = 1e-9    # each variance test's two-sided false-alarm rate (entries N(0, std^2) under the null)


def _gaussian(x: torch.Tensor, std: float) -> bool:
    """The scale check: sum x^2 / std^2 inside chi^2_n's two-sided ALPHA interval (entries of second moment std^2)."""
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
    built = arms.construct(cfg)
    with arms.reference_executors(built):     # the traced function, as `arms.initialize` reads it
        plan_ = {traced.engine_name(name): (kind, value) for name, kind, value in
                 traced.init_plan(built, rules, arms.target_scale(cfg))}
    stored = {traced.engine_name(original_parameter_name(name)): p.detach() for name, p in module.named_parameters()}
    return cfg, traced, plan_, stored, groups


def test_trained_proxy_runs_the_trace_init(proxy):
    """The trained module's init is the plan's: kept constants exact (decay_bias -4), draws Gaussian at the trace's std
    times the rule's (nn.Linear's 1/sqrt(3 fan_in) base, not the CLT 1/sqrt(fan_in))."""
    _, _, plan_, stored, _ = proxy
    assert {kind for kind, _ in plan_.values()} <= {"const", "normal", "zero"}
    assert all(_matches(stored[name], kind, value) for name, (kind, value) in plan_.items() if kind != "zero")


class _Built(Exception):
    """Stops `tp.kappa._stepped` once its limit is built."""


def _shipped_limit(model, cfg, group: str, monkeypatch) -> LimitModel:
    """The `LimitModel` `tp.kappa._stepped` builds for ``group`` stepping alone on one probe batch (stopped once
    built: its init, eps and decay are read, not its run), at base lr 1 under the run's eps and decay."""
    built = []

    class Captured(LimitModel):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(self)
            raise _Built
    monkeypatch.setattr(kappa, "LimitModel", Captured)
    data = architecture_part.data_law(model)
    gen = torch.Generator().manual_seed(0)
    batches = [kappa.probe(model.graph, model.shape.base, 1, cfg.seq, data, gen) for _ in range(2)]
    with pytest.raises(_Built):
        kappa._stepped(model, group, kappa._alone(model, group), ADAM, tuple(cfg.betas), 2, 0, data, *batches,
                       architecture_part.run(cfg))
    return built[0]


POWER = 1 - 1e-6    # the variance test's power a base change must have to be required to fire


def _detectable(kind: str, ratio: float, n: int) -> bool:
    """Whether the scale check (or a constant's equality) rejects a base off by ``ratio`` surely: a constant at any
    difference; a draw of n entries when its power under the scaled alternative (sum x^2 / std^2 ~ ratio^2 chi^2_n)
    is at least `POWER`."""
    if kind == "const":
        return ratio != 1
    lo, hi = stats.chi2.ppf(ALPHA / 2, n), stats.chi2.isf(ALPHA / 2, n)
    return stats.chi2.sf(hi / ratio ** 2, n) + stats.chi2.cdf(lo / ratio ** 2, n) >= POWER


def _misses(stored: dict, plan_: dict) -> set[str]:
    return {name for name, (kind, value) in plan_.items() if kind != "zero" and not _matches(stored[name], kind, value)}


def test_graph_model_and_limit_init_are_the_trained_proxys(proxy, monkeypatch):
    """`architecture_part.graph_model` and the `LimitModel` the shipped κ path builds from it (`kappa._stepped`) start
    where the trained proxy does, parameter by parameter (the limit's effective weights, multiplier folded in; the
    readout's rows on its reduced class space); the model without the trace's base values (the law the limit ran
    before) fails the same checks wherever its base differs surely (power `POWER`: every hidden matrix, decay_bias)."""
    cfg, _, plan_, _, _ = proxy
    model = architecture_part.graph_model(cfg)
    limit = _shipped_limit(model, cfg, kappa._readout(model.graph).param.name, monkeypatch)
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


def test_limit_eps_and_decay_are_the_trained_proxys(proxy, monkeypatch):
    """Rule-level: in the limit the shipped κ path builds for a group stepping alone (one group per distinct lr, eps
    and decay rule), its Adam eps is the proxy's group's at width ratio 1 (base 1e-8 times the rule's), and along
    the line it decays the group by c lr wd, AdamW's decoupled decay there at base lr 1 (wd 0.1 times the rule's):
    Theta(1) in the width on every rule here."""
    cfg, traced, _, _, groups = proxy
    model = architecture_part.graph_model(cfg)
    assert (cfg.eps, cfg.weight_decay) == (1e-8, 0.1)
    by_rule = {}
    for g in groups:
        rule = model.rules[traced.engine_name(g["name"])]
        by_rule.setdefault((str(rule.lr), str(rule.eps), str(rule.weight_decay)), g)
    found = {}
    for g in by_rule.values():
        name = traced.engine_name(g["name"])
        limit = _shipped_limit(model, cfg, name, monkeypatch)
        found[name] = (g["eps"], limit.hyper[name].eps, g["lr"] * g["weight_decay"],
                       line_decay(limit, name, cfg.weight_decay))
    assert all(abs(eps.coef / trained_eps - 1) < 1e-12 and decay > 0 and abs(lam / decay - 1) < 1e-12
               for trained_eps, eps, decay, lam in found.values()), found


def test_paired_parts_refuse_runs_that_differ():
    """`architecture_part._parts` passes one run's eps and decay to both sides: A and B differing in them refuses."""
    def configure(variant):
        cfg = architecture_part.proxy(variant)
        return replace(cfg, weight_decay=0.2) if variant == plan.SOURCE else cfg
    with pytest.raises(ValueError, match="eps or weight decay"):
        architecture_part._parts("gdn", configure)
