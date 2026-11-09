"""The trained reader's first step in the limit when the loss derivative vanishes at the LLN logits (balanced targets:
one token twice with opposite targets), so the step is driven by the logits' r^-1/2 fluctuation."""
from fractions import Fraction

import torch

from tensor_engine import ADAM, SGD, Graph, derive_for, parameterize
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.tp.program import LimitModel
from tensor_engine.validate import _mean_loss

BASE = {"vocab": 4, "d": 1, "classes": 2}
TOKENS, TARGETS = torch.tensor([[0], [0]]), torch.tensor([[0], [1]])
DIRECTION = torch.tensor([-1.0, 1.0], dtype=torch.float64) / 2 ** 0.5     # the logit the loss depends on
FLUCTUATION = Fraction(-1, 2)


def _graph() -> Graph:
    """phi = id two-layer network, TRAINED_READER_TRANSCRIPT's (the input one-hot)."""
    g = Graph()
    vocab, d, classes = g.dim("vocab"), g.dim("d", width=1), g.dim("classes")
    g.loss(g.linear(g.linear(g.input("tok", vocab), d, "E"), classes, "head"))
    return g


def _logit(x: torch.Tensor) -> float:
    return float(x.reshape(2, -1)[0].double() @ DIRECTION)


def _limit_logits(optimizer, base_lr: float, base_eps, seeds: int) -> list[tuple[dict, dict]]:
    """(step-0, step-1) logit series per seed, as {order: coefficient}."""
    g = _graph()
    derivation = derive_for(g, optimizer)
    rules = parameterize(derivation, optimizer)
    out = []
    for seed in range(seeds):
        model = LimitModel(g, derivation, rules, optimizer, BASE, base_lr=base_lr, base_eps=base_eps, virtual=256,
                           sample=256, seed=seed)
        trace = model.train(TOKENS, TARGETS, 1)
        out.append(tuple({e: _logit(t.coef) for e, t in trace.values[step][("head", 0)].terms.items()}
                         for step in (0, 1)))
    return out


def _executed_step(model: GraphModel, opt: EngineOptimizer, g: Graph) -> tuple[float, float]:
    logits, rec = model(TOKENS, record=True)
    before = _logit(rec["head"][0].detach())
    opt.zero_grad()
    _mean_loss(g, logits, TARGETS, 2).backward()
    opt.step()
    with torch.no_grad():
        _, rec = model(TOKENS, record=True)
    return before, _logit(rec["head"][0])


def test_sgd_balanced_step_has_the_transcript_coefficient_on_the_init_fluctuation():
    """`claims.TRAINED_READER_TRANSCRIPT` at c = l'(0) = 0: sqrt(n) f_1 = (1 - (eta_u + eta_v) g c2) sqrt(n) f_0 + o(1). In the
    executed network's effective units the claim's eta_u g Q(v) + eta_v Q(h) (Q(v) -> 1, Q(h) -> g) is
    lr_E |head row|^2 |xi|^2 + lr_head |h|^2, read from the rules; c2 is the mean loss's curvature along the logit."""
    g = _graph()
    derivation = derive_for(g, SGD)
    base_lr = 2.0
    model = GraphModel(g, derivation, parameterize(derivation, SGD), Shape(BASE, AxisRatios({"width": 1.0}), {}))
    lrs = {group["name"]: group["lr"] for group in param_groups(model, base_lr, optimizer=SGD, base_betas=(0.9, 0.99))}
    n = model.shape.size(g, "d")
    ops = {op.param.name: op for op in g.ops if op.param is not None}
    effective_lr = {name: lrs[f"{name}__0"] * model.multiplier(name) ** 2 for name in ops}
    head_row, hidden = (n * model.weight_std(ops[name]) ** 2 for name in ("head", "E"))     # |xi|^2 = 1 (one-hot)
    curvature = torch.func.hessian(lambda f: _mean_loss(g, [(f * DIRECTION).expand(2, 1, 2)], TARGETS, 2))(
        torch.zeros((), dtype=torch.float64))
    expected = 1 - (effective_lr["E"] * head_row + effective_lr["head"] * hidden) * float(curvature)

    pairs = _limit_logits(SGD, base_lr, 1e-2, 40)
    x = torch.tensor([before[FLUCTUATION] for before, _ in pairs])
    y = torch.tensor([after.get(FLUCTUATION, 0.0) for _, after in pairs])
    xc = x - x.mean()
    slope = float((xc * (y - y.mean())).sum() / (xc ** 2).sum())
    residual = y - y.mean() - slope * xc
    standard_error = float((residual.pow(2).sum() / (len(x) - 2) / (xc ** 2).sum()).sqrt())
    assert abs(slope - expected) < 4 * standard_error + 1e-9, (slope, expected, standard_error)


def test_adam_balanced_step_moves_the_logits_at_order_one_as_executed():
    """Damping-free Adam normalises the fluctuation-driven gradient: the step moves the logits by an r^0 two-point law
    (the sign of the init fluctuation), as the executed network does at large width."""
    g = _graph()
    derivation = derive_for(g, ADAM)
    rules = parameterize(derivation, ADAM)
    base_lr, width = 0.05, 16384
    pairs = _limit_logits(ADAM, base_lr, None, 40)
    assert all(Fraction(0) in after for _, after in pairs)
    limit = torch.tensor([abs(sum(c * width ** float(e) for e, c in after.items())) for _, after in pairs])

    executed = []
    for seed in range(40):
        torch.manual_seed(seed)
        model = GraphModel(g, derivation, rules, Shape(BASE, AxisRatios({"width": float(width)}), {})).double()
        # eps far below the gradient at this width (the limit's eps -> 0 regime)
        opt = EngineOptimizer(param_groups(model, base_lr, 1e-12, optimizer=ADAM, base_betas=(0.9, 0.99)))
        executed.append(abs(_executed_step(model, opt, g)[1]))
    executed = torch.tensor(executed)
    standard_error = float((limit.var() / len(limit) + executed.var() / len(executed)).sqrt())
    assert abs(float(limit.mean() - executed.mean())) < 4 * standard_error, (limit.mean(), executed.mean(), standard_error)
