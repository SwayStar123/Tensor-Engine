"""Shared printing for the PREMISE-AF repros: derived rules, the stated premises, each parameter's premises."""
import torch
from tensor_engine import derive_for, format_stated, format_table, parameterize
from tests.derivation_grid import RULE_SETTINGS

BASE = RULE_SETTINGS[0]     # MultiplierFree, no training scale


def report(traced_or_graph, opt, names=(), setting=BASE, show=()):
    graph = getattr(traced_or_graph, "graph", traced_or_graph)
    d = derive_for(graph, opt)
    rules = parameterize(d, opt, *setting)
    print(format_table(rules))
    print("issues:", d.issues)
    print("decided:", [(x.name, str(x.outcome), x.reason) for x in d.decided])
    print("stated:", sorted(s.name for s in d.stated))
    for n in names:
        print(f"param_stated[{n}]:", sorted(s.name for s in d.param_stated.get(n, ())))
    for line in format_stated(d.stated).splitlines():
        if line.startswith(tuple(show)) and show:
            print("STATED>", line)
    return d, rules


def grads(model, x, loss=lambda y: y.square().mean()):
    model.zero_grad()
    loss(model(x)).backward()
    return {n: (None if p.grad is None else float(p.grad.abs().max())) for n, p in model.named_parameters()}
