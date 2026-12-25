"""Normalisations: attained / certified ratio (a) near a zero input, where the global constant 1/sqrt(eps) (1/eps
clamped) is attained, and (b) under the floor premise, a tangent perturbation on the RMS-rho sphere; and the ratio at
the executed init point."""
import json

import torch

from tensor_engine import Graph
from fleet.V22.common import check, make, ratio

EPS = 1e-5
VARIANTS = [("rms", False, EPS), ("l2", False, EPS), ("rms", True, EPS), ("rms", False, 1e-12), ("l2_clamp", False, 1e-3)]
from tensor_engine import core
if core.available():
    VARIANTS += [("layer", False, EPS), ("layer", True, EPS)]


def graph():
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    y = h
    for kind, gain, eps in VARIANTS:
        name = f"n_{kind}_{gain}_{eps:g}"
        k, clamp = ("l2", True) if kind == "l2_clamp" else (kind, False)
        y = g.add(y, g.norm(h, name, gain=gain, kind=k, eps=eps, clamp=clamp), f"s_{name}")
    g.loss(g.linear(y, g.dim("out"), "W_out"))
    return g


m = make(graph())
gen = torch.Generator().manual_seed(1)
rows = []
for kind, gain, eps in VARIANTS:
    name = f"n_{kind}_{gain}_{eps:g}"
    c = check(m, name)
    x0 = c.x0[0]
    u = torch.randn(x0.shape, generator=gen, dtype=x0.dtype)
    centred = kind == "layer"
    if centred:
        u = u - u.mean(-1, keepdim=True)
    out = {}
    # (a) at a zero numerator (layer norm: a constant row), a perturbation far below sqrt(eps)
    base = torch.zeros_like(x0) + (0.3 if centred else 0.0)
    out["zero"] = max(ratio(c, [base], [base + s * u]) for s in (1e-3 * eps, 1e-2 * eps ** 0.5))
    # (b) floor premise: every row at RMS rho, a tangent perturbation (orthogonal to the row, centred for layer norm)
    for rho in (1.0, 1e-2):
        x = torch.randn(x0.shape, generator=gen, dtype=x0.dtype)
        if centred:
            x = x - x.mean(-1, keepdim=True)
        x = rho * x / x.pow(2).mean(-1, keepdim=True).sqrt()
        t = u - (u * x).sum(-1, keepdim=True) / x.pow(2).sum(-1, keepdim=True) * x
        out[f"floor_rho={rho:g}"] = max(ratio(c, [x], [x + s * rho * t]) for s in (1e-6, 1e-4))
    # init: the executed input, small random perturbation
    out["init"] = max(ratio(c, [x0], [x0 + s * u]) for s in (1e-6, 1e-3))
    b, values = c.bound([x0], [x0], c.w0, c.w0)
    out["L_at_init"] = b.inputs[0].evaluate(values)
    rows.append(dict(op=name, **out))
    print(name, {k: round(v, 5) for k, v in out.items()}, flush=True)
json.dump(rows, open("fleet/V22/norms.json", "w"), indent=1)
