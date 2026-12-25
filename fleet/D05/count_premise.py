"""Pooling over a growing set size N (Graph API, the count axis "seq"): the derived forward exponent of
sum / mean pooling of phi(x), which premise the centred reading states, and what a non-centred input executes."""
import sys
import warnings
import torch
from tensor_engine import ADAM, Graph, Mono, derive_for, format_stated, parameterize
from tensor_engine.objectives import MSE, CROSS_ENTROPY
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import engine_slope

RATIOS = (1, 4, 16)


def graph(fn, operation, origin="data"):
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    f = g.dim("feats")
    x = g.input("x", f, encoding="dense", origin=origin)
    v = x if fn == "id" else g.act(x, fn, f"{fn}(x)")
    out = g.position_reduce(v, "out", keepdim=True, operation=operation)
    g.loss(out, CROSS_ENTROPY)
    return g


def slope(values):
    import math
    xs = [math.log(r) for r in RATIOS]
    ys = [math.log(v) for v in values]
    mx, my = sum(xs) / 3, sum(ys) / 3
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)


def run(fn, operation, shift, origin="data"):
    g = graph(fn, operation, origin)
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    engine = engine_slope(d.forward["out"], "seq", RATIOS)
    rms = []
    for r in RATIOS:
        model = GraphModel(g, d, rules, Shape({"feats": 8}, {"seq": r}, {})).double()
        gen = torch.Generator().manual_seed(0)
        x = torch.randn(64, 64 * r, 8, generator=gen, dtype=torch.float64) + shift
        rms.append(float(model(None, inputs={"x": x})[0][0].pow(2).mean().sqrt()))
    names = sorted({s.name for s in d.stated})
    return engine, slope(rms), names


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for fn in ("id", "tanh", "relu"):
        for operation in ("sum", "mean"):
            for shift in (0.0, 1.0):
                try:
                    engine, executed, names = run(fn, operation, shift)
                    flag = "" if abs(float(engine) - executed) < 0.15 else "   <-- MISMATCH"
                    print(f"{operation:4} of {fn:4}(x), input mean {shift}: engine N^{float(engine):+.2f} executed N^{executed:+.2f}{flag}")
                    if shift == 0.0:
                        print("     stated:", [n for n in names if "data" in n or "position" in n])
                except Exception as exc:
                    print(f"{operation} of {fn}(x), shift {shift}: REFUSED {type(exc).__name__}: {str(exc)[:300]}")
