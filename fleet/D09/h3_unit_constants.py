"""Unit-scaling op constants vs independent scipy quadrature (1/sqrt(E f(z)^2), z~N(0,1)) and vs executed init RMS."""
import math, warnings, torch, numpy as np
warnings.simplefilter("ignore")
from scipy import integrate
from tensor_engine import ADAM, derive_for, parameterize, UnitInit
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine import Graph
from tensor_engine.graph import DENSE
from tensor_engine.objectives import CROSS_ENTROPY


def mlp(act, biases=False):
    """model_zoo.models.mlp with a dense (feature) input, so the executed input law is the one the constants assume."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in, encoding=DENSE), n, "W_in"), act, name="h0")
    h = g.act(g.linear(h, n, "W_h1"), act, name="h1")
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    return g


for name in ACTIVATIONS:
    try:
        graph = mlp(act=name, biases=False)
        d = derive_for(graph, ADAM)
        rules = parameterize(d, ADAM, UnitInit())
        torch.manual_seed(0)
        model = GraphModel(graph, d, rules, Shape({"in": 8, "hidden": 64, "out": 4}, {"width": 32.0}, {}), unit=True, seq_len=1)
    except Exception as e:
        print(f"{name:14s} REFUSED {type(e).__name__}: {str(e)[:110]}"); continue
    f = ACTIVATIONS[name].numpy
    with np.errstate(all="ignore"):
        m2 = integrate.quad(lambda z: float(np.nan_to_num(f(np.float64(z)))) ** 2 * math.exp(-z * z / 2) / math.sqrt(2 * math.pi), -40, 40, limit=400, points=[0.0])[0]
    x = torch.randn(4096, 1, 8)
    x = x / x.pow(2).mean(-1, keepdim=True).sqrt()
    with torch.no_grad():
        _, rec = model(None, record=True, inputs={"x": x})
    row = []
    for i, key in enumerate(("h0", "h1")):
        op = graph.tensors[key].producer
        scale = model.op_scale.get((op, 0))
        got = rec[key][0].double().pow(2).mean().sqrt().item()
        pre = rec["W_in" if i == 0 else "W_h1"][0].double().pow(2).mean().sqrt().item()
        row.append(f"{key}: const={scale and 1/scale:.6f} pre={pre:.3f} rms={got:.4f}")
    bad = any(abs(rec[k][0].double().pow(2).mean().sqrt().item() - 1) > 0.03 for k in ("h0", "h1"))
    flag = ("  <<< executed rms != 1" if bad else "") if all(abs(1 / model.op_scale[(graph.tensors[k].producer, 0)] - math.sqrt(m2)) < 1e-6 * math.sqrt(m2) for k in ("h0", "h1")) else flag + "  <<< const != quad"
    print(f"{name:14s} quad={math.sqrt(m2):.6f} | " + " | ".join(row) + flag)
