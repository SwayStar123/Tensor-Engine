"""F200-S18 graph-level repros: engine first-step gain vs the shipped executed path (`validate.measure_first_step`).
Run: python fleet/S18/graph_repro.py [case ...]   (prints predicted, measured mean over seeds, s.e., ratio)"""
import sys
import numpy as np
from tensor_engine import ADAM, SGD, derive_for, parameterize
from tensor_engine.graph import Graph
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of, measure_first_step


def dense_trunk(g, d):
    return g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W1")


def self_gate():            # y = h * sigmoid(h): product of two tensors sharing the source h
    g = Graph()
    d = g.dim("d", width=1)
    h = dense_trunk(g, d)
    g.loss(g.linear(g.mul(h, g.act(h, "sigmoid", name="s"), "prod"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def self_sum():             # y = h + relu(h): sum of two tensors sharing the source h
    g = Graph()
    d = g.dim("d", width=1)
    h = dense_trunk(g, d)
    g.loss(g.linear(g.add(h, g.act(h, "relu", name="r"), "sum"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def relu_input():           # W2 reads a relu output at few uses (energy with an atom at 0, Gamma-matched)
    g = Graph()
    d = g.dim("d", width=1)
    r = g.act(dense_trunk(g, d), "relu", name="r")
    g.loss(g.linear(g.act(g.linear(r, d, "W2"), "tanh", name="t"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def embed_relu():           # a lookup whose signal is g * relu'(e): kurtosis 6, columns selected by c >= 2 uses
    g = Graph()
    d = g.dim("d", width=1)
    e = g.linear(g.input("tokens", g.dim("vocab")), d, "embed")
    g.loss(g.linear(g.act(e, "relu", name="r"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


CASES = {
    "self_gate": (self_gate, {"in": 16, "d": 64, "out": 8}, 2, 1),
    "self_sum": (self_sum, {"in": 16, "d": 64, "out": 8}, 2, 1),
    "relu_input": (relu_input, {"in": 16, "d": 64, "out": 8}, 2, 1),
    "embed_relu": (embed_relu, {"vocab": 2, "d": 64, "out": 8}, 2, 2),
}
SEEDS = tuple(int(s) for s in np.random.SeedSequence(18).generate_state(48, np.uint64))

for case in sys.argv[1:] or CASES:
    build, base, batch, seq = CASES[case]
    for name, opt in (("adam", ADAM), ("sgd", SGD)):
        try:
            graph = build()
            der = derive_for(graph, opt, init_independent_of=("depth",))
            model = GraphModel(graph, der, parameterize(der, opt), Shape(base, _ratios_of({"width": 1}), {}))
            pred = step_constants(model, opt, batch=batch, seq_len=seq, betas=DEFAULT_BETAS)
        except Exception as e:      # a refusal is the sound outcome: print it
            print(f"{case} {name}: {type(e).__name__}: {str(e)[:300]}")
            continue
        # three independent seed blocks of 16: the claim must hold in each
        runs = [measure_first_step(graph, opt, base, {"width": 1}, batch=batch, seq=seq, seed=s, derivation=der).gain
                for s in SEEDS]
        for key, p in pred.params.items():
            blocks = [float(np.mean([r[key] for r in runs[i::3]])) for i in range(3)]
            allm = np.array([r[key] for r in runs])
            se = allm.std(ddof=1) / np.sqrt(len(allm))
            print(f"{case} {name} {key[0]}: predicted {p.gain:.5g} measured {allm.mean():.5g} +- {se:.2g} "
                  f"ratio {p.gain / allm.mean():.3f} (seed blocks {', '.join(f'{p.gain / b:.3f}' for b in blocks)})")
        print("  stated:", [s.name for s in pred.rules_stated])
