"""Negative control for claims.ATTEND_BACKWARD_PROBS's init (CLT) reading: dp_qk = sum_c g_qc v_kc reads count/2 only
where the values' noise is uncorrelated across the summed coordinates c. Values sharing one random scalar across c
(a per-key scalar broadcast to the head dims, no value projection) under an output gradient g constant across c (a
"value" objective summing the attention output) give dp = D g s_k: count, not count/2. A value projection's output is
decided uncorrelated (`measurable.uncorrelated_along`): the clean control. Prints, per graph, the engine's init
reading of the probabilities' gradient, its premise, and the measured width exponent (3 seeds, 3 widths).

Run: python -m experiments.premises.attend_probs_noise"""
import math

import torch

from tensor_engine import SGD, Graph, Mono, derive_for, onset, parameterize
from tensor_engine.objectives import Objective
from tensor_engine.torch_model import GraphModel, Shape

VALUE = Objective("value", "sum", "mean", "mean")      # dL/do = 1 per coordinate: g constant across c
BASE, RATIOS, SEEDS, T, BATCH, VOCAB = 64, (1, 4, 16), (0, 1, 2), 8, 64, 16
PREMISE = "uncorrelated summed coordinates"


def build(shared: bool) -> Graph:
    g = Graph(seq=Mono())
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    a = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    q, k = (g.linear(a, (d,), f"W_{c}") for c in "qk")
    probs = g.softmax(g.contract(q, k, over=d, name="scores"), "probs")
    v = g.expand(g.linear(a, (), "W_s"), (d,), "v", new=(0,)) if shared else g.linear(a, (d,), "W_v")
    g.loss(g.attend(probs, v, "attn"), VALUE)
    return g


def measured_rms(graph, d, ratio: int, seed: int) -> float:
    torch.manual_seed(seed)
    model = GraphModel(graph, d, parameterize(d, SGD), Shape({"vocab": VOCAB, "d_model": BASE}, {"width": ratio},
                                                             {})).double()
    ids = torch.randint(0, VOCAB, (BATCH, T), generator=torch.Generator().manual_seed(100 + seed))
    (out,), record = model(ids, record=True, retain_grad=True)
    probs = record["probs"][0]
    probs.retain_grad()
    (out.sum() / (BATCH * T)).backward()
    return float(probs.grad.pow(2).mean().sqrt())


def main():
    for shared in (True, False):
        graph = build(shared)
        d = derive_for(graph, SGD)
        reading = onset.init_reading(d).grad["probs"].get("width")
        stated = PREMISE in {s.name for s in d.stated}
        slopes = []
        for seed in SEEDS:
            rms = [measured_rms(graph, d, r, seed) for r in RATIOS]
            slopes.append(math.log(rms[-1] / rms[0]) / math.log(RATIOS[-1] / RATIOS[0]))
        print(f"{'shared scalar' if shared else 'projection'}: engine init reading width^{reading}, premise "
              f"{'stated' if stated else 'not stated'}; measured exponent per seed "
              f"{', '.join(f'{s:+.3f}' for s in slopes)}")


if __name__ == "__main__":
    main()
