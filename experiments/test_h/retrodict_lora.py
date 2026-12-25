"""Step 2 (no training): the lr-versus-LoRA-rank rules of arXiv 2602.06204 against the engine's exponents.

    python -m experiments.test_h.retrodict_lora --out FILE

The paper (TeX: arxiv/theory.tex 11-29, 161-275; Table `table:initA-alpha-result` 197-216) trains W* + alpha B A
with one lr eta for A and B under sign descent, and reports the maximal eta: InitA (A ~ N(0, 1/n), B = 0) with
alpha = 1: n^-1/2 r^-1/2; with alpha = 1/r: n^-1/2; InitB (B ~ N(0, 1/r), A = 0) with alpha = 1: n^-1. Its TeX has no
table of measured optima (figures only, one seed, 2x grid); the prose says the optimum halves per 4x rank for InitA
alpha = 1 "across most models" (experiment.tex 297), stays within about 2x for InitA alpha = 1/r (314) and clusters
for InitB (342).

Here: one frozen layer with a trainable adapter in the engine's graph language, the rank a scaling axis. The engine's
own rule (separate lrs) is printed, and each paper configuration is evaluated as a hand parameterization
(`tp_frozen_order.hand`: the engine's inits, both updates at eta, B's times alpha) over a grid of eta exponents; the
largest eta whose adapted output changes by at most Theta(1) for every r <= n is the engine's maximal shared lr.
"""
from __future__ import annotations

import argparse
import itertools
import json
from fractions import Fraction
from pathlib import Path

from experiments.tp_frozen_order import hand
from tensor_engine import ADAM, Graph, Mono, derive_for
from tensor_engine.objectives import CROSS_ENTROPY

GRID = [Fraction(k, 4) for k in range(-6, 3)]
PAPER = {("InitA", "0"): ("-1/2", "-1/2"), ("InitA", "-1"): ("-1/2", "0"), ("InitB", "0"): ("-1", "0")}
SAMPLES = [(2.0 ** 20, 2.0 ** k) for k in (2, 5, 10, 15, 20)]       # (n, r) with r <= n


def graph(init_b: bool) -> Graph:
    g = Graph()
    d_in, n, r, out = g.dim("in"), g.dim("d", width=1), g.dim("rank", rank=1), g.dim("out")
    x = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h")
    a = g.linear(x, r, "A", zero_init=init_b)
    y = g.add(g.linear(x, n, "W"), g.linear(a, n, "B", zero_init=not init_b), "sum")
    g.loss(g.linear(g.act(y, "tanh", name="u"), out, "W_out"), CROSS_ENTROPY)
    g.freeze("W_in", "W", "W_out", pretrained=True)
    return g


def bounded(delta) -> bool:
    """Whether a change's exponent is at most Theta(1) at every sampled (n, r), r <= n."""
    return all(float(delta.value({"width": n, "rank": r})) <= 1.0 + 1e-9 for n, r in SAMPLES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for init, init_b in (("InitA", False), ("InitB", True)):
        d = derive_for(graph(init_b), ADAM, **({"init": {"B": Mono.of(rank="-1/2")}} if init_b else {}))
        own = {k: {"sigma": str(d.params[k].sigma), "mu": str(d.params[k].mu)} for k in "AB"}
        for alpha in ("0", "-1"):
            if (init, alpha) not in PAPER:
                continue
            ok = []
            for a, c in itertools.product(GRID, GRID):
                e = hand(d, mus={"A": Mono.of(width=str(a), rank=str(c)),
                                 "B": Mono.of(width=str(a), rank=str(c + Fraction(alpha)))})
                if bounded(e.delta["sum"]):
                    ok.append((a, c))
            # maximal: no other admissible exponent pair gives a larger eta at every sampled size
            best = [p for p in ok if not any(q != p and all(n ** float(q[0]) * r ** float(q[1]) >=
                                                            n ** float(p[0]) * r ** float(p[1]) for n, r in SAMPLES)
                                             for q in ok)]
            rows.append(dict(init=init, alpha=f"r^{alpha}", engine_own_rule=own,
                             engine_max_shared_eta=[f"n^{a} r^{c}" for a, c in best],
                             paper_eta="n^{} r^{}".format(*PAPER[init, alpha])))
            print(rows[-1], flush=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
