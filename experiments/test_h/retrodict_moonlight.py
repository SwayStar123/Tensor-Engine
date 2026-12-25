"""Step 1 (no training): Moonlight's AdamW -> Muon constant against the engine's first-step numbers.

    python -m experiments.test_h.retrodict_moonlight --out FILE

Moonlight (arXiv 2502.16982, `docs/papers/muon_scalable.md` [2:79-81]) runs Muon's matrices at AdamW's lr with the
update 0.2 sqrt(max(A, B)) O_t, so its raw Muon lr over AdamW's is 0.2 sqrt(max(A, B)); 0.2 and 0.4 train alike, 0.1
and 0.8 worse (Table `tab:muonrms`, [6:26-42]). Here: an MLP with one [n, n] and one [n, 4n] matrix (Moonlight's
query and MLP shapes) at batch 16n (full-rank gradients, as at Moonlight's token counts), the engine's `step_constants`
under ADAM and MUON, and per matrix the raw-lr ratio that equalises the first step's gain, and its parameter-space
size, over sqrt(max(A, B)). The stationary filter factors are `predict.filter_factors`'.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from tensor_engine import ADAM, MUON, derive_for, parameterize
from tensor_engine.graph import Graph
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of

from experiments.test_h.predict import filter_factors

MATRICES = {"W_sq": "[n, n]", "W_up": "[n, 4n]", "W_down": "[4n, n]"}


def graph() -> Graph:
    g = Graph()
    d_in, n, ff, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("ff", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu", name="h0")
    h = g.act(g.linear(h, n, "W_sq"), "relu", name="h1")
    h = g.act(g.linear(h, ff, "W_up"), "relu", name="h2")
    h = g.act(g.linear(h, n, "W_down"), "relu", name="h3")
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    return g


def steps(optimizer, n: int):
    gr = graph()
    derivation = derive_for(gr, optimizer, init_independent_of=("depth",))
    rules = parameterize(derivation, optimizer)
    shape = Shape({"in": 64, "hidden": n, "ff": 4 * n, "out": 64}, _ratios_of({"width": 1.0}), {})
    constants = step_constants(GraphModel(gr, derivation, rules, shape), optimizer, batch=16 * n, seq_len=1,
                               betas=DEFAULT_BETAS)
    return {key[0]: p for key, p in constants.params.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--widths", default="64,128,256,512,1024")
    args = ap.parse_args()
    adam_f, muon_f = filter_factors("adam"), filter_factors("muon")
    rows = []
    for n in map(int, args.widths.split(",")):
        adam, muon = steps(ADAM, n), steps(MUON, n)
        for name, shape in MATRICES.items():
            a, m = adam[name], muon[name]
            # per unit raw lr: the gain and size of the transform's own step (`ParamStep.response`)
            gain = a.response.gain / m.response.gain
            fro = a.response.fro / m.response.fro
            root = math.sqrt(4 * n if name != "W_sq" else n)
            rows.append(dict(n=n, matrix=name, shape=shape, gain_ratio=gain, fro_ratio=fro,
                             gain_over_root=gain / root, fro_over_root=fro / root,
                             stat_gain_over_root=gain / root * adam_f["aligned"] / muon_f["aligned"],
                             stat_fro_over_root=fro / root * adam_f["size"] / muon_f["size"]))
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    Path(args.out).write_text(json.dumps({"filters": {"adam": adam_f, "muon": muon_f}, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
