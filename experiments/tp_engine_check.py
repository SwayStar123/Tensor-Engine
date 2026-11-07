"""Engine exponents vs the Tensor Programs limit, over a zoo of graphs x optimizers.

For each graph and optimizer: derive the engine's rules, train the graph in the infinite-width limit
(`tensor_engine.tp`) for a few steps on a fixed batch, and compare every tensor's init scale,
per-step change and gradient, and every parameter's update size, with the engine's exponents
(`tp.compare`). Prints the disagreements (and "from step k" degenerate first steps).

    python -m experiments.tp_engine_check                 # all graphs, SGD / Adam / Muon
    python -m experiments.tp_engine_check --graphs tied shared_qk --opts adam
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, MUON, SGD, Graph, derive_for, parameterize
from tensor_engine.solve import steps_grow_with_gradient
from tensor_engine.tp import BASE_EPS
from tensor_engine.tp.compare import compare
from tensor_engine.model_zoo.models import deep_transformer, mlp, transformer
from tests.tp_models import attention_graph, mlp_autoencoder_tied, mlp_looped, mlp_zero_readout, unit

OPTS = {"sgd": SGD, "adam": ADAM, "muon": MUON}
LR = {"sgd": 0.5, "adam": 0.02, "muon": 0.02}
TRANSFORMER_BASE = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 4}
MLP_BASE = {"in": 8, "hidden": 16, "out": 8}


def base_lr(graph, optimizer) -> float:
    """`LR`'s step for an optimizer whose steps grow with the gradient (SGD's) or a normalised one (Adam's)."""
    return LR["sgd"] if steps_grow_with_gradient(graph, optimizer) else LR["adam"]


GRAPHS = {
    "mlp": (lambda: mlp(depth=2), MLP_BASE, {}),
    "mlp_tanh": (lambda: mlp(depth=3, act="tanh"), MLP_BASE, {}),
    "mlp_gelu_unit_bias": (lambda: mlp(depth=2, act="gelu", zero_bias=False), MLP_BASE, {}),
    "mlp_zero_readout": (mlp_zero_readout, MLP_BASE, {}),
    "mlp_looped": (mlp_looped, MLP_BASE, {}),
    "mlp_tied_autoencoder": (mlp_autoencoder_tied, {**MLP_BASE, "code": 16}, {}),
    "transformer": (lambda: deep_transformer(), TRANSFORMER_BASE, {"stream": 2}),
    "transformer_head_dim": (lambda: deep_transformer(scale_heads=False), TRANSFORMER_BASE, {"stream": 2}),
    "transformer_modern": (lambda: deep_transformer(modern=True), TRANSFORMER_BASE, {"stream": 2}),
    "transformer_tied": (lambda: deep_transformer(tied=True), TRANSFORMER_BASE, {"stream": 2}),
    "transformer_extras": (lambda: deep_transformer(biases=True, logit_scale=True, pos_embed=True), TRANSFORMER_BASE,
                           {"stream": 2}),
    "transformer_ngpt": (lambda: deep_transformer(stream="normalized"), TRANSFORMER_BASE, {"stream": 2}),
    "transformer_plain": (lambda: transformer(n_layers=2), TRANSFORMER_BASE, {}),
    "shared_qk": (lambda: attention_graph(shared_qk=True), TRANSFORMER_BASE, {}),
    "shared_qk_head_dim": (lambda: attention_graph(shared_qk=True, scale_heads=False), TRANSFORMER_BASE, {}),
    "zero_attn_out": (lambda: attention_graph(zero_out=True), TRANSFORMER_BASE, {}),
    "cross_attention": (lambda: attention_graph(cross=True), TRANSFORMER_BASE, {}),
    "tied_unit_logits": (unit(lambda: deep_transformer(tied=True), "unembed"), TRANSFORMER_BASE, {"stream": 2}),
    "untied_unit_logits": (unit(lambda: deep_transformer(), "unembed"), TRANSFORMER_BASE, {"stream": 2}),
    "shared_qk_unit_scores": (unit(lambda: attention_graph(shared_qk=True, scale_heads=False), "scores"),
                              TRANSFORMER_BASE, {}),
    "unit_scores": (unit(lambda: attention_graph(scale_heads=False), "scores"), TRANSFORMER_BASE, {}),
}


def data(graph: Graph, base: dict):
    gen = torch.Generator().manual_seed(0)
    vocab = next(base[t.dims[0].name] for t in graph.tensors.values() if t.producer is None and t.encoding == "one_hot")
    if vocab == 8:
        return torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    out_dim = base[graph.loss_inputs[0].dims[-1].name]
    return torch.randint(0, vocab, (2, 4), generator=gen), torch.randint(0, out_dim, (2, 4), generator=gen)


def check(name: str, opt: str, steps: int, virtual: int, sample: int, robust: int):
    build, base, base_depth = GRAPHS[name]
    g = build()
    o = OPTS[opt]
    d = derive_for(g, o, init_independent_of=("depth",))
    rules = parameterize(d, o)
    tokens, targets = data(g, base)
    rows = compare(g, d, rules, o, base, tokens, targets, steps, base_depth=base_depth, robust=robust,
                   base_lr=LR[opt], base_eps=BASE_EPS, virtual=virtual, sample=sample)
    return d, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", nargs="+", default=list(GRAPHS))
    ap.add_argument("--opts", nargs="+", default=["sgd", "adam", "muon"])
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--virtual", type=int, default=128)
    ap.add_argument("--sample", type=int, default=512)
    ap.add_argument("--robust", type=int, default=16, help="full-count replica seeds of the particle-noise test (0: "
                    "none; at 16 it fires on a known weak residue with power 0.93, `test_tp_particle_noise`)")
    args = ap.parse_args()
    for name in args.graphs:
        for opt in args.opts:
            t0 = time.time()
            try:
                d, rows = check(name, opt, args.steps, args.virtual, args.sample, args.robust)
            except Exception as e:     # report and continue with the zoo
                print(f"== {name} / {opt}: FAILED {type(e).__name__}: {e}")
                continue
            bad = [r for r in rows if r.verdict not in ("agree",) and not r.verdict.startswith("noise")]
            noise = sum(r.verdict.startswith("noise") for r in rows)
            print(f"== {name} / {opt}: {sum(r.verdict == 'agree' for r in rows)}/{len(rows)} agree, {noise} noise, "
                  f"{len(d.issues)} engine issues  ({time.time() - t0:.0f}s)")
            for r in bad:
                print("   " + str(r))


if __name__ == "__main__":
    main()
