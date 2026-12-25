"""F200-X05: engine exponents vs the TP limit (`tp.compare`) over the zoo, SGD and Adam. One JSON line per (graph, opt).

    python fleet/X05/diff_tp.py OUT.jsonl [graph ...]
"""
import json
import sys
import time
import traceback
from dataclasses import replace
from multiprocessing import Pool

import torch

from tensor_engine import ADAM, SGD, derive_for, parameterize
from tensor_engine.errors import LimitRefusal
from tensor_engine.model_zoo import models as M
from tensor_engine.tp.compare import compare
from experiments.tp_engine_check import GRAPHS as BASE_GRAPHS, LR, MLP_BASE, TRANSFORMER_BASE as TF, data
from tests import tp_models as T

OPTS = {"sgd": SGD, "adam": ADAM}
GRAPHS = dict(BASE_GRAPHS)
GRAPHS.update({
    "mlp_d4_relu": (lambda: M.mlp(depth=4), MLP_BASE, {}),
    "mlp_nobias": (lambda: M.mlp(depth=2, biases=False), MLP_BASE, {}),
    "mlp_positions": (M.mlp_with_positions, {**MLP_BASE, "ctx": 4, "vocab": 8}, {}),
    "dense_tanh_mlp": (T.dense_tanh_mlp, MLP_BASE, {}),
    "mlp_unequal_sides": (T.mlp_unequal_sides, {**MLP_BASE, "a": 4, "b": 4}, {}),
    "two_heads": (M.two_heads, MLP_BASE, {}),
    "two_heads_detached": (lambda: M.two_heads(detach=True), MLP_BASE, {}),
    "lookup_mlp": (M.lookup_mlp, {**MLP_BASE, "vocab": 8}, {}),
    "hourglass": (M.hourglass, {**MLP_BASE, "mid": 16, "code": 16}, {}),
    "prenorm_mlp_stack": (lambda: M.prenorm_mlp_stack(), {**MLP_BASE, **TF}, {"stream": 2}),
    "prenorm_mlp_stack_gain": (lambda: M.prenorm_mlp_stack(gain=True, final_gain=True), {**MLP_BASE, **TF},
                               {"stream": 2}),
    "prenorm_tanh_stack_half": (lambda: M.prenorm_tanh_stack(0.5), {**MLP_BASE, **TF}, {"stream": 2}),
    "prenorm_tanh_stack_one": (lambda: M.prenorm_tanh_stack(1), {**MLP_BASE, **TF}, {"stream": 2}),
    "gated_residual": (M.gated_residual, {**MLP_BASE, **TF}, {"stream": 2}),
    "readout_into_stack": (M.readout_into_stack, {**MLP_BASE, **TF}, {"stream": 2}),
    "two_stage_stack": (M.two_stage_stack, {**MLP_BASE, **TF}, {"stream": 2, "stage1": 2, "stage2": 2}),
    "parallel_block": (M.parallel_block, {**TF, "kv_heads": 1}, {}),
    "cat_norm": (M.cat_norm, {**MLP_BASE, **TF}, {}),
    "gpt": (lambda: M.gpt(2), TF, {}),
    "completep": (M.completep_transformer, TF, {"stream": 2}),
    "transformer_qk_nonorm": (lambda: M.deep_transformer(qk_norm=False), TF, {"stream": 2}),
    "transformer_glu": (lambda: M.transformer(n_layers=2, glu=True), TF, {}),
    "transformer_plain_heads": (lambda: M.transformer(n_layers=2, scale_heads=True), TF, {}),
    "attention_block": (M.attention_block, TF, {}),
    "attention_block_head_dim": (lambda: M.attention_block(grow="head_dim"), TF, {}),
    "prenorm_attention_block": (M.prenorm_attention_block, TF, {}),
    "attention_plain": (T.attention_graph, TF, {}),
    "attention_head_dim": (lambda: T.attention_graph(scale_heads=False), TF, {}),
    "attention_heads_and_dim": (T.attention_growing_heads_and_dim, TF, {}),
    "shared_kv_attention": (T.shared_kv_attention, TF, {}),
    "grouped_heads": (T.grouped_heads, TF, {}),
    "tied_through_projection": (T.tied_through_projection, {**MLP_BASE, **TF}, {}),
    "lora": (T.lora_block, {"in": 8, "hidden": 16, "rank": 2, "out": 8}, {}),
})


def batch(graph, base):
    """`data`'s tokens and targets, or for a graph with no one-hot input a fixed dense batch per graph input."""
    if any(t.producer is None and t.encoding == "one_hot" for t in graph.tensors.values()):
        return (*data(graph, base), None)
    gen = torch.Generator().manual_seed(0)
    inputs = {t.name: torch.randn(4, 1, base[t.dims[-1].name], generator=gen) for t in graph.tensors.values()
              if t.producer is None}
    out_dim = base[graph.loss_inputs[0].dims[-1].name]
    return torch.zeros(4, 1, dtype=torch.long), torch.randint(0, out_dim, (4, 1), generator=gen), inputs


def run(job):
    name, opt_name = job
    torch.set_num_threads(1)
    build, base, base_depth = GRAPHS[name]
    out = {"graph": name, "opt": opt_name}
    t0 = time.time()
    try:
        g, opt = build(), OPTS[opt_name]
        base = {**{k: 1 if k == "one" else 16 for k in g.dims}, **base}     # sizes for dims the table does not name
        d = derive_for(g, opt, init_independent_of=("depth",))
        at_init = derive_for(g, opt, replace(d.assumptions, gradient_scale="init"), init_independent_of=("depth",))
        tokens, targets, inputs = batch(g, base)
        rows = compare(g, d, parameterize(d, opt), opt, base, tokens, targets, 3, base_depth=base_depth,
                       base_lr=LR[opt_name], virtual=64, sample=256, init_derivation=at_init,
                       inputs=inputs)
        out["kinds"] = {}
        for r in rows:
            out["kinds"][r.kind] = out["kinds"].get(r.kind, 0) + 1
        out["rows"] = [{"q": r.quantity, "name": r.name, "step": r.step, "kind": r.kind,
                        "engine": None if r.engine is None else str(r.engine),
                        "tp": None if r.tp is None else str(r.tp), "coef": r.coef, "verdict": r.verdict,
                        "note": r.note} for r in rows if r.kind != "agree"]
        out["issues"] = [str(i) for i in d.issues]
    except LimitRefusal as e:
        out["refused"] = str(e)[:600]
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:600]}"
        out["trace"] = traceback.format_exc()[-800:]
    out["seconds"] = round(time.time() - t0, 1)
    return out


if __name__ == "__main__":
    names = sys.argv[2:] or list(GRAPHS)
    jobs = [(n, o) for n in names for o in OPTS]
    with Pool(int(__import__("os").environ.get("JOBS", "6")), maxtasksperchild=1) as pool, open(sys.argv[1], "a") as f:
        for out in pool.imap_unordered(run, jobs):
            f.write(json.dumps(out) + "\n")
            f.flush()
            print(out["graph"], out["opt"], out.get("kinds") or out.get("refused") or out.get("error"), out["seconds"],
                  flush=True)
