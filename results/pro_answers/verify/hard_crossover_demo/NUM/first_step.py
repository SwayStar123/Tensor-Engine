"""First sign step of every matrix of a release model (CPU sizes), stepped alone on the shipped path
(`validate.measure_first_step`), against P300's law A^2 = n <s> (1 + (2/pi)(n - 1)/P_eff), P_eff read from the
layer's own init kernels (input Gram S, cotangent rows d_i): 1/P_eff = mean_i d_i'S^2 d_i / (T <s> d_i'S d_i).

    python first_step.py MODEL BATCH SEQ RATIOS SEEDS OUT.json      # e.g. "llama dense" 8 16 1,2,4 0,1,2 out.json
"""
import json
import math
import sys

import torch

from experiments.release_models import release
from tensor_engine import ADAM
from tensor_engine import validate as V


def kernels(x, grad):
    """(<s>, 1/P_eff) of one use: inputs ``x`` (..., n) and output cotangents ``grad`` (..., m)."""
    X, D = x.reshape(-1, x.shape[-1]), grad.reshape(-1, grad.shape[-1])
    S = X @ X.T / X.shape[1]
    s = float(S.diagonal().mean())
    SD = S @ D                                      # column i: S d_i
    w = (D * SD).sum(0)
    keep = w > 0
    inv = float(((SD[:, keep] ** 2).sum(0) / w[keep]).mean()) / (X.shape[0] * s)
    return s, inv


def main(model_name, batch, seq, ratios, seeds, out):
    r = release(model_name, cpu=True)
    graph, d = r.traced.graph, r.derivation
    mats = {op.param.name: op for op in graph.ops
            if op.param is not None and op.inputs and op.kind == "linear" and op.output.name == op.param.name
            and r.rules[op.param.name].lr is not None and op.param.trainable}
    logits = graph.loss_inputs[0].name
    rows = []
    for ratio in ratios:
        for seed in seeds:
            kw = dict(batch=batch, seq=seq, seed=seed, base_depth=graph.base_depths, derivation=d)
            model, inputs = V._model_and_inputs(graph, ADAM, r.traced.base_sizes, {"width": ratio}, data=None,
                                                init_independent_of=("depth",), rules=r.rules, **kw)
            _, rec, _ = V._record_pass(graph, model, inputs, batch=batch, seq=seq, data=None)
            law = {}
            for name, op in mats.items():
                if op.inputs[0].name not in rec:            # a lookup: its input is ids
                    continue
                xs, ys = rec[op.inputs[0].name], rec[op.output.name]
                if len(xs) != 1 or len(ys) != 1 or xs[0].shape[-1] == 1:
                    continue
                s, inv = kernels(xs[0].detach(), ys[0].grad.detach())
                law[name] = (s, inv, xs[0].shape[-1], ys[0].shape[-1], xs[0].numel() // xs[0].shape[-1])
            del model, rec
            groups = {g: [g] for g in law} | {"all": list(r.rules)}
            m = V.measure_first_step(graph, ADAM, r.traced.base_sizes, {"width": ratio}, rules=r.rules,
                                     groups=groups, **kw)
            for name, (s, inv, n, fan_out, T) in law.items():
                lr = float(r.rules[name].lr.value(V._ratios_of({"width": ratio})))
                rows.append(dict(model=model_name, batch=batch, seq=seq, ratio=ratio, seed=seed, name=name, n=n,
                                 m=fan_out, T=T, s=s, inv_p=inv, lr=lr, change=m.changes[name][name],
                                 logits=m.changes[name][logits],
                                 predicted=lr * math.sqrt(n * s * (1 + 2 / math.pi * (n - 1) * inv))))
            rows.append(dict(model=model_name, batch=batch, seq=seq, ratio=ratio, seed=seed, name="all",
                             logits=m.changes["all"][logits]))
            print(model_name, batch, seq, ratio, seed, flush=True)
            json.dump(rows, open(out, "w"))


if __name__ == "__main__":
    a = sys.argv
    torch.set_num_threads(int(a[7]) if len(a) > 7 else 2)
    main(a[1], int(a[2]), int(a[3]), [int(x) for x in a[4].split(",")], [int(x) for x in a[5].split(",")], a[6])
