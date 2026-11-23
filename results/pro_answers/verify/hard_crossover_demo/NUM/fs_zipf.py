"""`first_step.py` (diagnosis, unchanged in its readings) under a declared token law: LAW "uniform" (unchanged: uniform
ids, uniform random targets) or "zipfS-next" (ids iid Zipf(S) over the vocab, the target at position p the stream's
next token: ids[p+1], the last one a fresh Zipf draw). The law is put in by wrapping `validate.draw_inputs` /
`validate.draw_targets` (both the kernel-reading pass and `measure_first_step` call them, with the same RNG state).
Also records each batch's token stats.

    python fs_zipf.py MODEL BATCH SEQ RATIOS SEEDS LAW OUT.json [THREADS]
"""
import json
import math
import sys

import numpy as np
import torch

from experiments.release_models import release
from tensor_engine import ADAM
from tensor_engine import validate as V
from tensor_engine.graph import ONE_HOT

from first_step import kernels

_draw_inputs, STATE = V.draw_inputs, {}


def install(law):
    if law == "uniform":
        return
    s = float(law[4:].split("-")[0])

    def draw_inputs(model, batch, T, data=None):
        graph = model.graph
        names = [n for n, t in graph.tensors.items() if t.producer is None and t.encoding == ONE_HOT]
        assert len(names) == 1, names
        size = model.shape.size(graph, graph.tensors[names[0]].dims[0].name)
        p = torch.arange(1, size + 1, dtype=torch.float64) ** -s
        p /= p.sum()
        law_data = type("Law", (), {"tokens": p, "targets": None})()
        inputs = _draw_inputs(model, batch, T, law_data)
        ids = inputs[names[0]].argmax(-1)
        extra = torch.multinomial(p, ids.shape[0], True).view(-1, 1)
        STATE["targets"] = torch.cat([ids[:, 1:], extra], 1)
        STATE["ids"] = ids
        return inputs

    def draw_targets(data, batch, seq, classes):
        t = STATE["targets"]
        assert t.shape == (batch, seq), (t.shape, batch, seq)
        return t.clone()
    V.draw_inputs, V.draw_targets = draw_inputs, draw_targets


def stats(t):
    c = np.bincount(t.reshape(-1).numpy()).astype(float)
    P = c.sum()
    return dict(P=int(P), c2=float((c ** 2).sum() / P ** 2), c3=float((c ** 3).sum() / (P * (c ** 2).sum())),
                distinct=int((c > 0).sum()))


def main(model_name, batch, seq, ratios, seeds, law, out):
    install(law)
    r = release(model_name, cpu=True)
    graph, d = r.traced.graph, r.derivation
    mats = {op.param.name: op for op in graph.ops
            if op.param is not None and op.inputs and op.kind == "linear" and op.output.name == op.param.name
            and r.rules[op.param.name].lr is not None and op.param.trainable}
    logits = graph.loss_inputs[0].name
    try:
        rows = json.load(open(out))
    except FileNotFoundError:
        rows = []
    done = {(x["ratio"], x["seed"]) for x in rows if x["name"] == "all"}
    for ratio in ratios:
        for seed in seeds:
            if (ratio, seed) in done:
                continue
            kw = dict(batch=batch, seq=seq, seed=seed, base_depth=graph.base_depths, derivation=d)
            model, inputs = V._model_and_inputs(graph, ADAM, r.traced.base_sizes, {"width": ratio}, data=None,
                                                init_independent_of=("depth",), rules=r.rules, **kw)
            _, rec, _ = V._record_pass(graph, model, inputs, batch=batch, seq=seq, data=None)
            st = None if law == "uniform" else dict(ids=stats(STATE["ids"]), targets=stats(STATE["targets"]))
            ids_first = None if law == "uniform" else STATE["ids"].clone()
            law_rows = {}
            for name, op in mats.items():
                if op.inputs[0].name not in rec:
                    continue
                xs, ys = rec[op.inputs[0].name], rec[op.output.name]
                if len(xs) != 1 or len(ys) != 1 or xs[0].shape[-1] == 1:
                    continue
                s, inv = kernels(xs[0].detach(), ys[0].grad.detach())
                law_rows[name] = (s, inv, xs[0].shape[-1], ys[0].shape[-1], xs[0].numel() // xs[0].shape[-1])
            del model, rec
            groups = {g: [g] for g in law_rows} | {"all": list(r.rules)}
            m = V.measure_first_step(graph, ADAM, r.traced.base_sizes, {"width": ratio}, rules=r.rules,
                                     groups=groups, **kw)
            if ids_first is not None:
                assert torch.equal(ids_first, STATE["ids"]), "the two passes drew different batches"
            for name, (s, inv, n, fan_out, T) in law_rows.items():
                lr = float(r.rules[name].lr.value(V._ratios_of({"width": ratio})))
                rows.append(dict(model=model_name, law=law, batch=batch, seq=seq, ratio=ratio, seed=seed, name=name,
                                 n=n, m=fan_out, T=T, s=s, inv_p=inv, lr=lr, change=m.changes[name][name],
                                 logits=m.changes[name][logits],
                                 predicted=lr * math.sqrt(n * s * (1 + 2 / math.pi * (n - 1) * inv))))
            rows.append(dict(model=model_name, law=law, batch=batch, seq=seq, ratio=ratio, seed=seed, name="all",
                             logits=m.changes["all"][logits], stats=st))
            print(model_name, law, batch, seq, ratio, seed, flush=True)
            json.dump(rows, open(out, "w"))


if __name__ == "__main__":
    a = sys.argv
    torch.set_num_threads(int(a[8]) if len(a) > 8 else 2)
    main(a[1], int(a[2]), int(a[3]), [int(x) for x in a[4].split(",")], [int(x) for x in a[5].split(",")], a[6], a[7])
