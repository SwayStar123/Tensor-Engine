"""Each stepped group's first step alone, and all groups' together, read at chosen tensors (the logits always): the
change's RMS per unit base lr on the shipped path (`validate.measure_first_step`).

    python watch.py MODEL BATCH SEQ RATIOS SEEDS BASE_EPS OUT.json THREADS [NAME_PART,...]

BASE_EPS: "default" (negligible) or a float (conformance runs BASE_EPS / seq = 1e-4 / 16).
"""
import json
import sys

import torch

from experiments.release_models import release
from tensor_engine import ADAM
from tensor_engine import validate as V
from tensor_engine.torch_optim import DEFAULT_EPS


def main(model_name, batch, seq, ratios, seeds, eps, out, parts):
    r = release(model_name, cpu=True)
    graph, d = r.traced.graph, r.derivation
    stepped = [name for name, rule in r.rules.items() if rule.lr is not None and graph.params[name].trainable]
    logits = graph.loss_inputs[0].name
    watched = [logits] + [t for t in graph.tensors if any(part in t for part in parts)]
    rows = []
    for ratio in ratios:
        for seed in seeds:
            m = V.measure_first_step(graph, ADAM, r.traced.base_sizes, {"width": ratio}, batch=batch, seq=seq,
                                     seed=seed, base_depth=graph.base_depths, derivation=d, rules=r.rules,
                                     base_eps=eps, groups={g: [g] for g in stepped} | {"all": stepped})
            for group, changes in m.changes.items():
                rows.append(dict(model=model_name, batch=batch, seq=seq, ratio=ratio, seed=seed, group=group,
                                 eps=eps, changes={t: changes[t] for t in watched if t in changes}))
            print(model_name, batch, seq, ratio, seed, flush=True)
            json.dump(rows, open(out, "w"))


if __name__ == "__main__":
    a = sys.argv
    torch.set_num_threads(int(a[8]))
    main(a[1], int(a[2]), int(a[3]), [int(x) for x in a[4].split(",")], [int(x) for x in a[5].split(",")],
         DEFAULT_EPS if a[6] == "default" else float(a[6]), a[7], a[9].split(",") if len(a) > 9 else [])
