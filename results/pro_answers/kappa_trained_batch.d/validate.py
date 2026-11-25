"""Validation: the Gram recursion + closed forms against the engine's `tp.kappa.first_steps` on the same batches.

Dense proxy at vocabulary ``vocab`` (the most frequent FineWeb-Edu ids, renormalised: `DataLaw.from_counts`), the
trained run's eps and weight decay, B step and B held rows of 32 positions; per replica seed the engine's two probe
batches (`tp.kappa.probe` on Generator(seed)) are re-drawn and evaluated here.

    python validate.py --batch 1 --replicas 6 --virtual 64 --samples 2048 --out runs/val_b1.json
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[2]))
from experiments.demos import architecture_part   # noqa: E402
from tensor_engine import ADAM   # noqa: E402
from tensor_engine.assumptions import DataLaw   # noqa: E402
from tensor_engine.tp.kappa import first_steps, probe   # noqa: E402

import run_batch   # noqa: E402
from gram import DenseRecursion, law_from_base   # noqa: E402

GROUPS = ("out.weight", "norm.weight")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--replicas", type=int, default=6)
    p.add_argument("--virtual", type=int, default=64)
    p.add_argument("--samples", type=int, default=2048)
    p.add_argument("--vocab", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wd", type=float, help="weight decay in place of the run's (the decay check)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    counts = np.sort(np.load(HERE / "data" / "counts.npy"))[::-1][:a.vocab]
    data = DataLaw.from_counts(tokens=[int(c) for c in counts])
    cfg = replace(architecture_part.proxy("dense"), vocab=a.vocab)
    model = architecture_part.graph_model(cfg)
    run = architecture_part.run(cfg)
    if a.wd is not None:
        run = replace(run, weight_decay=a.wd)
    t0 = time.time()
    found = first_steps(model, ADAM, betas=tuple(cfg.betas), batch=a.batch, seq_len=cfg.seq, data=data, run=run,
                        replicas=a.replicas, virtual=a.virtual, seed=a.seed, groups=set(GROUPS))
    engine_s = time.time() - t0
    base = {"base": {k: float(v) for k, v in model.base_init.items()}, "eps": run.eps,
            "weight_decay": run.weight_decay}
    const = run_batch.constants(base)
    law = torch.tensor(data.targets, dtype=torch.float64)
    recursion = DenseRecursion(law_from_base(base["base"], run_batch.WIDTH, run_batch.DEPTH, run_batch.HIDDEN),
                               a.samples)
    mine = []
    t0 = time.time()
    for r in range(a.seed, a.seed + a.replicas):
        gen = torch.Generator().manual_seed(r)
        (ids_s, y_s, _), (ids_h, _, _) = [probe(model.graph, model.shape.base, a.batch, cfg.seq, data, gen)
                                          for _ in range(2)]
        res, _ = run_batch.evaluate(ids_s, y_s, ids_h, law, recursion, const, torch.Generator().manual_seed(10 ** 6 + r))
        mine.append({"a_out": float(res["a_out"].mean()), "b_out": float(res["b_out"].mean()),
                     "a_norm": float(res["a_norm"].mean()),
                     "b_norm": float((res["b_norm_coh"] + res["b_perp"]).mean())})
    out = {"batch": a.batch, "replicas": a.replicas, "virtual": a.virtual, "samples": a.samples, "vocab": a.vocab,
           "engine_s": engine_s, "mine_s": time.time() - t0, "mine": mine, "engine": {}}
    for g in GROUPS:
        f = found[g]
        est = getattr(f, "estimate", f)
        if not hasattr(est, "replicas"):
            out["engine"][g] = {"why": str(f)}
            continue
        x = est.replicas
        rich = [((4 * x[:, 4 * i + 2] - x[:, 4 * i]) / 3).tolist() for i in range(3)]        # a per width V/2, V, 2V
        richb = [((4 * x[:, 4 * i + 3] - x[:, 4 * i + 1]) / 3).tolist() for i in range(3)]
        out["engine"][g] = {"a": est.a, "a_se": est.a_se, "a_error": est.a_error, "b": est.b, "b_se": est.b_se,
                            "kappa": est.kappa, "error": est.error, "a_rep": rich, "b_rep": richb,
                            "status": type(f).__name__}
    Path(a.out).write_text(json.dumps(out, indent=1))
    for g, key in (("out.weight", "out"), ("norm.weight", "norm")):
        e = out["engine"][g]
        if "a_rep" in e:
            for i, m in enumerate(mine):
                print(f"{g} seed {a.seed + i}: a engine(2V) {e['a_rep'][2][i]:.5g} (V {e['a_rep'][1][i]:.5g}, V/2 "
                      f"{e['a_rep'][0][i]:.5g}) mine {m['a_' + key]:.5g} | b engine {e['b_rep'][2][i]:.5g} "
                      f"(V {e['b_rep'][1][i]:.5g}) mine {m['b_' + key]:.5g}", flush=True)
    print(f"engine {engine_s:.0f} s, mine {out['mine_s']:.0f} s")


if __name__ == "__main__":
    main()
