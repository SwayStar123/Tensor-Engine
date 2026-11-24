"""Referee1: drive master's shipped `tp.kappa._run` (arm (d) path, as map/instrument.py) on probe batches whose
held-out row is forced id-disjoint from the step row ("disjoint") or forced to share one id ("coinc": held position p
set to step position q's id). Prints one JSON line per replica: [a_h, b_h, a_h/2, b_h/2], h, reach, controls.
Usage: python engine_rows.py --variant dense --group out.weight --virtual 1 --vocab 512 --mode disjoint --seeds 0-7"""
import argparse, json, resource, sys, time
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import torch
torch.set_num_threads(1)
from experiments.demos import architecture_part as ap
from tensor_engine import ADAM
from tensor_engine.tp import kappa

p = argparse.ArgumentParser()
p.add_argument("--variant", default="dense")
p.add_argument("--group", default="out.weight")
p.add_argument("--virtual", type=int, default=1)
p.add_argument("--vocab", type=int, default=512)
p.add_argument("--mode", default="disjoint", choices=["disjoint", "coinc", "raw"])
p.add_argument("--seeds", default="0-3")
p.add_argument("--step", type=float, default=None)
a = p.parse_args()
lo, hi = map(int, a.seeds.split("-"))
cfg = ap.proxy(a.variant)
if a.vocab:
    cfg = replace(cfg, vocab=a.vocab)
model = ap.graph_model(cfg)
data = ap.data_law(model)
rules = {n: r if n == a.group else replace(r, lr=None) for n, r in model.rules.items()}
for seed in range(lo, hi + 1):
    gen = torch.Generator().manual_seed(seed)
    step_b = kappa.probe(model.graph, model.shape.base, 1, 32, data, gen)
    held_b = kappa.probe(model.graph, model.shape.base, 1, 32, data, gen)
    s_ids, h_ids = step_b[0], held_b[0].clone()
    if a.mode != "raw":
        sset = set(s_ids.reshape(-1).tolist())
        g2 = torch.Generator().manual_seed(10_000 + seed)
        for j in range(h_ids.shape[1]):       # resample held ids until none is a step id
            while int(h_ids[0, j]) in sset:
                h_ids[0, j] = int(torch.randint(0, cfg.vocab, (1,), generator=g2))
        if a.mode == "coinc":                 # one cross-row coincidence: held position p = step position q
            pq = torch.randint(0, 32, (2,), generator=g2)
            h_ids[0, int(pq[0])] = s_ids[0, int(pq[1])]
    held_b = (h_ids, held_b[1], held_b[2])
    batches = [step_b, held_b]
    shared = len(set(s_ids.reshape(-1).tolist()) & set(h_ids.reshape(-1).tolist()))
    ctrl = kappa._controls(model.graph, model.shape.base, data, batches).tolist()
    t0 = time.time()
    try:
        rep = kappa._run(model, a.group, rules, ADAM, tuple(cfg.betas), a.virtual, seed, data, batches, a.step)
        out = dict(row=rep.row, h=rep.step, reach=rep.reach)
    except kappa.LimitRefusal as e:
        out = dict(refusal=str(e)[:300])
    print(json.dumps(dict(variant=a.variant, group=a.group, virtual=a.virtual, vocab=cfg.vocab, mode=a.mode, seed=seed,
                          shared_ids=shared, D=len(torch.unique(step_b[1])), controls=ctrl, secs=round(time.time() - t0, 1),
                          rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2), **out)), flush=True)
