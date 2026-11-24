"""Check of tok.md Theorem 1 on the shipped path (master `tp.kappa`): dense Llama, tok.weight stepped alone, B = 1,
P = 32, full vocabulary, small virtual width. Off the coincidence event the held-out rows' logits must not move
along the line (exactly, up to float); the pilot then refuses or divides by a round-off. Checks, never a constant.
Usage: python exact_zero.py [--variant dense] [--virtual 2] [--seeds 0 1 2 ...]"""
import argparse, sys, time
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
p.add_argument("--virtual", type=int, default=2)
p.add_argument("--vocab", type=int, default=None)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
a = p.parse_args()
cfg = ap.proxy(a.variant)
if a.vocab:
    cfg = replace(cfg, vocab=a.vocab)
model = ap.graph_model(cfg)
data = ap.data_law(model)
rules = {n: r if n == "tok.weight" else replace(r, lr=None) for n, r in model.rules.items()}
print(f"variant={a.variant} virtual={a.virtual} vocab={cfg.vocab}", flush=True)
for seed in a.seeds:
    gen = torch.Generator().manual_seed(seed)
    batches = [kappa.probe(model.graph, model.shape.base, 1, 32, data, gen) for _ in range(2)]
    step_ids, held_ids = set(batches[0][0].flatten().tolist()), set(batches[1][0].flatten().tolist())
    shared = step_ids & held_ids
    t0 = time.time()
    try:
        line = kappa._stepped(model, "tok.weight", rules, ADAM, tuple(cfg.betas), a.virtual, seed, data, *batches)
        out = []
        for c in (1.0, 1e-2, 0.0, 1e-3, -1e-3):
            f = line.forward(c)
            out.append((c, float(f.abs().max()), float(f.pow(2).mean().sqrt())))
        print(f"seed {seed}: shared ids {len(shared)}; (c, max|logit r^0|, rms) = "
              + "; ".join(f"({c:g}, {m:.3e}, {r:.3e})" for c, m, r in out), f"[{time.time() - t0:.0f}s]", flush=True)
        del line
    except kappa.LimitRefusal as e:
        print(f"seed {seed}: shared ids {len(shared)}; LimitRefusal in the line: {str(e)[:300]}", flush=True)
    try:
        rep = kappa._run(model, "tok.weight", rules, ADAM, tuple(cfg.betas), a.virtual, seed, data, batches, None)
        print(f"   _run with its own pilot: row {rep.row} h = {rep.step:.4g} reach {rep.reach:.3g}", flush=True)
    except kappa.LimitRefusal as e:
        print(f"   _run with its own pilot: LimitRefusal: {str(e)[:300]}", flush=True)
