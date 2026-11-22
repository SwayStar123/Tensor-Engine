"""Sizes of every `_solve_axis` call of the Llama dense release derivation (read-only import, runtime wrappers only)."""
import sys, time, json, os, resource
os.environ.setdefault("OMP_NUM_THREADS", "1")
pass
sys.path.insert(0, "/home/user/Tensor-Engine")
import torch
torch.set_num_threads(1)
from tensor_engine import solve, lp, desiderata

calls, counts = [], dict(lexmax=0, lp=0, split=0)
orig_axis, orig_lex, orig_max, orig_split = solve._solve_axis_unlogged, solve._lexicographic_max, lp.Polyhedron.maximize, desiderata.split

def axis(rows, variables, order, axis_, pinned, desiderata_=()):
    before = dict(counts)
    t = time.time()
    try:
        out = orig_axis(rows, variables, order, axis_, pinned, desiderata_)
        status = "ok"
    except Exception as e:
        status = type(e).__name__
        raise
    finally:
        calls.append(dict(axis=str(axis_), variables=len(variables), rows=len(rows), order=len(order), pinned=len(pinned),
                          desiderata=len(desiderata_), disjunctions=sum(1 for d in desiderata_ if len(d.alternatives) > 1),
                          arms=[len(d.alternatives) for d in desiderata_ if len(d.alternatives) > 1],
                          lexmax=counts["lexmax"] - before["lexmax"], lps=counts["lp"] - before["lp"],
                          split_nodes=counts["split"] - before["split"], sec=round(time.time() - t, 3), status=status))
    return out

def lex(*a, **k):
    counts["lexmax"] += 1
    return orig_lex(*a, **k)

def maxi(self, *a, **k):
    counts["lp"] += 1
    return orig_max(self, *a, **k)

def split(*a, **k):
    counts["split"] += 1
    return orig_split(*a, **k)

solve._solve_axis_unlogged, solve._lexicographic_max, lp.Polyhedron.maximize, desiderata.split = axis, lex, maxi, split
from experiments.demos.predictions import TRACE_SEQ, proxy_config
from experiments.release import arms
t = time.time()
from dataclasses import replace
cfg = proxy_config(sys.argv[1] if len(sys.argv) > 1 else "dense", seq=TRACE_SEQ)
VOCAB = int(sys.argv[2]) if len(sys.argv) > 2 else cfg.vocab     # vocab is not a traced axis; smaller fits the memory cap
cfg = replace(cfg, vocab=VOCAB)
traced, d, rules = arms.derived(cfg)
out = dict(vocab=VOCAB, seconds=round(time.time() - t, 1), calls=calls, totals=counts, rules=len(rules), stated=len(d.stated),
           maxrss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "llama_sizes.json"), "w"))
big = max(calls, key=lambda c: c["variables"] * c["rows"])
print("derive s", out["seconds"], "axis calls", len(calls), "totals", counts, "rules", len(rules), "stated", len(d.stated), "maxrss GB", out["maxrss_gb"])
print("largest", big)
