"""Rendered init of the demo's dense Engine arm (arms.build, plan.config("dense","engine")) at width 256, depth 4,
head dim 64: per-parameter std against the torch-default std 1/sqrt(3 fan_in) (N(0,1) for the embedding).
Deviation (memory): vocab VOC (argv), seq 128, trace check off, as round 1's TRAIN/common.py."""
import sys, math, os, resource
resource.setrlimit(resource.RLIMIT_AS, (int(3.0 * 2**30), int(3.0 * 2**30)))
sys.path.insert(0, "/home/user/Tensor-Engine")
import torch
torch.set_num_threads(1)
from experiments.demos import plan
from experiments.release import arms
from experiments.release.config import RunConfig
_trace = arms.trace
arms.trace = lambda *a, **k: _trace(*a, **{**k, "check": False})
VOC, SEQ = int(sys.argv[1]), 128
c = plan.config("dense", "engine", 256, -8, 0)
print({k: v for k, v in c.items() if k not in ("name",)})
tok = 16 * 8 * SEQ
c.update(seq=SEQ, vocab=VOC, batch_seqs=8, tokens=tok, micro_seqs=8, compile=False,
         reference={"batch_seqs": 8, "tokens": tok, "trace_seqs": 1}, name="r3")
model, groups, info = arms.build(RunConfig(**c), fast=True)
for n, p in model.named_parameters():
    if p.dim() == 2:
        d = 1.0 if n.startswith("tok") else 1 / math.sqrt(3 * p.shape[1])
        print(f"{n:32s} {tuple(p.shape)} std {p.std().item():.5f} torch-default {d:.5f} ratio {p.std().item()/d:.3f} kurt {((p-p.mean())**4).mean().item()/p.var().item()**2:.2f}")
    else:
        print(f"{n:32s} {tuple(p.shape)} mean {p.mean().item():.4f}")
torch.save({n: p.std().item() for n, p in model.named_parameters()}, "engine_init_std.pt")
