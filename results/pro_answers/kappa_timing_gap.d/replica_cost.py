"""Cost of ONE kappa replica (`tp.kappa._run`, seed 0, pilot step) at the arm (d) probe, per (model, group, virtual).

    python replica_cost.py --root <checkout> --variant gdn --group out.weight --virtual 32 [--batch 1 --seq 32]
                           [--rss-cap-gb 10]

Logs phase wall times (model build, LimitModel build + init forward, backward, step, each stepped forward with its c,
the perp term), per-op seconds of the forwards split into ops downstream of the group's parameter vs the rest (the
trunk a forward-only certificate could skip for a frozen trunk), peak RSS, and the replica row or the exact refusal.
Template: the P410 referee's saturation_probe.py (origin/cl-ref-p410). Measurement only; nothing here is an input.
"""
import argparse
import json
import os
import resource
import sys
import threading
import time

p = argparse.ArgumentParser()
p.add_argument("--root", required=True)
p.add_argument("--variant", default="dense")
p.add_argument("--group", default="out.weight")
p.add_argument("--virtual", type=int, default=4)
p.add_argument("--batch", type=int, default=1)
p.add_argument("--seq", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--rss-cap-gb", type=float, default=10.0)
p.add_argument("--threads", type=int, default=0)
p.add_argument("--json", default=None)
p.add_argument("--max-forwards", type=int, default=0, help="stop after this many stepped forwards (0: run the replica)")
args = p.parse_args()
sys.path.insert(0, args.root)

import torch  # noqa: E402

if args.threads:
    torch.set_num_threads(args.threads)
T0 = time.time()
print('threads', torch.get_num_threads(), 'load1', os.getloadavg()[0], flush=True)
peak = {"gb": 0.0}
phase = {"name": "import"}
phase_peak = {}


def rss_gb():
    return int(open("/proc/self/statm").read().split()[1]) * 4096 / 2**30


def watch():
    while True:
        r = rss_gb()
        peak["gb"] = max(peak["gb"], r)
        phase_peak[phase["name"]] = max(phase_peak.get(phase["name"], 0.0), r)
        if r > args.rss_cap_gb:
            print(f"RSS CAP: {r:.2f} GB > {args.rss_cap_gb} GB in phase {phase['name']} at {time.time() - T0:.0f}s; "
                  f"killed", flush=True)
            os._exit(3)
        time.sleep(0.2)


threading.Thread(target=watch, daemon=True).start()

from experiments.demos import architecture_part as ap  # noqa: E402
from tensor_engine import ADAM  # noqa: E402
from tensor_engine.tp import kappa, program  # noqa: E402
from tensor_engine.tp.kappa import probe  # noqa: E402

timings = []        # (phase, seconds, extra)


cpu_at = {}


def cpu():
    return time.process_time()


def mark(name, t, **extra):
    timings.append(dict(phase=name, seconds=round(time.time() - t, 2), cpu_s=round(cpu() - cpu_at.get(t, cpu()), 2), rss_gb=round(rss_gb(), 2), peak_gb=round(peak["gb"], 2),
                        load1=round(os.getloadavg()[0], 2), **extra))
    print(f"[{time.time() - T0:7.1f}s] {timings[-1]}", flush=True)


t = time.time()
cpu_at[t] = cpu()
phase["name"] = "build"
cfg = ap.proxy(args.variant)
model = ap.graph_model(cfg)
mark("build_graph_model", t)

# ops downstream of the group's parameter tensor (layer-agnostic, conservative)
param_tensor = model.graph.params[args.group]
down = {param_tensor.name}
for op in model.graph.ops:      # graph.ops is topological
    if any(getattr(x, "name", None) in down for x in op.inputs):
        down.add(op.output.name)
n_ops = len(model.graph.ops)
n_down = sum(op.output.name in down for op in model.graph.ops)
print(f"{args.variant}: batch_seqs={cfg.batch_seqs} cfg.seq={cfg.seq}; run B={args.batch} P={args.seq} "
      f"virtual={args.virtual} group={args.group}; graph ops {n_ops}, downstream of the group {n_down}", flush=True)

# per-op timing of each forward pass
op_time = {"down": 0.0, "trunk": 0.0}
orig_run = program.LimitModel._run


def run(self, op, values, layer, block):
    s = time.time()
    try:
        return orig_run(self, op, values, layer, block)
    finally:
        op_time["down" if op.output.name in down else "trunk"] += time.time() - s


program.LimitModel._run = run

for name in ("forward", "backward", "step"):
    orig = getattr(program.LimitModel, name)

    def wrapped(self, *a, _orig=orig, _name=name, **k):
        s = time.time()
        cpu_at[s] = cpu()
        op_time["down"] = op_time["trunk"] = 0.0
        prev = phase["name"]
        label = _name if _name != "forward" else f"forward(step={k.get('step', a[1] if len(a) > 1 else 0)})"
        phase["name"] = label
        try:
            return _orig(self, *a, **k)
        finally:
            extra = dict(down_s=round(op_time["down"], 2), trunk_s=round(op_time["trunk"], 2)) \
                if _name == "forward" else {}
            mark(label, s, **extra)
            phase["name"] = prev
    setattr(program.LimitModel, name, wrapped)

orig_line_forward = kappa._Line.forward


class Cut(Exception):
    pass


stepped_count = [0]


def line_forward(self, c):
    if args.max_forwards and stepped_count[0] >= args.max_forwards:
        raise Cut
    stepped_count[0] += 1
    print(f"  stepped forward at c = {c:.6g}", flush=True)
    return orig_line_forward(self, c)


kappa._Line.forward = line_forward

orig_perp = kappa._perp


def perp(*a, **k):
    s = time.time()
    cpu_at[s] = cpu()
    out = orig_perp(*a, **k)
    mark("perp", s)
    return out


kappa._perp = perp

gen = torch.Generator().manual_seed(args.seed)
data = ap.data_law(model)
batches = [probe(model.graph, model.shape.base, args.batch, args.seq, data, gen) for _ in range(2)]
rules = {name: rule if name == args.group else kappa.replace(rule, lr=None) for name, rule in model.rules.items()}
result = {}
t = time.time()
cpu_at[t] = cpu()
phase["name"] = "replica"
try:
    import inspect
    sig = list(inspect.signature(kappa._run).parameters)
    if "eps" in sig:        # #430 head: eps positional before virtual
        rep = kappa._run(model, args.group, rules, ADAM, tuple(cfg.betas), cfg.eps, args.virtual, args.seed, data,
                         batches, None, cfg.weight_decay)
    elif "run" in sig:      # current: trailing Run
        rep = kappa._run(model, args.group, rules, ADAM, tuple(cfg.betas), args.virtual, args.seed, data,
                         batches, None, kappa.Run(cfg.eps, cfg.weight_decay))
    else:                   # master
        rep = kappa._run(model, args.group, rules, ADAM, tuple(cfg.betas), args.virtual, args.seed, data,
                         batches, None)
    result = dict(status="ran", row=rep.row, step=rep.step, reach=rep.reach, radial=list(rep.radial),
                  stated=[str(getattr(s, "name", s)) for s in rep.stated])
except kappa.LimitRefusal as e:
    result = dict(status="refused", refusal=str(e))
except Cut:
    result = dict(status=f"cut after {args.max_forwards} stepped forwards (timing only)")
except MemoryError as e:
    result = dict(status="MemoryError", refusal=str(e))
mark("replica_total", t)
out = dict(variant=args.variant, group=args.group, virtual=args.virtual, batch=args.batch, seq=args.seq,
           graph_ops=n_ops, downstream_ops=n_down, peak_rss_gb=round(peak["gb"], 2),
           maxrss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
           phase_peak_gb={k: round(v, 2) for k, v in phase_peak.items()}, timings=timings,
           wall_s=round(time.time() - T0, 1), **result)
print("RESULT", json.dumps(out), flush=True)
if args.json:
    with open(args.json, "w") as f:
        json.dump(out, f, indent=1)
