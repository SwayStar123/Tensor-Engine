"""P410 claim 1: one kappa-proxy run of the dense Llama source on the shipped path (`tp.kappa._stepped` -> `_run`,
lookup_dims on), logging every Gaussian product's basis growth and stopping at the first SATURATED read.

    python saturation_probe.py --batch 256 --virtual 32 [--group NAME] [--stop-on-fill]

--stop-on-fill: after the first product whose conditioning basis spans its side (fill 1), replay that same act once (the
guard is read before the product) and exit: the registered point's init forward costs hours of 16384^2 eigh's.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import torch

from experiments.demos import architecture_part as ap, plan
from tensor_engine import ADAM
from tensor_engine.parameterization import Status
from tensor_engine.tp import kappa, program
from tensor_engine.tp.gaussian import GaussianMatrix
from tensor_engine.tp.kappa import probe

p = argparse.ArgumentParser()
p.add_argument("--batch", type=int, default=256)
p.add_argument("--seq", type=int, default=32)
p.add_argument("--virtual", type=int, default=32, help="the run's virtual width (V/2 = 32 at V = 64)")
p.add_argument("--group", default=None)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--variant", default=plan.SOURCE)
p.add_argument("--stop-on-fill", action="store_true")
args = p.parse_args()

cfg = ap.proxy(args.variant)
model = ap.graph_model(cfg)
stepped = [n for n, r in model.rules.items() if r.status is Status.STEPPED]
group = args.group or stepped[0]
print(f"dense proxy: batch_seqs={cfg.batch_seqs} seq={cfg.seq}; run batch={args.batch} seq={args.seq} "
      f"virtual={args.virtual}; group={group}; stepped groups={len(stepped)}", flush=True)

class Stop(Exception):
    pass

log, t0 = [], time.time()
orig_unit = GaussianMatrix._apply_unit
def unit(self, x, parity, same, other, *a, **k):
    before = same.basis.size
    if before == 0 and x.shape[1] > x.shape[0] and not log:
        # the first product's retained rank, from the n x n Gram (the same nonzero spectrum as the m x m one it
        # eigendecomposes), at `_Basis.extend`'s cutoff: tol x the largest column moment
        t = time.time()
        w = torch.linalg.eigvalsh(x @ x.T / x.shape[0])
        cut = self.tol * float(x.pow(2).sum(0).max()) / x.shape[0]
        print(f"first product {self.source}: n={x.shape[0]} m={x.shape[1]}; cutoff {cut:.3g}; n x n Gram "
              f"eigenvalues min {float(w.min()):.4g} max {float(w.max()):.4g}; above cutoff {int((w > cut).sum())} "
              f"of n={x.shape[0]} ({time.time() - t:.0f}s)", flush=True)
    reg_before = 0 if same.regression is None else same.regression.size
    t = time.time()
    out = orig_unit(self, x, parity, same, other, *a, **k)
    n = same.basis.cols.data.shape[0]
    rec = dict(source=self.source, direction="transpose" if same is self.bwd else "forward", n=n, m=x.shape[1],
               nonzero_cols=int((x.abs().sum(0) > 0).sum()), basis=(before, same.basis.size),
               regression=(reg_before, 0 if same.regression is None else same.regression.size),
               regression_n=None if same.regression is None else same.regression.cols.data.shape[0],
               seconds=round(time.time() - t, 1),
               rss_gb=round(int(open('/proc/self/statm').read().split()[1]) * 4096 / 2**30, 2))
    log.append(rec)
    print(f"[{time.time() - t0:7.0f}s] {rec}", flush=True)
    return out
GaussianMatrix._apply_unit = unit

orig_act = program.GrownMatrix.act
def act(self, x, transpose):
    out = orig_act(self, x, transpose)
    hit = [r for r in self.read if program.SATURATED in r]
    if hit:
        g = self.gauss
        print(f"SATURATED read by act({self.key}, transpose={transpose}): basis fill fwd/bwd "
              f"{g.side_fill(False, ('basis',)):.4f}/{g.side_fill(True, ('basis',)):.4f}, regression fill "
              f"{g.side_fill(False, ('regression',)):.4f}/{g.side_fill(True, ('regression',)):.4f}; "
              f"c_in={g.c_in} c_out={g.c_out}", flush=True)
    if args.stop_on_fill and self.gauss is not None and self.gauss.side_fill(transpose, ("basis",)) >= 1:
        print(f"basis of {self.key} (transpose={transpose}) spans its side after this act; replaying the act",
              flush=True)
        orig_act(self, x, transpose)
        print(f"replay read: {sorted(self.read)}", flush=True)
        raise Stop
    return out
program.GrownMatrix.act = act

gen = torch.Generator().manual_seed(args.seed)
data = ap.data_law(model)
batches = [probe(model.graph, model.shape.base, args.batch, args.seq, data, gen) for _ in range(2)]
tokens = torch.cat([b[0] for b in batches])
print(f"tokens {tuple(tokens.shape)}, distinct ids {len(torch.unique(tokens))}", flush=True)
rules = {name: rule if name == group else kappa.replace(rule, lr=None) for name, rule in model.rules.items()}
try:
    rep = kappa._run(model, group, rules, ADAM, tuple(cfg.betas), cfg.eps, args.virtual, args.seed, data, batches,
                     None, cfg.weight_decay)
    print("replica row:", rep.row)
except Stop:
    print("stopped after the replay")
except kappa.LimitRefusal as e:
    print("LimitRefusal:", e)
grow = {}
for r in log:
    key = (r["source"], r["direction"])
    grow.setdefault(key, [r["n"], 0, 0])
    grow[key][1] = max(grow[key][1], r["basis"][1])
    grow[key][2] += 1
print("per (matrix, side): n, final basis, applications, basis/(columns per application)")
for k, (n, s, c) in sorted(grow.items()):
    print(k, n, s, c, round(s / (2 * args.batch * args.seq), 2))
