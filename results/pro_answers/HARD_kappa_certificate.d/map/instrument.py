"""Instrument one master `tp.kappa._run` replica (arm (d)'s path: `architecture_part.graph_model`, Zipf targets,
ADAM, betas (0.9, 0.95)) and log, per phase (init forward, backward, step, each `_Line.forward(c)`), every Gaussian
product: matrix, side (forward W x / transpose W^T y), side particle counts, columns m, conditioning-basis size
before/after, whether the product was a verbatim replay of an earlier init-forward vector (`repeat_controls`), whether a
Z-dot regression ran and was nonzero; plus every explicit Adam step's gradient exponent vs eps, and the LimitModel's
parameter kinds. Usage: python instrument.py --variant dense --group out.weight --virtual 2 [--vocab 512]"""
import argparse, collections, resource, sys, time
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import torch
torch.set_num_threads(1)
from experiments.demos import architecture_part as ap
from tensor_engine import ADAM
from tensor_engine.parameterization import Status
from tensor_engine.tp import kappa, program, updates, gaussian
from tensor_engine.tp.gaussian import GaussianMatrix
from tensor_engine.tp.program import GrownMatrix, GroupedMatrix, LimitModel
from tensor_engine.tp.tape import Node

p = argparse.ArgumentParser()
p.add_argument("--variant", default="dense")
p.add_argument("--group", default="out.weight")
p.add_argument("--virtual", type=int, default=2)
p.add_argument("--batch", type=int, default=1)
p.add_argument("--seq", type=int, default=32)
p.add_argument("--vocab", type=int, default=None)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--step", type=float, default=None, help="skip the pilot: use this h")
p.add_argument("--quiet", action="store_true")
a = p.parse_args()

cfg = ap.proxy(a.variant)
if a.vocab:
    cfg = replace(cfg, vocab=a.vocab)
model = ap.graph_model(cfg)
data = ap.data_law(model)
print(f"variant={a.variant} group={a.group} virtual={a.virtual} B={a.batch} P={a.seq} vocab={cfg.vocab} "
      f"betas={cfg.betas}", flush=True)

PHASE = ["setup"]
EVENTS = []
def phase(name):
    PHASE[0] = name
    if not a.quiet:
        print(f"--- phase {name} (t={time.time() - T0:.0f}s, maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB)", flush=True)

orig_forward = LimitModel.forward
COUNT = collections.Counter()
def forward(self, tokens, step=0, inputs=None, **k):
    if not PHASE[0].startswith("line"):
        COUNT["forward"] += 1
        phase(f"forward step={step} #{COUNT['forward']}")
    return orig_forward(self, tokens, step=step, inputs=inputs, **k)
LimitModel.forward = forward
orig_backward = LimitModel.backward
def backward(self, *args, **k):
    phase("backward")
    return orig_backward(self, *args, **k)
LimitModel.backward = backward
orig_step = LimitModel.step
def step(self, t):
    phase(f"step {t}")
    LIMIT[0] = self
    return orig_step(self, t)
LimitModel.step = step
LIMIT = [None]
orig_line_forward = kappa._Line.forward
def line_forward(self, c):
    phase(f"line c={c:+.4g}")
    return orig_line_forward(self, c)
kappa._Line.forward = line_forward

orig_unit = GaussianMatrix._apply_unit
orig_zdot = GaussianMatrix._zdot
ZD = {}
def zdot(self, x, parity, same, other, direction, application):
    out = orig_zdot(self, x, parity, same, other, direction, application)
    ZD["last"] = (out[0] is not None, None if same.regression is None else same.regression.size)
    return out
GaussianMatrix._zdot = zdot
def unit(self, x, parity, same, other, *args, **k):
    before = same.basis.size
    repeated = any(prev.shape == x.shape and pp == gaussian.Parity.of(parity) and torch.equal(prev, x)
                   for prev, pp, _ in same.repeat_controls)
    ZD.pop("last", None)
    out = orig_unit(self, x, parity, same, other, *args, **k)
    zran, regsize = ZD.get("last", (None, None))
    direction = "W^T" if same is self.bwd else "W"
    ev = dict(phase=PHASE[0], source=self.source, side=direction, n_in=x.shape[0], n_out=same.leaves.data.shape[0],
              m=x.shape[1], basis=(before, same.basis.size), repeated=repeated, other=bool(other),
              zdot=zran, reg=regsize, controls=same.controls)
    EVENTS.append(ev)
    return out
GaussianMatrix._apply_unit = unit

ADAMLOG = []
orig_push = updates.AdamRunning.push
def push(self, g, e):
    out = orig_push(self, g, e)
    if self.t == 1:
        ADAMLOG.append((PHASE[0], None if g is None else tuple(g.shape), e, None if self.eps is None else
                        (self.eps.coef, self.eps.exp), sorted(out) if out else None))
    return out
updates.AdamRunning.push = push

gen = torch.Generator().manual_seed(a.seed)
batches = [kappa.probe(model.graph, model.shape.base, a.batch, a.seq, data, gen) for _ in range(2)]
rules = {n: r if n == a.group else replace(r, lr=None) for n, r in model.rules.items()}
T0 = time.time()
try:
    rep = kappa._run(model, a.group, rules, ADAM, tuple(cfg.betas), a.virtual, a.seed, data, batches, a.step)
    print("replica row [a_h, b_h, a_h/2, b_h/2]:", rep.row, "h =", rep.step, "reach", rep.reach)
    print("stated:", [s.name for s in rep.stated])
except kappa.LimitRefusal as e:
    print("LimitRefusal:", e)
print(f"elapsed {time.time() - T0:.0f}s, maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB")

lim = LIMIT[0]
if lim is not None:
    print("== layout: growing dims' particles at this virtual")
    for d in lim.graph.dims.values():
        print(f"  {d.name}: base {lim.layout.base[d.name]} grows={lim.layout.grows(d)} vsize={lim.layout.vsize(d)}")
    print("== parameters (kind, init scale coef*r^exp incl. multiplier, lr, eps, mult)")
    for key, prm in lim.params.items():
        name = key.rsplit("__", 1)[0]
        h = lim.hyper[name]
        kind = ("GroupedMatrix" if isinstance(prm, GroupedMatrix) else "GrownMatrix" if isinstance(prm, GrownMatrix)
                else f"explicit {tuple(prm.shape)} axes={[getattr(x, 'name', x) for x in prm.axes]}")
        print(f"  {key}: {kind}; init {lim.init[name]}; lr {h.lr}; eps {h.eps}; mult {h.mult}; "
              f"stepped={h.transform is not None}")
print("== explicit/grown Adam first pushes (phase, grad shape, grad exponent e, eps (coef, exp), step orders)")
for row in ADAMLOG:
    print("  ", row)
print("== Gaussian products in order")
for ev in EVENTS:
    if not a.quiet:
        print("  ", ev)
print("== summary per (phase class, matrix, side): count, columns per product, basis before->after, repeats, zdot")
summ = collections.OrderedDict()
for ev in EVENTS:
    ph = ev["phase"].split(" #")[0]
    if ph.startswith("line"):
        ph = "line"
    key = (ph, ev["source"], ev["side"])
    s = summ.setdefault(key, dict(count=0, m=set(), n=(ev["n_in"], ev["n_out"]), basis0=ev["basis"][0], basis1=0,
                                  repeated=0, zdot_nonzero=0, other=0))
    s["count"] += 1
    s["m"].add(ev["m"])
    s["basis1"] = ev["basis"][1]
    s["repeated"] += ev["repeated"]
    s["zdot_nonzero"] += bool(ev["zdot"])
    s["other"] += ev["other"]
for k, s in summ.items():
    print("  ", k, s)
