import sys, torch, numpy as np
sys.path.insert(0, "/home/user/pr283")
import experiments.sgd_onset_check as S
from tensor_engine import SGD, derive_for, parameterize
from tensor_engine.model_zoo import models as M
from tensor_engine.validate import at_measurement
torch.set_num_threads(1)
cases = {"transformer": (M.transformer, S.BASE, {}),
         "deep_transformer_qknorm": (lambda: M.deep_transformer(), S.BASE, {"stream": 2}),
         "mlp2": (lambda: M.mlp(2), {"in": 16, "hidden": 16, "out": 8}, {})}
which, lr, steps = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
make, base, depth = cases[which]
S.BASE = base
d = derive_for(at_measurement(make(), base, depth, batch=8, seq=16 if which != "mlp2" else 4), SGD)
rules = parameterize(d, SGD)
pred = S.predicted(d, SGD, rules, steps)
ratios = [1, 2, 4, 8, 16, 32] if which != "deep_transformer_qknorm" else [1, 2, 4, 8, 16]
sl = S.measured(d, SGD, rules, ratios, 3, steps, lr, 8, 16 if which != "mlp2" else 4)
worst = []
print(which, "lr", lr, "issues", len(d.issues))
for name, br in pred.items():
    if name not in sl: continue
    row = []
    for k, (lo, hi) in enumerate(br):
        m, s = sl[name][:, k].mean(), sl[name][:, k].std(ddof=1)
        top = max(lo, hi)
        row.append(f"[{lo:+.2f},{hi:+.2f}] {m:+.3f}+-{s:.3f}{' OVER' if m - top > max(3*s/np.sqrt(3), 0.1) else ''}")
        worst.append((m - top, name, k + 1, s))
    print(f"{name:10} " + " | ".join(row))
worst.sort(reverse=True)
print("largest excess over upper bracket:", [(round(a, 3), n, k, round(s, 3)) for a, n, k, s in worst[:5]])
