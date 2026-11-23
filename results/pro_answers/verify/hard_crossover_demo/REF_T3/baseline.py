"""Referee: is the 0.049 rms slope agreement on 28 matrices informative? Compare against trivial predictors."""
import json, math, sys
from collections import defaultdict
import numpy as np
C = 2/math.pi; V = 256; N0 = 32
rows = json.load(open(sys.argv[1] + "/first_step_dense_T128.json"))
cell = defaultdict(lambda: defaultdict(list))
for r in rows: cell[r["name"]][r["ratio"]].append(r)
def ip(r): return max((r["inv_p"] - 1/r["n"])/(1 + 1/r["n"]), 0.0)
def sl(v, q=(1,4,16)):
    x = np.log(q); return float(np.polyfit(x, np.log(v), 1)[0])
def law(name, q, readers_v=True, use_p=True):
    rs = cell[name][q]; r = rs[0]; p = np.mean([ip(x) for x in rs]) if use_p else 0.0
    s = np.mean([x["s"] for x in rs]); w = N0*q
    iv = 1/V if (name.endswith(("wo.weight","w2.weight")) or not readers_v) else 1/w + 1/V
    n, m = r["n"], r["m"]
    R = 1 + C*(n-1)*p + C*(m-1)*iv + C*(m-1)*(n-1)*p*iv
    return r["lr"]/w*math.sqrt(s*m*n*R)
meas, lw, lw_nov, own, lw_nop = [], [], [], [], []
names = [k for k in cell if k not in ("all","out.weight")]
for nm in sorted(names):
    meas.append(sl([np.mean([x["logits"] for x in cell[nm][q]]) for q in (1,4,16)]))
    lw.append(sl([law(nm,q) for q in (1,4,16)]))
    lw_nov.append(sl([law(nm,q,readers_v=False) for q in (1,4,16)]))
    lw_nop.append(sl([law(nm,q,use_p=False) for q in (1,4,16)]))
    own.append(sl([np.mean([x["predicted"] for x in cell[nm][q]]) for q in (1,4,16)]))
meas, lw, lw_nov, own, lw_nop = map(np.array, (meas, lw, lw_nov, own, lw_nop))
rms = lambda e: float(np.sqrt(np.mean(e**2)))
print(f"n matrices {len(meas)}; measured slope mean {meas.mean():+.3f} sd {meas.std():.3f} range {meas.min():+.3f}..{meas.max():+.3f}")
print(f"law (author's counts): rms err {rms(meas-lw):.3f} mean {np.mean(meas-lw):+.3f}")
print(f"law with V_eff=V for readers too (no structural 1/width term): rms {rms(meas-lw_nov):.3f} mean {np.mean(meas-lw_nov):+.3f}")
print(f"law with P_eff = infinity (no fan-in coherence): rms {rms(meas-lw_nop):.3f}")
print(f"constant = measured mean (oracle constant, 1 fitted number): rms {rms(meas-meas.mean()):.3f}")
print(f"constant -1/2: rms {rms(meas+0.5):.3f};  constant -0.6: rms {rms(meas+0.6):.3f}")
print(f"own action - 1/2: rms {rms(meas-(own-0.5)):.3f}")
print(f"corr(measured, law) across matrices: {np.corrcoef(meas, lw)[0,1]:+.3f}; corr(meas, own) {np.corrcoef(meas, own)[0,1]:+.3f}")
res = meas - lw
print(f"rms of (measured - law) after removing its mean: {res.std():.3f}; corr of residual-free part: law sd {lw.std():.3f}")
names_s = sorted(names)
wr = np.array([nm.endswith(("wo.weight", "w2.weight")) for nm in names_s])
for lab, msk in (("writers wo,w2 (8)", wr), ("readers q,k,v,w1,w3 (20)", ~wr)):
    print(f"{lab}: law rms {rms((meas-lw)[msk]):.3f} mean {np.mean((meas-lw)[msk]):+.3f} | oracle-constant rms {rms(meas[msk]-meas[msk].mean()):.3f} | V_eff=V law rms {rms((meas-lw_nov)[msk]):.3f}")
