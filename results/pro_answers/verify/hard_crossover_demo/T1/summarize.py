"""Seed means of init_kernels rows: P_eff (split-half estimate, direct sign step) by matrix kind, block and batch."""
import glob, json, sys, collections
import numpy as np
pat = sys.argv[1]
rows = [r for f in sorted(glob.glob(pat)) for r in json.load(open(f))]
seeds = sorted({r["seed"] for r in rows})
print(f"{pat}: seeds {seeds}; harmonic means over seeds of P_eff (mean of 1/P_eff), est = split-half, dir = direct sign step")
keys = ["wq", "wk", "wv", "w1", "w3", "w2", "wo"]
for b in sorted({r["batch"] for r in rows}):
    print(f" batch {b}")
    for k in keys:
        line = f"  {k:3s}"
        for blk in range(4):
            sel = [r for r in rows if r["batch"] == b and r["name"].endswith(k) and f".{blk}." in r["name"]]
            est, dr = np.mean([r["inv_p"] for r in sel]), np.mean([r["inv_direct"] for r in sel])
            sd = np.std([r["inv_direct"] for r in sel], ddof=1) / np.sqrt(len(sel)) if len(sel) > 1 else 0
            line += f" | blk{blk} est {1/est:8.1f} dir {1/dr:8.1f} (+-{100*sd/dr:3.0f}%) cot {np.mean([r['cot_mean_share'] for r in sel]):.1e}"
        print(line)
    sel = [r for r in rows if r["batch"] == b and r["name"] == "out"]
    f = lambda key: 1 / np.mean([r[key] for r in sel if key in r]) if any(key in r for r in sel) else float("nan")
    print(f"  out est {f('inv_p'):.1f} dir {f('inv_direct'):.1f} absent est {f('inv_p_absent'):.1f} dir {f('inv_direct_absent'):.1f} present est {f('inv_p_present'):.1f} "
          f"dir {f('inv_direct_present'):.1f} present_frac {np.mean([r['present_frac'] for r in sel]):.3f} 1S1/P {np.mean([r['one_S_one'] for r in sel]):.2f} "
          f"within {np.mean([r['within'] for r in sel]):.2e} cross {np.mean([r['cross'] for r in sel]):.2e}")
    sel = [r for r in rows if r["batch"] == b and r["name"].endswith("wo")]
    print(f"  wo input: s {np.mean([r['s'] for r in sel]):.5f} within {np.mean([r['within'] for r in sel]):.2e} cross {np.mean([r['cross'] for r in sel]):.2e}")
