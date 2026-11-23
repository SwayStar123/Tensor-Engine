"""Matched comparison at B (argv): shipped model's direct sign action (c_torch) against the kernel-level law (c_kernel,
b_w2) on the same real windows; mean over seeds of 1/P_eff, SE over seeds."""
import json, glob, math, re, sys
import numpy as np
B = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else ""
seeds = sorted(int(re.search(r"_d(\d+)", f).group(1)) for f in glob.glob(f"c_torch_B{B}_m*_d*{tag}.json") if (tag in f) and (tag or not f.endswith("_g.json")))
tor = {s: json.load(open(glob.glob(f"c_torch_B{B}_m*_d{s}{tag}.json")[0])) for s in seeds}
ker = {s: json.load(open(f"c_kernel_win_B{B}_s{s}.json"))["res"] for s in seeds}
w2 = {}
for s in seeds:
    try:
        w2[s] = float(re.search(r"law 1/P_eff ([0-9.]+)", open(f"b_w2_B{B}_{s}.out").read()).group(1))
    except Exception:
        pass
def ms(v):
    v = np.array(v); return v.mean(), v.std(ddof=1) / math.sqrt(len(v))
print(f"B={B}, seeds {seeds}{' (Gaussian redraw)' if tag else ''}:  P_eff = 1/mean(1/P_eff);  z = (law - model)/SE of the paired difference")
pairs = [("wq", "mixer.wq", "wq"), ("wk", "mixer.wk", "wk"), ("wv", "mixer.wv", "wv"), ("wo", "mixer.wo", "wo(pair term)"),
         ("w1", "mlp.w1", "w1"), ("w3", "mlp.w3", "w3"), ("w2", "mlp.w2", None)]
for name, tk, kk in pairs:
    law = [ker[s][kk][0] for s in seeds] if kk else [w2[s] for s in seeds if s in w2]
    line = f"  {name:3s} law {1/np.mean(law):7.2f}"
    for blk in range(4):
        mod = [tor[s][f"blocks.{blk}.{tk}"] for s in seeds][:len(law)]
        d = np.array(law) - np.array(mod)
        line += f" | block {blk}: {1/np.mean(mod):6.2f} (z {d.mean()/(d.std(ddof=1)/math.sqrt(len(d))):+.1f})"
    print(line)
print("  wo one-head law", round(1 / np.mean([ker[s]["wo(one head)"][0] for s in seeds]), 2), " copy covariance", np.mean([json.load(open(f"c_kernel_win_B{B}_s{s}.json"))["copy"] for s in seeds]).round(3))
print("  head (uniform rows) model", round(1 / np.mean([tor[s]["out"] for s in seeds]), 2), "  Gaussian-row reference law", round(1 / np.mean([ker[s]["proj"][0] for s in seeds]), 2), " white", round(1 / np.mean([ker[s]["white"][0] for s in seeds]), 2))
