"""F200-X09b task 3 tables: width slopes (least squares of log mean over 3 seeds, and per seed) from
out/convnext_sgd_seed*.json and out/mamba_eps_seed*.json. Run: python fleet/X09b/analyze_v23.py <convnext [variant]|mamba>"""
import json
import sys

import numpy as np

OUT = __file__.rsplit("/", 1)[0] + "/out/"


def slope(xs, ys):
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def row(label, widths, per_seed):
    means = np.mean(per_seed, axis=0)
    seeds = " ".join(f"{slope(widths, ys):+.2f}" for ys in per_seed)
    print(f"{label:34} " + " ".join(f"{m:.3e}" for m in means) + f"  slope {slope(widths, means):+.2f}  (seeds {seeds})")


def convnext(variant=""):
    runs = [json.load(open(OUT + f"convnext_sgd{variant and '_' + variant}_seed{seed}.json")) for seed in (0, 1, 2)]
    widths = [int(w) for w in runs[0]]
    print(f"ConvNeXt {variant or 'shipped'}, engine SGD rules, EngineOptimizer, widths {widths}: own-update RMS "
          "(gamma: RMS, loss: value)")
    for key in ("block0.pwconv1", "block1.pwconv1", "block0.pwconv2", "block1.pwconv2", "block0.dwconv", "block1.dwconv",
                "head", "block0.gamma", "block1.gamma", "loss"):
        for step in ("5", "10", "20", "50"):
            row(f"{key} step {step}", widths, [[run[str(w)][step][key] for w in widths] for run in runs])


def mamba():
    runs = [json.load(open(OUT + f"mamba_eps_seed{seed}.json")) for seed in (0, 1, 2)]
    widths = sorted({int(key.split("|")[2]) for key in runs[0]})
    print(f"Mamba LM, engine rules, EngineOptimizer (forward check bypassed), widths {widths}: RMS entry change")
    for name in ("MUON", "ADAM"):
        for key in ("mamba.A_log", "mamba.dt_proj.bias", "mamba.conv1d.bias", "mamba.D"):
            row(f"{name} {key} |grad| step 1", widths, [[run[f"{name}|engine law|{w}"]["grad"][key] for w in widths] for run in runs])
            for mode in ("fixed 1e-8", "engine law", "base 1e-30"):
                eps = [runs[0][f"{name}|{mode}|{w}"]["eps"][key] for w in widths]
                print(f"  eps ({mode}): " + " ".join(f"{e:.2e}" for e in eps))
                for step in ("1", "10", "50"):
                    row(f"  {mode} step {step}", widths, [[run[f"{name}|{mode}|{w}"][step][key] for w in widths] for run in runs])


if __name__ == "__main__":
    {"convnext": convnext, "mamba": mamba}[sys.argv[1]](*sys.argv[2:])
