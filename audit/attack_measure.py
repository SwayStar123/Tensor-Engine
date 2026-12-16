"""Init RMS of each tensor in the SHIPPED executor (GraphModel) across width ratios and seeds, against the engine's forward
exponent along width. Usage: attack_measure.py NAME [NAME...] (attack graphs, or `gpt`)."""
import math
import sys

import numpy as np
import torch

sys.path.insert(0, "audit")
import attack_cancel, attack_ops  # noqa: E402
from tensor_engine import ADAM, derive_for, parameterize  # noqa: E402
from tensor_engine.model_zoo.models import gpt  # noqa: E402
from tensor_engine.torch_model import GraphModel, Shape  # noqa: E402
from tensor_engine.validate import _ratios_of  # noqa: E402

G = {**attack_cancel.GRAPHS, **attack_ops.GRAPHS, "gpt": gpt}
RATIOS, SEEDS = (1, 2, 4, 8), (0, 1, 2)
GPT_BASE = {"vocab": 64, "ctx": 8, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}


def measure(name):
    g = G[name]()
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    base = GPT_BASE if name == "gpt" else {k: (64 if k == "vocab" else 16) for k in g.dims}
    rms = {}
    for r in RATIOS:
        for seed in SEEDS:
            torch.manual_seed(seed)
            m = GraphModel(g, d, rules, Shape(base, _ratios_of({"width": float(r)}), {})).double()
            vocab = base["vocab"]
            tokens = torch.randint(0, vocab, (8, base.get("ctx", 8)))
            with torch.no_grad():
                _, rec = m(tokens, record=True)
            for t, vals in rec.items():
                for layer, v in enumerate(vals if isinstance(vals, list) else [vals]):
                    rms.setdefault((t, layer), {}).setdefault(r, []).append(float(v.double().pow(2).mean().sqrt()))
    print(f"[{name}] width slope of init RMS (log2 fit over ratios {RATIOS}, {len(SEEDS)} seeds) vs engine forward")
    for (t, layer), by in rms.items():
        xs = np.log2([r for r in RATIOS for _ in by[r]])
        ys = np.log2([max(v, 1e-300) for r in RATIOS for v in by[r]])
        slope = np.polyfit(xs, ys, 1)[0]
        eng = d.forward.get(t)
        print(f"  {t}[{layer}]: measured slope {slope:+.3f}  rms@r1 {np.mean(by[RATIOS[0]]):.3g} "
              f"rms@r8 {np.mean(by[RATIOS[-1]]):.3g}   engine {eng}")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        measure(n)
