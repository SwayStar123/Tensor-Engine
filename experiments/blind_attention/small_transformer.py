"""A one-block pre-norm transformer (`model_zoo.transformer`, cross-entropy on uniform tokens): the engine's first-step
constants against the first step measured on the shipped executor (`validate.measure_first_step`). No closed form is
derived here: this is engine against Monte Carlo only, per parameter group.

``python experiments/blind_attention/small_transformer.py sgd|adam RATIO [--seeds N]`` writes
results/blind_attention/transformer_<opt>_<ratio>.json."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from tensor_engine import ADAM, SGD, core, derive_for, parameterize
from tensor_engine.model_zoo.models import transformer
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of, measure_first_step

OUT = Path(__file__).resolve().parents[2] / "results" / "blind_attention"
BASE = {"vocab": 32, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 128}
BATCH, SEQ = 2, 4
GROUPS = {"all": None, "embed": ["embed"], "W_q": ["W_q0"], "W_k": ["W_k0"], "W_v": ["W_v0"], "W_o": ["W_o0"],
          "W_o+W_v": ["W_o0", "W_v0"], "mlp": ["W_up0", "W_down0"], "unembed": ["unembed"],
          "unembed+W_down": ["unembed", "W_down0"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("optimizer", choices=("sgd", "adam"))
    parser.add_argument("ratio", type=int)
    parser.add_argument("--seeds", type=int, default=300)
    args = parser.parse_args()
    if not core.available():
        raise SystemExit("the verified core is not built (python tools/build_core.py)")
    optimizer = {"sgd": SGD, "adam": ADAM}[args.optimizer]
    g = transformer(n_layers=1)
    d = derive_for(g, optimizer, init_independent_of=("depth",))
    model = GraphModel(g, d, parameterize(d, optimizer), Shape(BASE, _ratios_of({"width": args.ratio}), {}))
    names = sorted({name for name in model.first_use})
    groups = {k: (names if v is None else v) for k, v in GROUPS.items()}
    out, start = {}, time.time()
    try:
        sc = step_constants(model, optimizer, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)
        out["engine"] = {f"rms {k}": sc.function_space(set(v))["rms"] for k, v in groups.items()}
        out["engine"] |= {f"gain {name}": p.gain for (name, _), p in sc.params.items()}
    except Exception as error:      # a refusal is a result
        out["refused"] = f"{type(error).__name__}: {error}"
    out["engine_seconds"] = time.time() - start
    runs = [measure_first_step(g, optimizer, BASE, {"width": args.ratio}, batch=BATCH, seq=SEQ, seed=seed,
                               derivation=d, groups=groups) for seed in range(args.seeds)]
    blocks = np.array_split(np.arange(args.seeds), 3)
    measured = {}
    for k in groups:
        ms = np.array([r.rms[k] ** 2 for r in runs])
        measured[f"rms {k}"] = (math.sqrt(ms.mean()), ms.std(ddof=1) / math.sqrt(len(ms)) / (2 * math.sqrt(ms.mean())),
                                [math.sqrt(ms[b].mean()) for b in blocks])
    for key in runs[0].gain:
        gains = np.array([r.gain[key] for r in runs])
        measured[f"gain {key[0]}"] = (gains.mean(), gains.std(ddof=1) / math.sqrt(len(gains)),
                                      [gains[b].mean() for b in blocks])
    out["measured"] = measured
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"transformer_{args.optimizer}_{args.ratio}.json").write_text(json.dumps(out, indent=1))
    for k, (m, se, parts) in measured.items():
        e = out.get("engine", {}).get(k)
        print(f"{k:22s} measured {m:.4g} +- {se:.2g}  engine {'-' if e is None else f'{e:.4g}'}  "
              f"{'' if e is None else f'ratio {e / m:.3f}'}")
    print(out.get("refused", ""), f"engine {out['engine_seconds']:.0f}s")


if __name__ == "__main__":
    main()
