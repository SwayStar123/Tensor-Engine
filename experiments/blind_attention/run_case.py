"""One (case, optimizer, width) of the blind check: writes results/blind_attention/<case>_<opt>_<width>_<part>.json.

``python experiments/blind_attention/run_case.py CASE sgd|adam WIDTH mc|engine [--seeds N]``: part ``mc`` is the torch
Monte Carlo (three seed blocks) and the independent limit (`reduced`, `closed_sgd`); part ``engine`` the engine's
constants and exponents through its shipped objects (needs the compiled verified core)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from tensor_engine import ADAM, SGD, core  # noqa: E402
from tensor_engine.exponents import Mono  # noqa: E402
from tensor_engine.validate import engine_slope  # noqa: E402

import mc  # noqa: E402
import reduced  # noqa: E402
from engine_side import engine_constants, engine_exponents, spec_of  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "blind_attention"
BASE_WIDTH, BATCH, SEQ, TAU = 64, 1, 4, 10.0
SEPARATE = {"all": ("W_q", "W_k", "W_v", "W_o"), "W_q": ("W_q",), "W_k": ("W_k",), "W_v": ("W_v",), "W_o": ("W_o",),
            "W_o+W_v": ("W_o", "W_v"), "W_q+W_k": ("W_q", "W_k")}
FUSED = {"all": ("W_qkv", "W_o"), "W_qkv": ("W_qkv",), "W_o": ("W_o",)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("optimizer", choices=("sgd", "adam"))
    parser.add_argument("width", type=int)
    parser.add_argument("part", choices=("mc", "engine"))
    parser.add_argument("--seeds", type=int, default=600)
    parser.add_argument("--batch", type=int, default=BATCH)
    args = parser.parse_args()
    if not core.available():
        raise SystemExit("the verified core is not built (python tools/build_core.py)")
    optimizer = {"sgd": SGD, "adam": ADAM}[args.optimizer]
    groups = FUSED if args.case == "fused" else SEPARATE
    spec, objects, tie = spec_of(args.case, optimizer, args.width, BASE_WIDTH, args.batch, SEQ, TAU)
    if max(tie.values()) > 1e-9:
        raise SystemExit(f"the probe's forward is not the shipped executor's: {tie}")
    out = {"spec": {k: v for k, v in spec.__dict__.items()}, "tie": tie}
    start = time.time()
    if args.part == "mc":
        blocks = [mc.run(spec, args.seeds // 3, seed, groups) for seed in (1, 2, 3)]
        out["mc_blocks"] = blocks
        out["mc"] = {k: (sum(b[k][0] for b in blocks) / 3, math.sqrt(sum(b[k][1] ** 2 for b in blocks)) / 3)
                     for k in blocks[0]}
        out["reduced"] = reduced.reduced(spec, groups, 1500, 64, 7)
        if args.optimizer == "sgd" and args.case in ("sep", "fused", "scaled", "unscaled"):
            names = ("W_q", "W_k", "W_v", "W_o")
            flat = spec if args.case != "fused" else mc.Spec(**{
                **spec.__dict__, "case": "sep", "std": {n: spec.std["W_o" if n == "W_o" else "W_qkv"] for n in names},
                "lr": {n: spec.lr["W_o" if n == "W_o" else "W_qkv"] for n in names}})
            closed = reduced.closed_sgd(flat)
            if args.case == "fused":
                closed["dy W_qkv"] = None      # the fused group's cross terms: read off the reduced limit
            out["closed"] = closed
    else:
        g, d, rules, model = objects
        slope = lambda m: float(engine_slope(m, "width", (1, 2, 4))) if isinstance(m, Mono) else str(m)  # noqa: E731
        out["rules"] = {r.param: {"init": slope(r.init_std), "multiplier": slope(r.multiplier), "lr": slope(r.lr),
                                  "eps": slope(r.eps)} for r in rules.values()}
        out["score_factor"] = {k: slope(v) for k, v in d.factors.items()}
        out["exponents"] = engine_exponents(objects, optimizer, [t for t in g.tensors if t != "x"])
        try:
            out["engine"] = engine_constants(spec, objects, optimizer, groups)
        except Exception as error:   # a refusal is a result: recorded with its reason
            out["refused"] = f"{type(error).__name__}: {error}"
    out["seconds"] = time.time() - start
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.batch == BATCH else f"_b{args.batch}"
    path = OUT / f"{args.case}_{args.optimizer}_{args.width}{suffix}_{args.part}.json"
    path.write_text(json.dumps(out, indent=1))
    print(path, f"{out['seconds']:.0f}s")


if __name__ == "__main__":
    main()
