"""Bitwise checks on the hybrids: variant "engine" equals the engine arm and "all" the μP arm (init tensors, lr, eps)
at widths 64 and 256; the logged transfer_compare runs are reproduced through `variants.build`."""
import json
import sys
from pathlib import Path

import torch

from variants import build

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer_compare"))
import arms  # noqa: E402
from sweep import train  # noqa: E402

for arch in ("gdn", "kda"):
    for width in (64, 256):
        for variant, arm in (("engine", "engine"), ("all", "mup")):
            mv, gv = build(variant, arch, width, 0, 1.0)
            ma, ga = arms.build(arm, arch, width, 0, 1.0)
            pv, pa = [p for g in gv for p in g["params"]], [p for g in ga for p in g["params"]]
            same = len(pv) == len(pa) and all(torch.equal(a, b) for a, b in zip(pv, pa))
            per = [(g["lr"], g["eps"]) for g in ga for _ in g["params"]]
            coef = len(per) == len(gv) and all(a["lr"] == b[0] and a["eps"] == b[1] for a, b in zip(gv, per))
            print(f"{arch} {width}: {variant} vs {arm}: tensors equal {same}, lr and eps equal {coef}")
logged = {(r["arm"], r["arch"], r["width"], r["log2_lr"], r["seed"]): r["excess"] for r in map(
    json.loads, (Path(__file__).resolve().parents[1] / "transfer_compare" / "logs" / "runs.jsonl").open())}
torch.set_num_threads(1)
for variant, arm, arch, k in (("engine", "engine", "gdn", -8.5), ("all", "mup", "kda", -9.5)):
    got = train(variant, arch, 64, 2.0 ** k, 0, builder=build)["excess"]
    print(f"{variant} {arch} 64 2^{k} seed 0: {got!r} vs logged {arm} {logged[(arm, arch, 64, k, 0)]!r}: "
          f"{'bitwise' if got == logged[(arm, arch, 64, k, 0)] else 'DIFFERENT'}")
