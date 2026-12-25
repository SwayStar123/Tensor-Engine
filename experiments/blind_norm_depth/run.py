"""Blind check, normalisation and depth: the sweep. One job = one case at one shape: the replica's Monte Carlo in
three independent seed blocks and the engine's first-step constants, written to results/<job>.json.

python experiments/blind_norm_depth/run.py [--workers 4] [--only SUBSTRING]"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from cases import Case     # noqa: E402

RESULTS = Path(__file__).parent / "results"
BATCH, BLOCKS = 4, 3
WIDTHS, WIDTH_DEPTH = (64, 256, 512), 4
DEPTHS, DEPTH_WIDTH = (2, 8, 32), 128
SEEDS = {64: 3000, 128: 1500, 256: 1500, 512: 400}        # per block (1000 at 32 blocks)
CASES = (
    Case(),
    Case(alpha="1/2"),
    Case(alpha=None),
    Case(norm="layer"),
    Case(gain=True),
    Case(gain=True, bias=True),
    Case(norm="layer", gain=True, bias=True, act="relu", alpha="1/2"),
    Case(branch="two", act="relu"),
    Case(branch="two", alpha="1/2"),
    Case(norm="layer", gain=True, bias=True, branch="two", act="relu", alpha="1/2"),
    Case(order="post"),
    Case(order="post", gain=True, bias=True),
    Case(order="post", norm="layer", gain=True, bias=True, branch="two", act="relu", alpha="1/2"),
    Case(order="final", gain=True, bias=True),
    Case(order="final", norm="layer", gain=True, bias=True, branch="two", act="relu", alpha="1/2"),
    Case(order="plain", gain=True, bias=True),
    Case(order="plain", norm="layer", gain=True, bias=True, act="relu"),
    Case(norm=None),
)


def jobs(batch: int = BATCH) -> list[tuple]:
    out = []
    for case in CASES:
        shapes = [(n, WIDTH_DEPTH) for n in WIDTHS]
        if case.order != "plain":
            shapes += [(DEPTH_WIDTH, depth) for depth in DEPTHS]
        out += [(case, n, depth, batch) for n, depth in shapes]
    return out


def job_name(case: Case, n: int, depth: int, batch: int) -> str:
    return f"{case.label.replace('/', '_').replace('=', '')}__n{n}_L{depth}_B{batch}"


def _stats(blocks: list) -> dict:
    import torch
    values = torch.cat(blocks).double()
    return {"mean": values.mean().item(), "se": (values.std() / len(values) ** 0.5).item(),
            "ms": values.pow(2).mean().item(), "blocks": [b.double().mean().item() for b in blocks]}


def run(job: tuple) -> str:
    import torch
    torch.set_num_threads(1)
    import engine
    import replica
    case, n, depth, batch = job
    name = job_name(*job)
    path = RESULTS / f"{name}.json"
    if path.exists():
        return f"{name}: cached"
    start = time.time()
    out = {"case": asdict(case), "label": case.label, "n": n, "depth": depth, "batch": batch, "engine": {},
           "tables": {}, "rules": {}}
    mine = replica.rules(case, n, depth)
    for opt in ("sgd", "adam"):
        try:
            out["tables"][opt] = engine.table(case, opt)
            applied = engine.applied(case, opt, n, depth)
            out["rules"][opt] = {p: {"engine": applied[p], "mine": (mine[p][0], mine[p][1][opt])} for p in applied}
            if set(applied) != set(mine):
                out["rules"][opt]["names differ"] = [sorted(applied), sorted(mine)]
        except Exception:
            out["tables"][opt] = "refused: " + traceback.format_exc(limit=1).splitlines()[-1]
        try:
            first = engine.first_step(case, opt, n, depth, batch)
            out["engine"][opt] = {"|".join(map(str, key)): value for key, value in first.items()}
        except Exception as error:
            out["engine"][opt] = {"refused": f"{type(error).__name__}: {error}"}
    out["engine_seconds"] = time.time() - start
    per_seed = (2 if case.branch == "two" else 1) * (depth if case.order != "plain" else 1) * n * n
    chunk = max(1, min(500, int(2e7 / per_seed)))
    blocks: dict = {}
    for block in range(BLOCKS):
        parts: dict = {}
        for index in range(-(-(1000 if depth >= 32 else SEEDS[n]) // chunk)):
            m = replica.measure(case, n, depth, seeds=chunk, batch=batch, seed=1_000_003 * (block + 1) + index,
                                function_space=n <= 256 and depth <= 8)
            for key, value in m.items():
                parts.setdefault(key, []).append(value)
        for key, values in parts.items():
            blocks.setdefault(key, []).append(torch.cat(values))
    out["mc"] = {"|".join(map(str, key)) if isinstance(key, tuple) else key: _stats(values)
                 for key, values in blocks.items()}
    out["seeds_per_block"] = len(next(iter(blocks.values()))[0])
    out["seconds"] = time.time() - start
    RESULTS.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return f"{name}: {out['seconds']:.0f}s"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", default="")
    parser.add_argument("--batch", type=int, default=BATCH)
    args = parser.parse_args()
    todo = sorted((j for j in jobs(args.batch) if args.only in job_name(*j)), key=lambda j: j[1] * j[1] * j[2])
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for line in pool.imap_unordered(run, todo):
            print(line, flush=True)
