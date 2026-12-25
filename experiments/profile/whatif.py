"""Run a golden shard with candidate caches applied from outside, to measure what they save. Each must leave the golden
byte for byte unchanged. Measurement only: these are patches, not proposed code.

    python -m experiments.profile.whatif SHARD [--fix mismatch geometry]

``mismatch``: `solve.structure_mismatch` returns None without re-reading when the optimizer is the one derived for.
``geometry``: `param_geometry` computed once per graph object.
"""
from __future__ import annotations

import argparse
import sys
import time

from tensor_engine import parameterization, param_geometry, solve  # noqa: F401  (import before rebinding)
from tools import behaviour_dump


def rebind(original, replacement) -> None:
    for module in list(sys.modules.values()):
        if getattr(module, "__name__", "").startswith("tensor_engine"):
            for name, value in list(vars(module).items()):
                if value is original:
                    setattr(module, name, replacement)


def mismatch() -> None:
    original = solve.structure_mismatch

    def fixed(d, optimizer):
        return None if d.eps_sized is None or d.eps_sized == optimizer else original(d, optimizer)
    rebind(original, fixed)


def geometry() -> None:
    import importlib
    original = importlib.import_module("tensor_engine.param_geometry").param_geometry
    held = {}

    def fixed(graph):
        key = (id(graph), len(graph.ops))
        if key not in held:
            held[key] = (graph, original(graph))
        return dict(held[key][1])
    rebind(original, fixed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("shard")
    ap.add_argument("--fix", nargs="*", default=(), choices=("mismatch", "geometry"))
    args = ap.parse_args()
    for name in args.fix:
        {"mismatch": mismatch, "geometry": geometry}[name]()
    start = time.perf_counter()
    text = behaviour_dump.derivation_shards()[args.shard]()
    same = (behaviour_dump.DERIVATION / f"{args.shard}.txt").read_text(encoding="utf-8") == text
    print(f"WHATIF {args.shard} {'+'.join(args.fix) or 'baseline'} {time.perf_counter() - start:.1f} s "
          f"golden_match={same}")


if __name__ == "__main__":
    main()
