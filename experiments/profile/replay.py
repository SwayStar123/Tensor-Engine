"""Time the core's replay of saved certificates (`certify --save`), solve by solve.

    python -m experiments.profile.replay PICKLE [--library libtecore.so] [--solves N]
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import pickle
import time
from pathlib import Path



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("saved")
    ap.add_argument("--library")
    ap.add_argument("--solves", type=int)
    args = ap.parse_args()
    if args.library:        # redirect the load before `tensor_engine.core` makes it, so one runtime is in the process
        load = ctypes.PyDLL
        ctypes.PyDLL = lambda path, *a, **k: load(str(Path(args.library).resolve()), *a, **k)
    from tensor_engine import certificate
    with open(args.saved, "rb") as handle:
        emitted = pickle.load(handle)[: args.solves]
    for k, e in enumerate(emitted):
        lines = e.text.split("\n")
        sizes = {kind: sum(line.startswith(kind + " ") for line in lines) for kind in ("op", "var", "row", "call")}
        start = time.perf_counter()
        report = certificate.check([e])[0]
        print(f"REPLAY solve {k} {sizes} {time.perf_counter() - start:.1f} s verdicts={len(report.verdicts)} "
              f"certified={sum(v == 'certified' for v in report.verdicts.values())} digest="
              f"{hashlib.sha256(repr(report).encode()).hexdigest()[:12]}", flush=True)


if __name__ == "__main__":
    main()
