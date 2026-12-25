"""Split py-spy `--format raw` (collapsed stacks) into time categories and self-time tables.

    python -m experiments.profile.analyze STACKS... [--top 20] [--json OUT]

A sample is charged to the innermost frame that identifies a category; stdlib frames (fractions, copy, ...) fall
through to their caller. Seconds are samples / rate.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys

ENGINE = "tensor_engine/"
FRAME = re.compile(r"^(?P<func>.*?) \((?P<file>.*?)(?::(?P<line>\d+))?\)$")


def parse(path: str):
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stack, _, count = line.rstrip("\n").rpartition(" ")
            if stack and not idle_thread(stack):
                yield stack.split(";"), int(count)


def idle_thread(stack: str) -> bool:
    """A helper thread parked in a wait (`--idle` samples every Python thread, which would double the wall time)."""
    return stack.startswith("Thread._bootstrap ") and ("(libc.so" in stack.rsplit(";", 1)[-1]
                                                       or "heartbeat " in stack)


def split_frame(frame: str) -> tuple[str, str]:
    found = FRAME.match(frame)
    return (found["func"], found["file"]) if found else (frame, "")


def category_of_frame(func: str, file: str) -> str | None:
    """The category a frame identifies by itself, or None."""
    if "libtecore" in file or "libInit" in file:
        return "verified core (Lean)"
    if "tensor_engine/core.py" in file or "tensor_engine/quad_table.py" in file:
        return "verified core (Lean)"
    if "highs" in file.lower():
        return "LP: HiGHS (C++)"
    if "tensor_engine/lp.py" in file:
        return "LP: exact rational (lp.py)"
    if "tensor_engine/solve.py" in file:
        return "derivation solve.py"
    if ("tensor_engine/defn/" in file or "tensor_engine/rulelang/" in file or "tensor_engine/primitives/" in file
            or "tensor_engine/rules.py" in file or "tensor_engine/rule_memo.py" in file):
        return "rule evaluation (defn/rulelang/primitives)"
    if "tensor_engine/frontend.py" in file or "tensor_engine/aten_lowering.py" in file or "fx_" in file:
        return "frontend trace"
    if "tensor_engine/exponents.py" in file:
        return "exponent algebra (exponents.py)"
    if "tensor_engine/parameterization.py" in file:
        return "parameterize (rendering)"
    if ENGINE in file:
        return "other engine modules"
    if "site-packages/torch/" in file or "/libtorch" in file or "_C.cpython" in file:
        return "torch"
    return None


def category(stack: list[str]) -> str:
    python = [split_frame(f) for f in stack if split_frame(f)[1].endswith(".py")]
    if python and python[-1][1].rsplit("/", 1)[-1] in ("subprocess.py", "selectors.py"):
        return "waiting on a child process (lake, git, python)"
    for frame in reversed(stack):
        found = category_of_frame(*split_frame(frame))
        if found:
            return found
    return "other (tests, stdlib, import)"


def summarise(paths: list[str], rate: float):
    cats, self_py, self_leaf = collections.Counter(), collections.Counter(), collections.Counter()
    inclusive = collections.Counter()
    fraction = gc = total = 0
    for path in paths:
        for stack, count in parse(path):
            total += count
            cats[category(stack)] += count
            frames = [split_frame(f) for f in stack]
            if any(file.endswith("fractions.py") for _, file in frames):
                fraction += count
            if any(func.startswith(("gc_collect", "_PyGC", "collect_young", "collect_full")) for func, _ in frames):
                gc += count
            for func, file in reversed(frames):     # self time of the innermost Python frame
                if file.endswith(".py"):
                    self_py[f"{func} ({shorten(file)})"] += count
                    break
            func, file = frames[-1]
            self_leaf[f"{func} ({shorten(file)})"] += count
            for key in {f"{func} ({shorten(file)})" for func, file in frames if ENGINE in file or "/tests/" in file}:
                inclusive[key] += count
    seconds = lambda c: {k: round(v / rate, 1) for k, v in c.most_common()}
    return {"total_s": round(total / rate, 1), "categories": seconds(cats), "self_python": seconds(self_py),
            "self_native_leaf": seconds(self_leaf), "inclusive_engine": seconds(inclusive),
            "in_fractions_s": round(fraction / rate, 1), "in_gc_s": round(gc / rate, 1)}


def shorten(file: str) -> str:
    for marker in ("site-packages/", "Tensor-Engine/", "lib/python3.13/"):
        if marker in file:
            return file.split(marker, 1)[1]
    return file.rsplit("/", 1)[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stacks", nargs="+")
    ap.add_argument("--rate", type=float, default=50)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--json")
    args = ap.parse_args()
    out = summarise(args.stacks, args.rate)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(out, handle, indent=1)
    print(f"total {out['total_s']} s, fractions.py on stack {out['in_fractions_s']} s, gc {out['in_gc_s']} s")
    for name, value in out["categories"].items():
        print(f"  {value:9.1f}  {100 * value / max(out['total_s'], 1e-9):5.1f}%  {name}")
    for key in ("self_python", "self_native_leaf"):
        print(key)
        for name, value in list(out[key].items())[:args.top]:
            print(f"  {value:9.1f}  {name}")


if __name__ == "__main__":
    sys.exit(main())
