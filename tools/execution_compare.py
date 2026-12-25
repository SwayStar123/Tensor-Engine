"""Prototype: compare an execution dump (`tools/behaviour_dump.py execution`) with its golden across platforms.

    python tools/execution_compare.py DUMP [--golden PATH] [--rtol R] [--atol A] [--keep OUT]
    python tools/execution_compare.py --plants | --conditioning

A dump line is text with floats in it (`repr(float)`). Two dumps agree when their lines agree with the floats taken
out (graphs, groups, names, shapes, refusals: exact; lines are aligned on that text) and every float is within
``atol + rtol * max(|a|, |b|)`` of its golden. Prints, per section, the floats that differ at all and the largest
deviation in units of that band; exit 1 if the text differs or a float leaves the band. ``--keep OUT`` writes the dump with every agreeing line taken from the
golden, so a regeneration on another machine rewrites only the lines that moved.
"""
from __future__ import annotations

import argparse
import difflib
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GOLDEN = REPO / "tests" / "golden" / "execution.txt"
# repr(float): digits with a point or an exponent, inf, nan; not part of a name, a version or an integer
FLOAT = re.compile(r"(?<![\w.])-?(?:\d+\.\d*(?:e[-+]?\d+)?|\d+e[-+]?\d+|inf|nan)(?![\w.])")
RTOL, ATOL = 1e-3, 1e-6


def split(line: str) -> tuple[str, list[float]]:
    """The line with each float replaced by a mark, and the floats."""
    return FLOAT.sub("\0", line), [float(token) for token in FLOAT.findall(line)]


def section(line: str, current: str) -> str:
    """The dump's part a line belongs to: its `=== ` / `--- ` header's first word, or an optimizer run's kind."""
    if line.startswith(("=== ", "--- ")):
        return {"===": "graph", "---": "model"}[line[:3]] if not line.startswith("=== traced") else "traced"
    if line.startswith(("engine ", "filter ")):
        return line.split(" ", 2)[0] + " " + line.split(" ", 2)[1].rstrip(":")
    return current


def deviation(a: float, b: float, rtol: float, atol: float) -> float:
    """|a - b| in units of the band (0 when equal, inf when only one is finite or the nans differ)."""
    if a == b or (math.isnan(a) and math.isnan(b)):
        return 0.0
    if not (math.isfinite(a) and math.isfinite(b)):
        return math.inf
    return abs(a - b) / (atol + rtol * max(abs(a), abs(b)))


class Comparison:
    def __init__(self, golden: str, dump: str, rtol: float = RTOL, atol: float = ATOL):
        old, new = golden.splitlines(), dump.splitlines()
        old_split, new_split = [split(line) for line in old], [split(line) for line in new]
        self.text, self.outside, self.kept, self.devs = [], [], [], []
        self.floats, self.moved, self.worst = defaultdict(int), defaultdict(int), defaultdict(float)
        matcher = difflib.SequenceMatcher(None, [text for text, _ in old_split], [text for text, _ in new_split],
                                          autojunk=False)
        part = ""
        for tag, a0, a1, b0, b1 in matcher.get_opcodes():
            if tag != "equal":       # lines whose text differs: only in the golden, only in the dump
                self.text += [f"- {line[:140]}" for line in old[a0:a1]] + [f"+ {line[:140]}" for line in new[b0:b1]]
                self.kept += new[b0:b1]
                for line in old[a0:a1]:
                    part = section(line, part)
                continue
            for a, b in zip(range(a0, a1), range(b0, b1)):
                part = section(old[a], part)
                units = [deviation(x, y, rtol, atol) for x, y in zip(old_split[a][1], new_split[b][1])]
                self.floats[part] += len(units)
                self.moved[part] += sum(unit > 0 for unit in units)
                self.worst[part] = max([self.worst[part], *units])
                self.devs += [(unit, part, old[a].split(None, 1)[0] if old[a].strip() else "") for unit in units]
                if any(unit > 1 for unit in units):
                    self.outside.append((a + 1, max(units), old[a][:100]))
                self.kept.append(old[a] if all(unit <= 1 for unit in units) else new[b])

    @property
    def agrees(self) -> bool:
        return not self.text and not self.outside

    def report(self) -> str:
        out = [f"{part:28} floats {self.floats[part]:>7,}  differing {self.moved[part]:>7,}  "
               f"largest {self.worst[part]:.3g} of the band" for part in self.floats]
        out += [f"TEXT {line}" for line in self.text[:20]]
        out += [f"OUTSIDE line {number} ({units:.3g} bands): {line}" for number, units, line in self.outside[:20]]
        out.append(f"{'agrees' if self.agrees else 'DIFFERS'}: {len(self.text)} text difference(s), "
                   f"{len(self.outside)} line(s) outside the band, {sum(self.moved.values()):,} of "
                   f"{sum(self.floats.values()):,} floats not bit-equal")
        return "\n".join(out)


def plants() -> str:
    """The band's power on the optimizer section: per planted fault, of the runs it changes at all, how many leave
    the band, and the smallest such run's deviation in bands. A fault a transform does not read changes nothing."""
    sys.path.insert(0, str(REPO))
    from tools import behaviour_dump

    groups = behaviour_dump._engine_groups

    def planted(change):
        def build(cfg, betas=(0.9, 0.99)):
            params, built = groups(cfg, betas)
            return params, [change(dict(group)) for group in built]
        return build

    faults = {
        "lr x 1.01": lambda g: g | {"lr": g["lr"] * 1.01},
        "lr x 1.001": lambda g: g | {"lr": g["lr"] * 1.001},
        "eps 1e-8 -> 1e-6": lambda g: g | {"eps": 1e-6},
        "beta2 + 0.005": lambda g: g | {"betas": (g["betas"][0], min(g["betas"][1] + 0.005, 0.9999))},
        "beta1 - 0.01": lambda g: g | {"betas": (g["betas"][0] - 0.01, g["betas"][1])},
    }
    clean = behaviour_dump.optimizer_section()
    out = []
    for name, change in faults.items():
        behaviour_dump._engine_groups = planted(change)
        try:
            moved = behaviour_dump.optimizer_section()
        finally:
            behaviour_dump._engine_groups = groups
        found = Comparison("\n".join(clean), "\n".join(moved))
        runs = defaultdict(float)
        for units, part, _ in found.devs:
            runs[part] = max(runs[part], units)
        changed = [units for units in runs.values() if units > 0]
        seen = [units for units in changed if units > 1]
        out.append(f"{name:18} changes {len(changed):>2} of {len(runs)} transforms; outside the band in {len(seen):>2}"
                   + (f" (least moved of them: {min(seen):.3g} bands; missed: {min(changed):.3g} bands)"
                      if len(seen) < len(changed) and seen else f" (least moved: {min(changed):.3g} bands)"
                      if changed else ""))
    return "\n".join(out)


def conditioning() -> str:
    """Which optimizer runs pin round-off: each run again with its gradients moved by one float32 rounding
    (a relative 2^-24 Gaussian), per transform the largest deviation in bands. A run this moves out of the band is
    decided by the platform's arithmetic, not by the engine."""
    import torch

    sys.path.insert(0, str(REPO))
    from tools import behaviour_dump

    grads = behaviour_dump._grads

    def rounded(params, step):
        grads(params, step)
        noise = torch.Generator().manual_seed(1000 + step)
        for p in params:
            p.grad.mul_(1 + 2.0 ** -24 * torch.randn(p.shape, generator=noise))

    clean = behaviour_dump.optimizer_section()
    behaviour_dump._grads = rounded
    try:
        moved = behaviour_dump.optimizer_section()
    finally:
        behaviour_dump._grads = grads
    worst = defaultdict(float)
    for units, part, _ in Comparison("\n".join(clean), "\n".join(moved)).devs:
        worst[part] = max(worst[part], units)
    ill = {part: units for part, units in worst.items() if units > 1}
    return "\n".join([f"{len(worst) - len(ill)} of {len(worst)} transforms stay within "
                      f"{max(units for part, units in worst.items() if part not in ill):.3g} bands",
                      *(f"ill-conditioned: {part} ({units:.3g} bands)" for part, units in sorted(ill.items()))])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump", type=Path, nargs="?")
    ap.add_argument("--golden", type=Path, default=GOLDEN)
    ap.add_argument("--rtol", type=float, default=RTOL)
    ap.add_argument("--atol", type=float, default=ATOL)
    ap.add_argument("--keep", type=Path, metavar="OUT")
    ap.add_argument("--plants", action="store_true", help="the band's power against planted optimizer faults")
    ap.add_argument("--conditioning", action="store_true", help="the optimizer runs a rounding moves out of the band")
    args = ap.parse_args(argv)
    if args.plants or args.conditioning:
        print(plants() if args.plants else conditioning())
        return 0
    if args.dump is None:
        ap.error("a dump to compare")
    found = Comparison(args.golden.read_text(encoding="utf-8"), args.dump.read_text(encoding="utf-8"),
                       args.rtol, args.atol)
    print(found.report())
    if args.keep:
        args.keep.write_text("\n".join(found.kept) + "\n", encoding="utf-8", newline="\n")
    return int(not found.agrees)


if __name__ == "__main__":
    sys.exit(main())
