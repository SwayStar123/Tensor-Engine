"""Adversarial probes: models whose baked values depend on a runtime extent only away from the replay certificate's
points (B - 1, 2B + 1, T // 2, T + 1), and controls. Prints, per probe, the shipped trace's outcome and the symbolic
route's verdicts at the same certificate calls. ``python -m experiments.symbolic_extents.probes [log dir]``."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

LOG = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp())
os.environ["SYMEXT_LOG"] = str(LOG)

from tensor_engine.errors import FrontendError      # noqa: E402
from tensor_engine.objectives import CROSS_ENTROPY      # noqa: E402

from . import plugin      # noqa: E402

plugin.pytest_configure(None)
from tensor_engine import frontend      # noqa: E402


class Extents(nn.Module):
    """``body(self, x)`` over a projected input (the shape of `tests/test_frontend_refusals._Extents`)."""
    def __init__(self, width, body):
        super().__init__()
        self.body = body
        self.proj, self.head = nn.Linear(3, width, bias=False), nn.Linear(width, 5, bias=False)
        self.pos = nn.Embedding(64, width)

    def forward(self, x):
        return self.body(self, x)


def gain(m, x):
    h = m.proj(x)
    return m.head(F.layer_norm(h, h.shape[-1:], weight=torch.full((h.shape[-1],), 1.0 + x.shape[0] // 64)))


def eps(m, x):
    h = m.proj(x)
    return m.head(F.layer_norm(h, h.shape[-1:], eps=1e-5 * (1 + x.shape[1] // 100)))


def sparse_branch(m, x):        # Dynamo: the guard T <= 64 is false at 65, where the model still takes the traced graph
    h = m.proj(x)
    if x.shape[1] > 64 and x.shape[1] % 2 == 0:
        h = h * 2
    return m.head(h)


def positions(m, x):
    return m.head(m.proj(x) + m.pos(torch.arange(x.shape[1])))


# name: (body, expected dependence on an extent, use_export)
PROBES = {
    # sparse: equal at every replay point, different further out
    "scale 1 + T // 100": (lambda m, x: m.head(m.proj(x) * (x.shape[1] // 100 + 1)), True, False),
    "scale (B + 100) // 100": (lambda m, x: m.head(m.proj(x) * ((x.shape[0] + 100) // 100)), True, False),
    "scale 1 + (T % 8) * (T % 17)": (lambda m, x: m.head(m.proj(x) * (1 + (x.shape[1] % 8) * (x.shape[1] % 17))),
                                    True, False),
    "norm gain table 1 + B // 64": (gain, True, False),
    "norm eps 1e-5 (1 + T // 100)": (eps, True, False),
    "branch T > 64 and T even": (sparse_branch, True, True),
    # dense: both routes should refuse
    "scale B": (lambda m, x: m.head(m.proj(x) * x.shape[0]), True, False),
    "scale 1 + T % 8": (lambda m, x: m.head(m.proj(x) * (x.shape[1] % 8 + 1)), True, False),
    # controls: extent-free, both routes should accept
    "scale T // T": (lambda m, x: m.head(m.proj(x) * (x.shape[1] // x.shape[1])), False, False),
    "scale (2 T + 2) // (T + 1)": (lambda m, x: m.head(m.proj(x) * ((2 * x.shape[1] + 2) // (x.shape[1] + 1))),
                                  False, False),
    "scale (B * T) // T - B + 1": (lambda m, x: m.head(m.proj(x) * ((x.shape[0] * x.shape[1]) // x.shape[1]
                                                                  - x.shape[0] + 1)), False, False),
    "position table pos(arange(T))": (positions, False, False),
}


def main() -> None:
    rows = []
    for name, (body, depends, use_export) in PROBES.items():
        for f in LOG.glob("*.jsonl"):
            f.unlink()
        started = time.perf_counter()
        try:
            frontend.trace(lambda width: Extents(width, body), lambda _: (torch.randn(4, 16, 3),), (4, 8), {"x": "BTF"},
                           objective=CROSS_ENTROPY, use_export=use_export)
            shipped = "accept"
        except FrontendError as error:
            shipped = f"refuse: {str(error)[:110]}"
        seconds = time.perf_counter() - started
        logged = [json.loads(line) for f in LOG.glob("*.jsonl") for line in f.read_text().splitlines()]
        calls = [r for r in logged if r["kind"] in ("extent_free", "copy_extents")]
        runs = [b for r in logged if r["kind"] == "run" for b in r["builds"]]
        guards = [v for r in logged if r["kind"] == "dynamo_guards" for v in r["symbolic"]]
        refusals = [r["symbolic"] for r in calls if r["symbolic"].startswith("refuse")] \
            + [f"refuse:pinned {g}" for b in runs for g in b["pinned"]] + [g for g in guards if g.startswith("refuse")]
        domain = sorted({g for b in runs for g in b["domain"]} | {g for g in guards if g.startswith("domain")})
        symbolic = refusals[0][:150] if refusals else "accept" + (f" on the stated domain {domain}" if domain else "")
        rows.append({"probe": name, "depends": depends, "shipped": shipped, "symbolic": symbolic,
                     "trace_seconds": round(seconds, 2)})
        print(f"{name}\n    depends on an extent: {depends}\n    shipped:  {shipped}\n    symbolic: {symbolic}")
    (LOG / "probes.json").write_text(json.dumps(rows, indent=1))
    wrong = [r["probe"] for r in rows if r["depends"] and r["shipped"] == "accept"]
    missed = [r["probe"] for r in rows if r["depends"] and r["symbolic"] == "accept"]
    stated = [r["probe"] for r in rows if r["depends"] and r["symbolic"].startswith("accept on")]
    print(f"\nextent-dependent probes accepted with nothing stated: shipped {len(wrong)} {wrong}, symbolic "
          f"{len(missed)} {missed}; symbolic accepts {len(stated)} on a stated domain {stated}")
    if len(sys.argv) < 2:
        shutil.rmtree(LOG)


if __name__ == "__main__":
    main()
