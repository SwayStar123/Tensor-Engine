"""GPU-hour estimate of the JUPITER plan from per-step FLOPs (PROTOCOL.md, "Budget"); also orders runs by cost.

    python -m experiments.hdit_jupiter.budget      # the table in PROTOCOL.md
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from experiments import hdit_transfer as ht
from experiments.hdit_jupiter.config import JUPITER

PEAK_FLOPS = 494e12         # GH200 TF32 tensor cores, dense
MFU = 0.15                  # assumed: d_head 16 attention and unfused elementwise ops keep it low
LAYER_SECONDS = 0.002       # assumed eager launch time per transformer layer and step (forward, backward, AdamW)
ACTIVATION_FLOATS = 35      # assumed: fp32 values kept for backward per token, layer and unit of width
RUN_SECONDS = 20.0          # model build, init and the 5000-image val + test evaluation
OUTER_TOKENS, MID_TOKENS = 256, 64                  # 16 x 16 and 8 x 8 tokens
TYPICAL = {"grid": 14, "transfer": 2}               # runs per (arm, condition): 8 seed-1 + 6 seeds 2-3; at a target
WORST = {"grid": 27, "transfer": 3}                 # 15 seed-1 + 2 + 10 seeds 2-3 (every cap hit); at a target


def forward_flops(cond: tuple) -> float:
    """Matmul and attention FLOPs of one image's forward pass; norms, elementwise ops, the mapping network and the
    conditioning projections (one row per image) are left out."""
    wo, wm, lo, lm = cond
    layer = lambda d, tokens: 2 * tokens * 13 * d * d + 4 * tokens * tokens * d  # noqa: E731  (qkv, out, up, down)
    patches = 2 * 2 * OUTER_TOKENS * 12 * wo                                      # patch_in, patch_out
    merge_split = 2 * 2 * MID_TOKENS * 4 * wo * wm
    return 2 * lo * layer(wo, OUTER_TOKENS) + lm * layer(wm, MID_TOKENS) + patches + merge_split


def memory_gib(p: ht.Protocol, cond: tuple) -> float:
    """Rough peak memory of a run: saved activations, plus weights, gradients and Adam's two moments (16 bytes each)."""
    wo, wm, lo, lm = cond
    activations = 4 * ACTIVATION_FLOATS * p.batch * (2 * lo * OUTER_TOKENS * wo + lm * MID_TOKENS * wm)
    parameters = 16 * (2 * lo * 13 * wo ** 2 + lm * 13 * wm ** 2 + 8 * wo * wm)
    return (activations + parameters) / 2 ** 30


def step_seconds(p: ht.Protocol, cond: tuple) -> float:
    layers = 2 * cond[2] + cond[3]
    return 3 * p.batch * forward_flops(cond) / (PEAK_FLOPS * MFU) + LAYER_SECONDS * layers


def run_seconds(p: ht.Protocol, cond: tuple) -> float:
    return p.steps * step_seconds(p, cond) + RUN_SECONDS


def sweep_hours(p: ht.Protocol, sweep: str, counts: dict) -> float:
    """GPU-hours of the sweep's conditions other than the proxy (shared, `proxy_hours`), all its arms, transfer runs
    at its target included."""
    arms = ht.SWEEPS[sweep].arms
    conds = ht.conditions(p, sweep)[1:]
    seconds = sum(counts["grid"] * run_seconds(p, c) for c in conds) * len(arms)
    return (seconds + counts["transfer"] * run_seconds(p, ht.target(p, sweep)) * len(arms)) / 3600


def proxy_hours(p: ht.Protocol, counts: dict) -> float:
    """SP and Engine at the proxy; muP uses SP's runs."""
    return 2 * counts["grid"] * run_seconds(p, p.proxy) / 3600


def table(p: ht.Protocol = JUPITER) -> list[dict]:
    """One row per stage of the plan: the proxy, then each sweep with its target's seconds per run."""
    rows = [{"stage": "proxy", "target": p.proxy, "run_s": run_seconds(p, p.proxy), "gib": memory_gib(p, p.proxy),
             "typical": proxy_hours(p, TYPICAL), "worst": proxy_hours(p, WORST)}]
    rows += [{"stage": sweep, "target": ht.target(p, sweep), "run_s": run_seconds(p, ht.target(p, sweep)),
              "gib": memory_gib(p, ht.target(p, sweep)),
              "typical": sweep_hours(p, sweep, TYPICAL), "worst": sweep_hours(p, sweep, WORST)} for sweep in p.sweeps]
    return rows


def format_table(rows: list[dict]) -> str:
    lines = ["| stage | target (wo, wm, lo, lm) | s/run at target | est. GiB | typical GPU-h | worst GPU-h |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {r['stage']} | {', '.join(map(str, r['target']))} | {r['run_s']:.0f} | {r['gib']:.0f} | "
              f"{r['typical']:.1f} | {r['worst']:.1f} |" for r in rows]
    typical, worst = (sum(r[key] for r in rows) for key in ("typical", "worst"))
    lines.append(f"| **total** | | | | **{typical:.1f}** | **{worst:.1f}** |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_table(table()))
