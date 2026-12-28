"""Side by side: every order decision (`exponents._violation`), normal form (`exponents.normal`) and envelope sum
(`Envelope.__add__`) a derivation computes, asked again of the verified core (`tensor_engine.core`), with the time
each side takes. A disagreement is a bug on one side: the core's answers carry checked certificates.

    python tools/core_differential.py grid [SHARD ...]      the derivation goldens' shards (all without names)
    python tools/core_differential.py release               DeepSeek-V4.1 and Kimi K3 (reduced replicas, Adam), Llama

A ray `_violation` returns is checked to separate the two scales. ``--route`` answers `_violation` from the core
instead (its own ray; the search-step budget is not charged), ``--plain`` runs without hooks: the timings. The grid's
dumps are compared with their goldens in every mode (the release models have none)."""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from time import perf_counter

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tensor_engine import core, exponents  # noqa: E402
from tensor_engine.exponents import Envelope, representation  # noqa: E402

calls, distinct, seconds = Counter(), Counter(), Counter()
mismatches: list[str] = []
_seen: dict = {}
_inside = [False]


def _core(text: str) -> str:
    start = perf_counter()
    reply = core.request(text)
    seconds["core"] += perf_counter() - start
    status, _, answer = reply.partition(" ")
    if status != "ok":
        raise core.CoreError(f"{text[:200]}: {answer}")
    return answer


def _le(f, g) -> bool:
    return _core(f"le {core.encode(f)} {core.encode(g)}") == "true"


def _same(f, g) -> bool:
    return _le(f, g) and _le(g, f)


def _checked(op: str, key, check) -> None:
    """``check()`` once per distinct ``key``, outside the hooks (the core's reply decoding calls `normal`)."""
    calls[op] += 1
    if _inside[0] or (op, key) in _seen:
        return
    _inside[0] = True
    try:
        _seen[op, key] = ok = check()
    finally:
        _inside[0] = False
    distinct[op] += 1
    if not ok:
        mismatches.append(f"{op}: {key}")


def install(route: bool) -> None:
    violation, normal, add = exponents._violation, exponents.normal, Envelope.__add__

    def timed(name, f, *args):
        start = perf_counter()
        try:
            return f(*args)
        finally:
            seconds[name] += perf_counter() - start

    def routed_violation(f, g):
        calls["violation"] += 1
        key = (f, g)
        if key not in _seen:
            answer = _core(f"witness {core.encode(f)} {core.encode(g)}")
            _seen[key] = None if answer == "none" else dict(core.read_mono(iter(answer.split()))._powers)
        return _seen[key]

    def checked_violation(f, g):
        ray = timed("python violation", violation, f, g)
        _checked("violation", (f, g), lambda: (ray is None) == _le(f, g) and (ray is None or _at(f, ray) > _at(g, ray)))
        return ray

    def checked_normal(groups):
        out = timed("python normal", normal, groups)
        groups = tuple(map(tuple, groups))
        if groups and all(groups):
            _checked("normal", groups, lambda: _same(representation(out), groups))
        return out

    def checked_add(x, y):
        out = timed("python add", add, x, y)
        if isinstance(y, (exponents.Mono, Envelope)):
            fx, fy = representation(x), representation(y)
            _checked("add", (fx, fy), lambda: _same(representation(out), _exact_sum(fx, fy)))
        return out

    exponents._violation = routed_violation if route else checked_violation
    if not route:
        exponents.normal = checked_normal
        Envelope.__add__ = Envelope.__radd__ = checked_add


def _at(groups, ray) -> Fraction:
    """The exponent of a max of mins on a ray (raw powers: outside the sweep guards)."""
    return max(min(sum((p * ray.get(a, 0) for a, p in m._powers), Fraction(0)) for m in g) for g in groups)


def _exact_sum(fx, fy):
    return core.read_groups(iter(_core(f"add {core.encode(fx)} {core.encode(fy)}").split()))


def grid(shards: list[str]) -> list[str]:
    from tools.behaviour_dump import DERIVATION, derivation_shards
    found = derivation_shards()
    moved = []
    for name in shards or found:
        start = perf_counter()
        text = found[name]()
        seconds["derivations"] += perf_counter() - start
        if text != (DERIVATION / f"{name}.txt").read_text(encoding="utf-8"):
            moved.append(name)
    return moved


def _tiny_config(root: Path, name: str):
    """A tiny llama release config written under ``root``."""
    from experiments.release.config import RunConfig

    cfg = RunConfig(
        name=name, stage="smoke", arch="llama", arm="engine", width=64, depth=1, experts=0, dims={}, vocab=320, seq=128,
        head_dim=16, qk_norm=True, log2_lr=-8, seed=7, batch_seqs=8, tokens=2 * 8 * 128, micro_seqs=4,
        warmup_frac=0.1, final_lr_frac=0.1, betas=[0.9, 0.95], eps=1e-8, weight_decay=0.1, clip=None,
        sp_init_std=0.02, mup_base_width=64, trace_axes={"width": [64, 128], "depth": [1, 2]},
        reference={"width": 64, "depth": 1, "batch_seqs": 4, "tokens": 512}, eval_every=1, eval_tokens=128,
        final_eval_tokens=128, data_dir="data", compile=False, act_ckpt=False, parallel="ddp", ckpt_minutes=0,
        deterministic=True, engine_hold_betas=False, nodes=1, ranks_per_node=1,
    )
    cfg.dump(root / f"{name}.json")
    return cfg


def release() -> None:
    import tempfile

    from experiments.release import arms
    from tests.frontier_replicas_shared import rules
    for model in ("deepseek_v41", "kimi_k3"):
        start = perf_counter()
        rules(model, "adam", "reduced")
        seconds[f"derive {model}"] += perf_counter() - start
    start = perf_counter()
    with tempfile.TemporaryDirectory() as root:
        arms.derived(_tiny_config(Path(root), "llama-core"))
    seconds["derive llama"] += perf_counter() - start


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("grid", "release"))
    ap.add_argument("shards", nargs="*")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--route", action="store_true")
    mode.add_argument("--plain", action="store_true", help="no hooks: the baseline timing")
    args = ap.parse_args()
    if args.shards and args.what != "grid":
        ap.error("shards name grid graphs")
    if not core.available():
        sys.exit("the verified core is not built (tools/build_core.py)")
    if not args.plain:
        install(args.route)
    start = perf_counter()
    moved = grid(args.shards) if args.what == "grid" else release() or []
    seconds["total"] = perf_counter() - start
    print("calls:", dict(calls))
    print("distinct:", dict(distinct))
    print("seconds:", {k: round(v, 2) for k, v in seconds.items()})
    if args.what == "grid":
        print("dumps moved:", moved)
    print(f"mismatches: {len(mismatches)}")
    for m in mismatches[:20]:
        print(" ", m[:400])
    return 1 if mismatches or moved else 0


if __name__ == "__main__":
    sys.exit(main())
