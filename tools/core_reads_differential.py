"""Side by side: every read transfer, join, seed and extent comparison a derivation makes, by the verified core
(`tensor_engine.index_maps`) and by the Python read analysis it replaced (`index_maps.py` at ``--ref``, loaded from
git), with every graph's combined reads, `certified_from` and `uncertified_builds`. A read the core proves more
certain of (positions, `some`; all else equal) is counted apart, "core narrower" (a narrowing since the twin); any
other disagreement is a bug on one side: the core's answers are proved sound (`Proofs/Core/Reads*.lean`).

    python tools/core_reads_differential.py corpus [MODEL ...]   grid, rank and community-corpus models
    python tools/core_reads_differential.py release              DeepSeek-V4.1 and Kimi K3 (reduced, Adam), Llama

Each call's eventual answer is compared with its thresholds' leaves and floors."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import types
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tensor_engine import core, index_maps as new  # noqa: E402

calls, mismatched, narrower, seconds = Counter(), Counter(), Counter(), Counter()
examples: dict[str, list[str]] = {}
_graph = [None]


def python_reads(ref: str) -> types.ModuleType:
    """The replaced module, its memo names moved off the core's and its data shared with it."""
    source = subprocess.run(["git", "show", f"{ref}:tensor_engine/index_maps.py"], cwd=REPO, check=True,
                            capture_output=True, text=True).stdout
    graph = subprocess.run(["git", "show", f"{ref}:tensor_engine/graph.py"], cwd=REPO, check=True,
                           capture_output=True, text=True).stdout
    selected = re.search(r"^def selected_positions.*?(?=^\S)", graph, re.S | re.M).group(0)
    source = source.replace(", selected_positions\n", "\n") + "\n\n" + selected
    for name in ("position floors", "index reads", "eventual index reads"):
        source = source.replace(f'"{name}', f'"python {name}')
    module = types.ModuleType("tensor_engine._python_index_maps")
    module.__package__ = "tensor_engine"
    sys.modules[module.__name__] = module
    exec(compile(source, "python index_maps", "exec"), module.__dict__)
    for shared in ("Reads", "NONE", "ALL", "TOP", "SOME", "FREE", "Extent", "NOT_DERIVED", "Map", "IndexMap",
                   "extents", "_spans"):
        setattr(module, shared, getattr(new, shared))
    return module


def _at_least_as_certain(ours, theirs) -> bool:
    """``ours`` a `Reads` (or a list of them) equal to ``theirs`` but for more certain positions and `some`."""
    if isinstance(ours, (list, tuple)):
        return len(ours) == len(theirs) and all(map(_at_least_as_certain, ours, theirs))
    if not isinstance(ours, new.Reads) or ours.blocks or theirs.blocks or ours.some < theirs.some:
        return False
    if replace(ours, must=theirs.must, some=theirs.some, missing=theirs.missing) != theirs:
        return False
    if ours.must is None:
        return theirs.must == frozenset() or theirs.must is None and ours.missing <= theirs.missing
    return theirs.must is not None and ours.must >= theirs.must


def _same(kind: str, ours, theirs, where) -> None:
    calls[kind] += 1
    if ours == theirs:
        return
    label = kind
    if _at_least_as_certain(ours, theirs):
        narrower[kind] += 1
        label = f"core narrower: {kind}"
    else:
        mismatched[kind] += 1
    examples.setdefault(label, [])
    if len(examples[label]) < 5:
        examples[label].append(f"{where}\n    core:   {ours}\n    python: {theirs}")


def install(py: types.ModuleType) -> None:
    pull, join, seed, at_least, reads = new._pull, new.join, new._seed, new._at_least, new.reads
    py_pulled, join_python = py._pulled, py.join

    def timed(name, f, *args):
        start = perf_counter()
        try:
            return f(*args)
        finally:
            seconds[name] += perf_counter() - start

    def checked_pulled(op, out, spans, floors):
        at = py._FLOOR.get()
        recorded = py._THRESHOLDS.get()
        before = len(recorded) if recorded is not None else 0
        theirs = timed("python transfer", py_pulled, op, out, spans, floors)
        graph = _graph[0]
        ours, ours_t = timed("core transfer", pull, op, out, spans, new._floors(graph, new._spans(graph)), at)
        where = f"{op.kind} {op.output.name} at {'eventually' if at is None else at}, out={out}"
        _same("transfer", ours, theirs, where)
        if at is None:
            theirs_t = recorded[before:]
            _same("thresholds", sorted((tuple(sorted(map(repr, leaves))), s) for leaves, s in ours_t),
                  sorted((tuple(sorted(map(repr, py._leaves(e)))), s) for e, s in theirs_t), where)
        return theirs

    def checked_join(a, b):
        ours = timed("core join", join, a, b)
        _same("join", ours, timed("python join", join_python, a, b), f"join {a} {b}")
        return ours

    def checked_at_least(extent, c):
        ours = timed("core comparison", at_least, extent, c)
        _same("extent comparison", ours, py._value(py._bound(extent), 1) >= c, f"{extent} >= {c}")
        return ours

    def checked_reads(graph, cut=frozenset()):
        _graph[0] = graph
        theirs = timed("python reads", py.reads, graph, cut)
        ours = timed("core reads", reads, graph, cut)
        for i, kind in enumerate(("tensor reads", "edge reads")):
            for key in theirs[i]:
                _same(kind, ours[i][key], theirs[i][key], f"{getattr(key, 'name', key)}")
        _same("certified_from", new.certified_from(graph, cut), py.certified_from(graph, cut), "graph")
        _same("uncertified_builds", sorted(map(repr, new.uncertified_builds(graph, cut))),
              sorted(map(repr, py.uncertified_builds(graph, cut))), "graph")
        for t in graph.loss_inputs:
            floors = new._floors(graph, new._spans(graph))
            pfloors = py._floors(graph, new._spans(graph))
            for at in (1, None):
                with py._along(at):
                    token = py._THRESHOLDS.set([])
                    try:
                        theirs_seed = py._proven(py.ALL, pfloors[t])
                    finally:
                        py._THRESHOLDS.reset(token)
                _same("seed", seed(floors[t], at)[0], theirs_seed, t.name)
        return ours

    py._pulled = checked_pulled
    new._at_least = checked_at_least
    new.reads = checked_reads
    new.join = checked_join


def corpus(models: list[str]) -> None:
    from tools.assumption_reach import _derive, models as every
    for model in models or every(golden_only=False):
        start = perf_counter()
        try:
            _derive(model)
        except ModuleNotFoundError as e:    # a corpus package not installed here: listed, not compared
            calls["skipped"] += 1
            examples.setdefault("skipped", []).append(f"{model}: {type(e).__name__}: {str(e)[:200]}")
        seconds[f"derive {model}"] += perf_counter() - start
        calls["models"] += 1


def release() -> None:
    import tempfile

    from experiments.release import arms
    from tests.frontier_replicas_shared import rules
    from tests.test_release_train import _tiny_config
    for model in ("deepseek_v41", "kimi_k3"):
        start = perf_counter()
        rules(model, "adam", "reduced")
        seconds[f"derive {model}"] += perf_counter() - start
    start = perf_counter()
    with tempfile.TemporaryDirectory() as root:
        arms.derived(_tiny_config(Path(root), "llama-core", "llama")[0])
    seconds["derive llama"] += perf_counter() - start


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("corpus", "release"))
    ap.add_argument("models", nargs="*")
    ap.add_argument("--ref", default="ac40b5d25", help="the commit holding the Python read analysis")
    args = ap.parse_args()
    if not core.available():
        sys.exit("the verified core is not built (tools/build_core.py)")
    install(python_reads(args.ref))
    corpus(args.models) if args.what == "corpus" else release()
    print("calls:", dict(calls))
    print("mismatches:", dict(mismatched))
    print("core narrower:", dict(narrower))
    print("seconds:", {k: round(v, 2) for k, v in seconds.items() if not k.startswith("derive ")})
    for kind, found in examples.items():
        print(f"--- {kind}")
        for e in found:
            print(" ", e[:1500])
    return 1 if sum(mismatched.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
