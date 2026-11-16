"""`experiments.tp_reference`'s summary: real rows grouped by (quantity, op kind, verdict family), open rows one by
one, out-of-reach entries and failed runs by reason family, row kinds per (source, optimizer)."""
import json
import math
import multiprocessing
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy
import torch

from experiments import tp_reference as runner
from experiments.fuzz.graphs import random_recipe
from experiments.fuzz.run import RETRIED, Undecided, _map, read_lines, timed_record
from experiments.timed import Overtime, WorkerLost, timed_call
from experiments.tp_reference import (format_summary, generic_bases, shrink_tasks, still_real, summary,
                                      verdict_family)
from tensor_engine import ADAM, SGD, Graph, Mono
from tensor_engine.primitives import of
from tensor_engine.torch_ops import ENCODINGS
from tensor_engine.tp.reference import POSITIONS
from tensor_engine.tp.tape import check_regroups
from tests.synthetic_worker import _synthetic_worker


def _row(quantity, name, kind, verdict, op_kind="act"):
    return {"quantity": quantity, "name": name, "step": 0, "op_kind": op_kind, "engine": "0", "tp": "-1/2",
            "kind": kind, "verdict": verdict}


def test_verdict_family_drops_the_row_detail():
    assert verdict_family("TP smaller; the engine predicts r^-1 at this step") == "TP smaller"
    assert verdict_family("LIMIT DIVERGES: logits grow like r^1/2") == "LIMIT DIVERGES"
    assert verdict_family("TP smaller (exactly zero)") == "TP smaller (exactly zero)"


def test_summary_groups_real_rows_and_reasons():
    records = [
        {"source": "zoo", "graph": "a", "optimizer": "sgd", "status": "ran", "rows": [
            _row("forward", "h1", "real", "TP smaller"),
            _row("forward", "h2", "real", "TP smaller; the engine predicts r^-1 at this step"),
            _row("delta", "h1", "onset", "TP smaller; engine's order from step 2"),
            _row("forward", "W", "real", "TP LARGER", op_kind="linear"),
            {**_row("grad", "g", "nondegeneracy", "TP smaller"), "note": "open: rests on 'm'; the limit ..."},
            {**_row("forward", "y", "bound", "TP smaller"), "note": "checked from above only"}],
         "issues": ["assumed: h1 overestimates"], "settings": {"steps": 3}, "fixed_point": 4},
        {"source": "zoo", "graph": "b", "optimizer": "sgd", "status": "ran", "issues": ["no real row: not listed"],
         "settings": {"steps": 3}, "fixed_point": 3,
         "rows": [_row("forward", "h1", "agree", "agree")]},
        {"source": "fuzz", "graph": "3", "optimizer": "adam", "status": "out_of_reach", "rows": [], "out_of_reach": [
            {"name": "s7", "kind": "score_bias", "reason": "op kind 'score_bias' has no limit rule",
             "triage": "unsupported", "where": ""}]},
        {"source": "fuzz", "graph": "4", "optimizer": "adam", "status": "out_of_reach", "rows": [], "out_of_reach": [
            {"name": "s9", "kind": "score_bias", "reason": "op kind 'score_bias' has no limit rule",
             "triage": "unsupported", "where": ""}]},
        {"source": "corpus", "graph": "m", "optimizer": "muon", "status": "timed_out",
         "reason": "over the 1 s deadline"},
    ]
    s = summary(records)
    assert dict(s["real"]) == {
        ("forward", "act", "TP smaller"): ["zoo/a/sgd: h1 step 0 engine 0 TP -1/2",
                                           "zoo/a/sgd: h2 step 0 engine 0 TP -1/2"],
        ("forward", "linear", "TP LARGER"): ["zoo/a/sgd: W step 0 engine 0 TP -1/2"]}
    assert dict(s["kinds"]) == {("zoo", "sgd", "real"): 3, ("zoo", "sgd", "onset"): 1,
                                ("zoo", "sgd", "nondegeneracy"): 1, ("zoo", "sgd", "bound"): 1,
                                ("zoo", "sgd", "agree"): 1}
    assert s["flagged"] == {"zoo/a/sgd": ["assumed: h1 overestimates"]}
    assert s["short"] == {"zoo/a/sgd": 4}
    assert s["open"] == ["zoo/a/sgd: grad g step 0 engine 0 TP -1/2: open: rests on 'm'; the limit ...",
                         "zoo/a/sgd: forward y step 0 engine 0 TP -1/2: checked from above only"]
    assert dict(s["reach"]) == {("unsupported", "score_bias", "op kind '_' has no limit rule"): 2}
    assert dict(s["cut_short"]) == {("timed_out", "over the 1 s deadline"): ["corpus/m/muon"]}
    assert "x1 timed_out | over the 1 s deadline: corpus/m/muon" in format_summary(s)
    assert dict(s["status"]) == {("zoo", "sgd", "ran"): 2, ("fuzz", "adam", "out_of_reach"): 2,
                                 ("corpus", "muon", "timed_out"): 1}


def test_generic_bases_read_the_graph():
    """A dim's own base size wins; growing and fixed dims get their sizes; each stream its base depth."""
    g = Graph()
    vocab, d, one = g.dim("vocab"), g.dim("d", width=1), g.dim("one", base_size=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    pos = g.input("pos", g.dim("ctx", base_size=4), encoding="position_index")
    h = g.add(h, g.linear(pos, d, "pos_embed"), "with_pos")
    g.loss(g.linear(g.linear(h, one, "squeeze"), vocab, "head"))
    assert generic_bases(g) == ({"vocab": 8, "d": 16, "one": 1, "ctx": 4}, {"stream": 2})


def test_generic_bases_size_a_position_input_to_the_limits_positions():
    """An undeclared position index holds the limit's POSITIONS positions (its encoding's `indices`), growing or not."""
    for axes in ({}, {"width": 1}):
        g = Graph()
        d = g.dim("d", width=1)
        h = g.linear(g.input("pos", g.dim("ctx", **axes), encoding="position_index"), d, "pos_embed")
        g.loss(g.linear(g.add(h, g.linear(g.input("tokens", g.dim("vocab")), d, "embed"), "x"), g.dim("out"), "head"))
        assert generic_bases(g)[0]["ctx"] == ENCODINGS["position_index"].indices(POSITIONS) == POSITIONS


def test_generic_bases_keep_a_head_merge_whole():
    """A reshape merging (heads, head_dim) into one dim gets their product: the graph's sizes stay consistent."""
    g = Graph()
    d, heads, head_dim = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    q = g.linear(g.input("x", g.dim("in")), (heads, head_dim), "W_q")
    g.loss(g.linear(g.reshape(q, (g.dim("merged", width=1),), "merge"), d, "W_o"))
    assert generic_bases(g)[0] == {"d": 16, "heads": 16, "head_dim": 8, "in": 8, "merged": 128}


def test_shrink_tasks_take_each_groups_smallest_recipe():
    """One task per real group across optimizers and seeds: the recipe with fewest steps (then lowest seed, then the
    optimizer's order), run for the steps its earliest row needs; zoo and corpus records are not shrunk."""
    seeds = sorted(range(6), key=lambda s: (len(random_recipe(random.Random(s)).steps), s))
    small, large = seeds[0], seeds[-1]

    def record(source, graph, optimizer, *rows):
        return {"source": source, "graph": str(graph), "optimizer": optimizer, "status": "ran", "rows": list(rows)}
    grad = {**_row("grad", "h", "real", "TP smaller"), "step": 2}
    records = [record("fuzz", large, "sgd", _row("forward", "h", "real", "TP smaller")),
               record("fuzz", small, "muon", _row("forward", "h", "real", "TP smaller; detail")),
               record("fuzz", small, "adam", _row("forward", "h", "real", "TP smaller"), grad),
               record("zoo", "mlp", "sgd", _row("delta", "h", "real", "TP smaller"))]
    assert shrink_tasks(records) == {
        '["forward", "act", "TP smaller"]': {"key": '["forward", "act", "TP smaller"]', "seed": small,
                                             "optimizer": "adam", "steps": 1, "run_id": None},
        '["grad", "act", "TP smaller"]': {"key": '["grad", "act", "TP smaller"]', "seed": small,
                                          "optimizer": "adam", "steps": 3, "run_id": None}}


def test_generic_bases_split_a_dim_over_its_declared_part():
    """A reshape splitting a dim into (heads, head_dim) with head_dim declared: heads is the entries over head_dim."""
    g = Graph()
    d, heads, head_dim = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim", base_size=4)
    split = g.reshape(g.linear(g.input("x", g.dim("in")), d, "W"), (heads, head_dim), "split")
    g.loss(g.linear(split, g.dim("out"), "V"))
    base = generic_bases(g)[0]
    assert base["heads"] * base["head_dim"] == base["d"] and base["head_dim"] == 4
    check_regroups(g, base)


def _assert_executed_regroups(graph, base):
    check_regroups(graph, base)
    ctx = SimpleNamespace(size=lambda dim: base[dim.name])
    for op in graph.ops:
        if not op.inputs or not of(op).keeps_entries(op):
            continue
        before, after = [tuple(base[d.name] for d in dims) for dims in (op.inputs[0].dims, op.output.dims)]
        x = torch.arange(6 * math.prod(before), dtype=torch.float64).reshape(2, 3, *before).requires_grad_()
        actual = of(op).run(op, [x], None, ctx)
        expected = x.reshape(2, 3, *after)
        torch.testing.assert_close(actual, expected)
        cotangent = torch.linspace(-1, 1, actual.numel(), dtype=x.dtype).reshape_as(actual)
        (gradient,) = torch.autograd.grad(actual, x, cotangent)
        torch.testing.assert_close(gradient, cotangent.reshape_as(x))


def test_generic_bases_solve_overlapping_regroups_together():
    g = Graph()
    heads, head_dim, k = g.dim("heads", width=1), g.dim("head_dim"), g.dim("k", width=1, base_size=5)
    x, out = g.input("x", g.dim("in")), g.dim("out")
    merged = g.reshape(g.linear(x, (heads, head_dim), "W_q"), (g.dim("merged", width=1),), "merge")
    split = g.reshape(g.linear(x, k, "W_k"), (heads,), "split")
    g.loss(g.add(g.linear(merged, out, "W_o"), g.linear(split, out, "W_s"), "logits"))
    base, _ = generic_bases(g)
    assert base["heads"] == base["k"] == 5
    assert base["merged"] == base["heads"] * base["head_dim"] and base["head_dim"] >= 8
    _assert_executed_regroups(g, base)


def test_generic_bases_solve_two_free_dims_on_each_side():
    g = Graph()
    a, b, c, d = [g.dim(name) for name in "abcd"]
    x = g.input("x", (a, b))
    g.reshape(x, (c, d), "regroup")
    g.reshape(g.input("y", g.dim("exact", base_size=15)), (a, b), "factor")
    base, _ = generic_bases(g)
    assert base["a"] * base["b"] == base["c"] * base["d"] == base["exact"] == 15
    _assert_executed_regroups(g, base)


def test_generic_bases_preserve_encoding_counts_in_regroups():
    g = Graph()
    ctx, part = g.dim("ctx"), g.dim("part")
    x = g.input("pos", ctx, encoding="position_index")
    g.reshape(x, (part, g.dim("two", base_size=2)), "split")
    base, _ = generic_bases(g)
    assert base["ctx"] == POSITIONS and base["two"] == 2
    _assert_executed_regroups(g, base)


@pytest.mark.parametrize("repeated", [False, True])
def test_generic_bases_refuse_inconsistent_exact_or_integer_extents(repeated):
    g = Graph()
    a = g.dim("a", base_size=None if repeated else 3)
    x = g.input("x", (a, a) if repeated else a)
    g.reshape(x, (g.dim("five", base_size=5),), "impossible")
    with pytest.raises(ValueError, match="inconsistent .*regroup extents"):
        generic_bases(g)


def test_generic_bases_grow_the_merged_dim_instead_of_shrinking_a_part():
    g = Graph()
    heads, head_dim, merged = g.dim("heads", width=1), g.dim("head_dim"), g.dim("merged", width=1)
    g.reshape(g.input("x", (heads, head_dim)), (merged,), "merge")
    base, _ = generic_bases(g)
    assert base["heads"] == 16 and base["head_dim"] == 8 and base["merged"] == 128
    _assert_executed_regroups(g, base)


def test_generic_bases_cancel_shared_dims_with_multiplicity():
    g = Graph()
    a, b = g.dim("a"), g.dim("b")
    x = g.input("x", (a, a, b))
    g.reshape(x, (a, g.dim("twelve", base_size=12)), "split")
    base, _ = generic_bases(g)
    assert base["a"] * base["b"] == 12 and base["twelve"] == 12
    _assert_executed_regroups(g, base)


@pytest.fixture(scope="module")
def hang_seconds():
    """A deadline that outlasts the worker's startup on this machine now (three times a measured clean run)."""
    start = time.monotonic()
    timed_call(_synthetic_worker, ("startup",), 120)
    return max(5.0, 3 * (time.monotonic() - start))


def _nested_timed_worker(args):
    mode, seconds, marker = args
    try:
        return timed_call(_synthetic_worker, (mode, marker), seconds)
    except Overtime:
        return {"status": "timed_out"}


def test_deadline_terminates_only_its_native_worker_and_allows_retry(tmp_path, hang_seconds):
    unrelated = multiprocessing.get_context("spawn").Process(target=time.sleep, args=(120,))
    unrelated.start()
    try:
        before = {child.pid for child in multiprocessing.active_children()}
        marker = tmp_path / "started"
        start = time.monotonic()
        with pytest.raises(Overtime):
            timed_call(_synthetic_worker, ("hang", marker), hang_seconds)
        assert marker.exists(), "the native wait must actually start before the deadline"
        assert time.monotonic() - start < hang_seconds + 10
        assert unrelated.is_alive()
        assert {child.pid for child in multiprocessing.active_children()} == before
    finally:
        unrelated.terminate()
        unrelated.join()
        unrelated.close()
    assert timed_call(_synthetic_worker, ("retry",), 60) == {"status": "ran", "value": "retry"}


@pytest.mark.parametrize("workers", [1, 2])
def test_timed_tasks_work_inside_sweep_workers_and_recover(workers, tmp_path, hang_seconds):
    marker = tmp_path / "started"
    items = [("hang", hang_seconds, marker), ("first", 60, None), ("second", 60, None)]
    results = list(_map(_nested_timed_worker, items, workers))
    assert sorted(results, key=lambda r: r.get("value", "")) == [
        {"status": "timed_out"}, {"status": "ran", "value": "first"}, {"status": "ran", "value": "second"}]
    assert marker.exists(), "the nested worker's native wait must start before its deadline"


def test_timed_task_carries_the_workers_exception_and_loss():
    with pytest.raises(ValueError, match="synthetic failure") as raised:
        timed_call(_synthetic_worker, ("refuse",), 60)
    assert "in the timed worker" in "".join(raised.value.__notes__)
    with pytest.raises(WorkerLost, match="code 7"):
        timed_call(_synthetic_worker, ("exit",), 60)
    with pytest.raises(RuntimeError, match="unpicklable _Unpicklable: synthetic"):
        timed_call(_synthetic_worker, ("unpicklable",), 60)


@pytest.mark.parametrize("mode, status, message", [
    ("refuse", "rejected", "ValueError: synthetic failure"), ("crash", "crashed", "RuntimeError: synthetic crash"),
    ("exit", "worker_lost", None), ("memory", "worker_lost", None), ("interrupt", "worker_lost", None),
    ("sysexit", "worker_lost", None), ("unpicklable_result", "crashed", None), ("retry", "ran", None)])
def test_timed_record_classifies_by_the_exception_type(mode, status, message):
    record = timed_record(_synthetic_worker, (mode,), 60)
    assert record["status"] == status
    if message:
        assert record["message"] == message


def test_a_deadline_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        timed_call(_synthetic_worker, ("retry",), 0)


def test_timed_record_reports_a_deadline_as_timed_out():
    record = timed_record(_synthetic_worker, ("hang",), 0.01)
    assert record["status"] == "timed_out" and "0.01 s deadline" in record["reason"]


def _synthetic_task(task):
    source, name, optimizer, settings, seconds, identity, limit_regime = task
    marker = Path(settings["attempt_dir"]) / "attempted"
    mode = "retry" if marker.exists() else "hang"
    result = _nested_timed_worker((mode, settings["hang_seconds"], Path(settings["attempt_dir"]) / "started"))
    marker.touch()
    return {"source": source, "graph": name, "optimizer": optimizer.name, "settings": settings,
            "run_id": identity, **result,
            "rows": [_row("forward", "h", "real", "TP smaller")] if result["status"] == "ran" else []}


def test_sweep_retries_a_real_child_timeout(tmp_path, monkeypatch, hang_seconds):
    monkeypatch.setattr(runner, "OPTIMIZERS", (ADAM,))
    monkeypatch.setattr(runner, "tasks", lambda sources, seeds: [("fuzz", "1")])
    monkeypatch.setattr(runner, "code_identity", lambda: "synthetic-code")
    monkeypatch.setattr(runner, "run_task", _synthetic_task)
    settings = {"attempt_dir": str(tmp_path), "hang_seconds": hang_seconds}
    for _ in range(3):
        runner.sweep(tmp_path, ["fuzz"], [1], settings, 60, 2)
    records = read_lines(tmp_path / runner.RECORDS)
    assert [r["status"] for r in records] == ["timed_out", "ran"]
    assert (tmp_path / "started").exists(), "the first attempt's native wait must start before its deadline"
    assert dict(summary(records)["kinds"]) == {("fuzz", "adam", "real"): 1}


def test_sweep_retries_unsuccessful_optimizers_without_repeating_successes(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "OPTIMIZERS", (SGD, ADAM))
    monkeypatch.setattr(runner, "tasks", lambda sources, seeds: [("fuzz", "1")])
    monkeypatch.setattr(runner, "code_identity", lambda: "code-a")
    submitted = []

    def fake_map(fn, tasks, workers):
        for task in tasks:
            submitted.append(task)
            source, name, optimizer, settings, seconds, identity, limit_regime = task
            status = "timed_out" if len(submitted) == 2 else "ran"
            yield {"source": source, "graph": name, "optimizer": optimizer.name, "settings": settings,
                   "run_id": identity, "status": status,
                   "rows": [] if status == "timed_out" else [_row("forward", "h", "real", "TP smaller")]}

    monkeypatch.setattr(runner, "_map", fake_map)
    settings = {"steps": 1}
    runner.sweep(tmp_path, ["fuzz"], [1], settings, 10, 1)
    runner.sweep(tmp_path, ["fuzz"], [1], settings, 10, 1)
    runner.sweep(tmp_path, ["fuzz"], [1], settings, 10, 1)
    assert [task[2].name for task in submitted] == ["sgd", "adam", "adam"]
    records = read_lines(tmp_path / runner.RECORDS)
    s = runner.summary(records)
    assert dict(s["status"]) == {("fuzz", "sgd", "ran"): 1, ("fuzz", "adam", "ran"): 1}
    assert dict(s["kinds"]) == {("fuzz", "sgd", "real"): 1, ("fuzz", "adam", "real"): 1}
    runner.sweep(tmp_path, ["fuzz"], [1], {"steps": 2}, 10, 1)
    assert [task[2].name for task in submitted[3:]] == ["sgd", "adam"]
    monkeypatch.setattr(runner, "code_identity", lambda: "code-b")
    runner.sweep(tmp_path, ["fuzz"], [1], settings, 10, 1)
    assert [task[2].name for task in submitted[5:]] == ["sgd", "adam"]


def _submitting(monkeypatch, status):
    """Replace the sweep's workers by ones answering ``status`` and listing what was submitted."""
    submitted = []

    def fake_map(fn, tasks, workers):
        for task in tasks:
            submitted.append((task[1], task[2].name))
            source, name, optimizer, settings, seconds, identity, limit_regime = task
            yield {"source": source, "graph": name, "optimizer": optimizer.name, "settings": settings,
                   "run_id": identity, "status": status, "rows": []}

    monkeypatch.setattr(runner, "_map", fake_map)
    return submitted


@pytest.mark.parametrize("status", ["out_of_reach", "rejected", "crashed", "ran"])
def test_sweep_does_not_repeat_a_final_outcome_under_the_same_identity(tmp_path, monkeypatch, status):
    monkeypatch.setattr(runner, "OPTIMIZERS", (ADAM,))
    monkeypatch.setattr(runner, "tasks", lambda sources, seeds: [("fuzz", "1")])
    monkeypatch.setattr(runner, "code_identity", lambda: "code")
    submitted = _submitting(monkeypatch, status)
    for _ in range(3):
        runner.sweep(tmp_path, ["fuzz"], [1], {"steps": 1}, 10, 1)
    assert submitted == [("1", "adam")]
    assert [r["status"] for r in read_lines(tmp_path / runner.RECORDS)] == [status]
    runner.sweep(tmp_path, ["fuzz"], [1], {"steps": 2}, 10, 1)
    assert submitted == [("1", "adam")] * 2


@pytest.mark.parametrize("status", RETRIED)
def test_sweep_repeats_a_cut_short_attempt_even_with_a_longer_deadline(tmp_path, monkeypatch, status):
    monkeypatch.setattr(runner, "OPTIMIZERS", (ADAM,))
    monkeypatch.setattr(runner, "tasks", lambda sources, seeds: [("fuzz", "1")])
    monkeypatch.setattr(runner, "code_identity", lambda: "code")
    submitted = _submitting(monkeypatch, status)
    runner.sweep(tmp_path, ["fuzz"], [1], {"steps": 1}, 10, 1)
    runner.sweep(tmp_path, ["fuzz"], [1], {"steps": 1}, 20, 1)
    assert submitted == [("1", "adam")] * 2


def test_sweep_records_a_skipped_task_once_and_runs_it_when_no_longer_named(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "OPTIMIZERS", (SGD, ADAM))
    monkeypatch.setattr(runner, "tasks", lambda sources, seeds: [("fuzz", "1"), ("fuzz", "2")])
    monkeypatch.setattr(runner, "code_identity", lambda: "code")
    submitted = _submitting(monkeypatch, "ran")
    skip = frozenset({"fuzz/2"})
    for _ in range(2):
        runner.sweep(tmp_path, ["fuzz"], [1, 2], {"steps": 1}, 10, 1, skip=skip)
    records = read_lines(tmp_path / runner.RECORDS)
    assert submitted == [("1", "sgd"), ("1", "adam")]
    skipped = [(r["graph"], r["optimizer"], r["status"], r["reason"]) for r in records if r["status"] == "skipped"]
    assert skipped == [("2", "sgd", "skipped", "named in --skip"), ("2", "adam", "skipped", "named in --skip")]
    assert len(records) == 4
    assert dict(summary(records)["status"]) == {("fuzz", "sgd", "skipped"): 1, ("fuzz", "adam", "skipped"): 1,
                                                ("fuzz", "sgd", "ran"): 1, ("fuzz", "adam", "ran"): 1}
    runner.sweep(tmp_path, ["fuzz"], [1, 2], {"steps": 1}, 10, 1)
    assert submitted[2:] == [("2", "sgd"), ("2", "adam")]


def test_run_identity_includes_optimizer_and_settings_but_not_the_deadline():
    from tensor_engine.calculus import Chain, Elementwise
    settings = {"steps": 1, "sample": 16}
    identity = runner.run_identity("code", settings, ADAM)
    assert identity == runner.run_identity("code", dict(reversed(list(settings.items()))), ADAM)
    assert identity != runner.run_identity("code", {**settings, "steps": 2}, ADAM)
    assert identity != runner.run_identity("code", settings, Chain(Elementwise(power=2), "adam"))
    assert identity != runner.run_identity("other", settings, ADAM)


def _tree(root):
    (root / "tensor_engine").mkdir(parents=True)
    for tree in runner.SOURCE_TREES[1:]:
        (root / tree).mkdir()
    (root / "pyproject.toml").write_text("# deps\n")
    return root / "tensor_engine" / "lazy.py"


def test_code_identity_covers_a_module_nobody_imported(tmp_path):
    """Modules imported lazily (inside a function) are hashed too: the identity reads the source trees, not
    `sys.modules`."""
    source = _tree(tmp_path)
    source.write_text("# a\n")
    original = runner.code_identity(tmp_path)
    source.write_text("# b\n")
    assert runner.code_identity(tmp_path) != original


@pytest.mark.parametrize("tree", runner.SOURCE_TREES)
def test_code_identity_changes_with_every_source_tree(tmp_path, tree):
    _tree(tmp_path)
    original = runner.code_identity(tmp_path)
    (tmp_path / tree / "added.py").write_text("")
    assert runner.code_identity(tmp_path) != original


@pytest.mark.parametrize("library", [torch, np, scipy])
def test_code_identity_changes_with_pyproject_and_library_versions(tmp_path, monkeypatch, library):
    _tree(tmp_path)
    original = runner.code_identity(tmp_path)
    monkeypatch.setattr(library, "__version__", "0.0.0")
    assert runner.code_identity(tmp_path) != original
    monkeypatch.undo()
    (tmp_path / "pyproject.toml").write_text("# other\n")
    assert runner.code_identity(tmp_path) != original


def test_code_identity_of_the_real_checkout_covers_the_lazily_imported_engine_modules():
    sources = {p.relative_to(runner.ROOT).as_posix() for t in runner.SOURCE_TREES
               for p in (runner.ROOT / t).rglob("*.py")}
    assert {"tensor_engine/step_constants.py", "tensor_engine/probes.py", "experiments/timed.py",
            "tools/desiderata_scan.py"} <= sources


@pytest.mark.parametrize("status", RETRIED + ("crashed",))
def test_still_real_is_undecided_when_the_run_did_not_complete(monkeypatch, status):
    monkeypatch.setattr(runner, "timed_record", lambda fn, args, seconds: {"status": status, "reason": "why"})
    recipe = random_recipe(random.Random(30))
    with pytest.raises(Undecided, match=status):
        still_real(("forward", "act", "TP smaller"), ADAM, {}, 10)(recipe)


@pytest.mark.parametrize("record, expected", [
    ({"status": "ran", "rows": [_row("forward", "h", "real", "TP smaller; detail")]}, True),
    ({"status": "ran", "rows": [_row("forward", "h", "agree", "agree")]}, False),
    ({"status": "out_of_reach", "rows": []}, False),
    ({"status": "rejected", "message": "ValueError: no"}, False)])
def test_still_real_decides_from_a_completed_comparison(monkeypatch, record, expected):
    monkeypatch.setattr(runner, "timed_record", lambda fn, args, seconds: record)
    recipe = random_recipe(random.Random(30))
    assert still_real(("forward", "act", "TP smaller"), ADAM, {}, 10)(recipe) is expected


def test_a_shrink_stops_undecided_and_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "timed_record", lambda fn, args, seconds: {"status": "timed_out", "reason": "slow"})
    (tmp_path / runner.RECORDS).write_text(json.dumps(
        {"source": "fuzz", "graph": "30", "optimizer": "adam", "status": "ran",
         "rows": [_row("forward", "h", "real", "TP smaller")]}) + "\n")
    runner.shrink(tmp_path, 5, 10, 1)
    runner.shrink(tmp_path, 5, 10, 1)
    shrinks = read_lines(tmp_path / runner.SHRINKS)
    assert [(s["status"], s["message"]) for s in shrinks] == [("undecided", "timed_out: slow")] * 2


def test_summary_does_not_count_duplicate_successful_rows():
    record = {"source": "zoo", "graph": "a", "optimizer": "sgd", "status": "ran", "run_id": "a",
              "rows": [_row("forward", "h", "real", "TP smaller")]}
    cut = {**record, "status": "timed_out", "rows": [], "reason": "over the 1 s deadline"}
    records = [record, record, cut]
    assert dict(summary(records)["kinds"]) == {("zoo", "sgd", "real"): 1}
    records.append({**cut, "run_id": "new-code"})
    assert dict(summary(records)["kinds"]) == {}
    assert dict(summary(records)["status"]) == {("zoo", "sgd", "timed_out"): 1}
    records.append({**record, "run_id": "new-code"})
    assert dict(summary(records)["kinds"]) == {("zoo", "sgd", "real"): 1}


def test_a_shrink_is_redone_when_the_source_run_or_the_budget_changes(tmp_path, monkeypatch):
    calls = []

    def fake(args):
        task, budget, seconds = args
        calls.append((task["run_id"], budget))
        return {**task, "budget": budget, "settings": {}, "status": "shrunk"}
    monkeypatch.setattr(runner, "run_shrink", fake)
    monkeypatch.setattr(runner, "_map", lambda fn, items, workers: map(fn, items))

    def source(run_id):
        (tmp_path / runner.RECORDS).write_text(json.dumps(
            {"source": "fuzz", "graph": "30", "optimizer": "adam", "status": "ran", "run_id": run_id,
             "rows": [_row("forward", "h", "real", "TP smaller")]}) + "\n")
    source("code-a")
    runner.shrink(tmp_path, 5, 10, 1)
    runner.shrink(tmp_path, 5, 10, 1)
    assert calls == [("code-a", 5)]
    runner.shrink(tmp_path, 6, 10, 1)
    source("code-b")
    runner.shrink(tmp_path, 6, 10, 1)
    assert calls == [("code-a", 5), ("code-a", 6), ("code-b", 6)]


def test_a_run_with_no_row_is_listed_in_the_summary():
    ran = {"source": "zoo", "graph": "a", "optimizer": "sgd", "status": "ran", "run_id": "x", "rows": [],
           "settings": {"steps": 3}}
    s = summary([ran])
    assert s["empty"] == ["zoo/a/sgd"]
    assert "ran with no row" in format_summary(s) and "  zoo/a/sgd" in format_summary(s)


def test_a_failing_fixed_point_keeps_the_limit_rows_and_is_reported(monkeypatch):
    row = SimpleNamespace(quantity="forward", name="h", step=0, engine=None, tp=None, kind="agree", verdict="agree",
                          note="")
    monkeypatch.setattr(runner, "derive_for", lambda graph, optimizer: SimpleNamespace(issues=[]))
    monkeypatch.setattr(runner, "base_lr", lambda graph, optimizer: 1.0)
    monkeypatch.setattr(runner, "op_kinds", lambda graph: {})
    monkeypatch.setattr(runner, "limit_reference",
                        lambda *a, **k: SimpleNamespace(rows=[row], applicable=True, out_of_reach=[]))

    def refuse(derivation, optimizer):
        raise ValueError("no fixed point")
    monkeypatch.setattr(runner, "orders", refuse)
    entry = runner._entry(None, {}, {}, ADAM, {}, False)
    assert entry["status"] == "ran" and len(entry["rows"]) == 1 and entry["fixed_point"] is None
    assert "no fixed point" in entry["fixed_point_error"] and "stage" not in entry
    s = summary([{"source": "zoo", "graph": "a", "optimizer": "adam", "run_id": "x", "settings": {"steps": 3},
                  **entry}])
    assert [k[0] for k in s["reach"]] == ["fixed_point"]
