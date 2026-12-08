import json
import shutil
import pytest
from experiments.release import advance, analyze, sweep
from tests.release_fixtures import due_looks, write_planted, write_run


def _finish(root, configs, edge=False, jitter=0.0):
    """Finished runs on a parabola in log2 lr, ``jitter`` apart per seed (the spread P's seed count needs)."""
    for config in configs:
        center = min(c["log2_lr"] for c in configs) if edge else sweep.PROTOCOL["centres"][config["arch"]][config["arm"]]
        write_run(
            root, config, finished=True, nonembedding_params=config["width"] ** 2 * config["depth"],
            val_loss=(config["log2_lr"] - center) ** 2 + jitter * (config["seed"] - 2), test_loss=1.0,
        )


def _diverge(root, configs):
    for config in configs:
        path = root / "runs" / config["name"] / "final.json"
        row = json.loads(path.read_text())
        row.update(finished=False, diverged=17, val_loss=None, test_loss=None)    # as train.py writes it
        path.write_text(json.dumps(row))


def _curves(configs):
    curves = {}
    for c in configs:
        key = (c["stage"], c["arch"], c["arm"], c["width"], c["depth"], c["tokens"])
        curves.setdefault(key, []).append(c)
    return [sorted(curve, key=lambda c: c["log2_lr"]) for curve in curves.values()]


def test_empty_tree_starts_all_landscape_grids(tmp_path):
    state, due, _, _ = advance.decide(tmp_path, "small")
    assert state == "submit"
    assert due == advance.Due("grid", ("W", "L", "D", "P"), "grid")


def test_completed_interior_grids_advance_to_seeds(tmp_path):
    due = advance.BASE[0]
    configs = advance.expected(due, "small", tmp_path)
    _finish(tmp_path, configs)
    state, next_due, _, _ = advance.decide(tmp_path, "small")
    assert state == "submit"
    assert next_due.key == "seeds"


def test_edge_minimum_extends_before_seeds(tmp_path):
    configs = advance.expected(advance.BASE[0], "small", tmp_path)
    _finish(tmp_path, configs, edge=True)
    state, due, _, _ = advance.decide(tmp_path, "small")
    assert state == "submit"
    assert due.key == "extend"
    assert advance.expected(due, "small", tmp_path)


def test_diverged_high_edge_is_a_result_not_a_minimum(tmp_path):
    configs = advance.expected(advance.BASE[0], "small", tmp_path)
    _finish(tmp_path, configs)
    _diverge(tmp_path, [curve[-1] for curve in _curves(configs)])
    state, due, _, _ = advance.decide(tmp_path, "small")
    assert (state, due.key) == ("submit", "seeds")    # interior minima: no extension, and no failure
    seeds = advance.expected(due, "small", tmp_path)
    gated = lambda c: c["stage"] == "W" and c["arm"] in ("engine", "sp")    # gate 2.1's arms
    offsets = lambda chosen: {c["log2_lr"] - sweep.PROTOCOL["centres"][c["arch"]][c["arm"]] for c in seeds
                              if gated(c) == chosen}
    assert offsets(False) == {-0.5, 0.0, 0.5}    # other stages, and W's muP
    assert offsets(True) == {-1.5, -1.0, -0.5, 0.0, 0.5, 1.0}    # seed 1's grid up to its diverged edge
    assert any(c["stage"] == "W" and c["arm"] == "mup" for c in seeds)


def test_crashed_run_stops_the_ladder(tmp_path):
    configs = advance.expected(advance.BASE[0], "small", tmp_path)
    _finish(tmp_path, configs)
    path = tmp_path / "runs" / configs[0]["name"] / "final.json"
    row = json.loads(path.read_text())
    row["finished"] = False    # unfinished and not diverged
    path.write_text(json.dumps(row))
    state, due, reason, _ = advance.decide(tmp_path, "small")
    assert state == "failed"
    assert due.key == "grid"
    assert configs[0]["name"] in reason and "--retry" in reason


def test_submitted_phase_is_not_resubmitted(tmp_path):
    log = tmp_path / "advance" / "log.jsonl"
    log.parent.mkdir()
    log.write_text(json.dumps({"kind": "phase", "variant": "small", "phase": "grid", "jobs": ["123"]}) + "\n")
    state, due, _, jobs = advance.decide(tmp_path, "small", active_jobs=["123", "9"])
    assert (state, due.key, jobs) == ("waiting", "grid", ["123"])    # a follow-up then waits on the phase's jobs
    with log.open("a") as stream:
        stream.write(json.dumps({"kind": "followup", "variant": "small", "phase": "grid", "jobs": ["9"]}) + "\n")
    assert advance.decide(tmp_path, "small", active_jobs=["123", "9"])[3] == []    # one is queued already


@pytest.fixture(scope="module")
def proxy(tmp_path_factory):
    """P (both architectures, to the end of its κ looks) and every role scan, as the ladder runs them on the planted
    landscape: DeepSeek's exploratory phases are derivable from it."""
    root = tmp_path_factory.mktemp("proxy")
    for phase in ("grid", "extend", "seeds"):
        write_planted(root, sweep.generate("small", "P", phase, root / "runs"))
    while looks := due_looks("small", "P", root / "runs"):
        write_planted(root, looks)
    while scan := sweep.generate("small", "X", "xroles", root / "runs"):
        write_planted(root, scan)
    return root


def _design(root):
    return analyze.arch_design(sweep._results(root / "runs"), "deepseek")


def _own(seed):
    """DeepSeek's own constants' val loss: a seed spread far above Δ, shared by every arm paired with it."""
    return 1.0 + 0.1 * (seed - 3)


def _write(root, configs, val):
    """Runs of ``configs`` at val loss ``val(config)`` (None: diverged), test loss 1."""
    for config in configs:
        loss = val(config)
        write_run(root, config, val_loss=loss, test_loss=None if loss is None else 1.0, finished=loss is not None,
                  diverged=None if loss is not None else 17, gpu_seconds=3600.0)


def _phase(root, phase, source=None):
    return [c for c in sweep.generate("small", "X", phase, root / "runs")
            if c["arch"] == "deepseek" and source in (None, c["transfer_source"])]


def _exploratory(root, proxy, zero, retuned=None, best=2, own=_own):
    """``proxy`` with DeepSeek's exploratory runs: (a) at ``own(seed)``, (b) at ``zero(seed)``; with ``retuned``, (c)'s
    grid with its seed-1 best at index ``best`` and its seeds at ``retuned(seed)``. Returns the runs."""
    shutil.copytree(proxy, root, dirs_exist_ok=True)
    _write(root, _phase(root, "xfinal"), lambda c: own(c["seed"]))
    _write(root, _phase(root, "xtransfer", "llama-zero"), lambda c: zero(c["seed"]))
    if retuned:
        grid = _phase(root, "xtransfer", "llama-retuned")
        _write(root, grid, lambda c: own(1) + 1.0 + abs(c["log2_lr"] - grid[best]["log2_lr"]))
        _write(root, _phase(root, "xtransfer-seeds"), lambda c: retuned(c["seed"]))
    return sweep._results(root / "runs")


def test_xtarget_criterion_both_ways(tmp_path, proxy):
    delta = _design(proxy)["delta"]
    assert sweep.qualifying_transfers(_exploratory(tmp_path / "close", proxy, lambda seed: _own(seed) + delta / 4))
    assert not sweep.qualifying_transfers(_exploratory(tmp_path / "far", proxy, lambda seed: _own(seed) + 4 * delta))


def test_advance_prints_only_the_plan_that_advance_sh_parses(tmp_path, capsys):
    advance.main(["--variant", "small", "--root", str(tmp_path)])
    plan = json.loads(capsys.readouterr().out)    # sweep.generate must not print into the plan
    assert plan["state"] == "submit" and plan["phase"] == "grid" and plan["jobs"] == []
