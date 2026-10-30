import json
import subprocess
from pathlib import Path

import pytest

from experiments.release import advance, analyze, sweep


def _finish(root, configs, edge=False):
    for config in configs:
        path = root / "runs" / config["name"]
        path.mkdir(parents=True, exist_ok=True)
        center = min(c["log2_lr"] for c in configs) if edge else sweep.PROTOCOL["centres"][config["arch"]][config["arm"]]
        row = {**config, "config": config, "finished": True, "nonembedding_params": config["width"] ** 2 * config["depth"], "val_loss": (config["log2_lr"] - center) ** 2, "test_loss": 1.0}
        (path / "final.json").write_text(json.dumps(row))
        (path / "config.json").write_text(json.dumps(config))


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
    assert {c["log2_lr"] - sweep.PROTOCOL["centres"][c["arch"]][c["arm"]] for c in seeds} == {-0.5, 0.0, 0.5}


def test_diverged_high_edge_with_a_low_edge_minimum_extends_downwards(tmp_path):
    configs = advance.expected(advance.BASE[0], "small", tmp_path)
    _finish(tmp_path, configs, edge=True)
    _diverge(tmp_path, [curve[-1] for curve in _curves(configs)])
    state, due, _, _ = advance.decide(tmp_path, "small")
    assert (state, due.key) == ("submit", "extend")
    extension = advance.expected(due, "small", tmp_path)
    assert len(extension) == 2 * len(_curves(configs))
    for c in extension:
        low = sweep.half_grid(sweep.PROTOCOL["centres"][c["arch"]][c["arm"]], sweep.PROTOCOL["grid_points"][c["stage"]])[0]
        assert c["log2_lr"] in (low - 1, low - 0.5)


def test_extension_happens_once_even_if_the_minimum_stays_at_the_new_edge(tmp_path):
    configs = advance.expected(advance.BASE[0], "small", tmp_path)
    _finish(tmp_path, configs, edge=True)
    extension = advance.expected(advance.BASE[1], "small", tmp_path)
    _finish(tmp_path, extension, edge=True)    # the new lowest point is best again
    names = sorted(c["name"] for c in advance.expected(advance.BASE[1], "small", tmp_path))
    assert names == sorted(c["name"] for c in extension)
    state, due, _, _ = advance.decide(tmp_path, "small")
    assert (state, due.key) == ("submit", "seeds")


def test_a_fully_diverged_curve_stops_the_ladder_with_the_reason(tmp_path):
    configs = advance.expected(advance.BASE[0], "small", tmp_path)
    _finish(tmp_path, configs)
    curve = _curves(configs)[0]
    _diverge(tmp_path, curve)
    state, due, reason, _ = advance.decide(tmp_path, "small")
    assert (state, due.key) == ("failed", "extend")
    assert "every run diverged" in reason and curve[0]["name"] in reason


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


def test_retry_rearms_a_phase_whose_runs_outlived_its_jobs(tmp_path):
    log = tmp_path / "advance" / "log.jsonl"
    log.parent.mkdir()
    log.write_text(json.dumps({"kind": "phase", "variant": "small", "phase": "grid", "jobs": ["123"]}) + "\n")
    state, due, reason, _ = advance.decide(tmp_path, "small")
    assert (state, due.key) == ("failed", "grid") and "missing run" in reason
    (tmp_path / "advance" / "STOPPED").write_text(reason)
    assert advance.decide(tmp_path, "small")[0] == "stopped"
    state, due, _, _ = advance.decide(tmp_path, "small", retry=True)
    assert (state, due.key) == ("submit", "grid")
    assert advance.decide(tmp_path, "small", active_jobs=["123"], retry=True)[0] == "waiting"    # never twice at once


def test_submitted_phase_is_not_resubmitted(tmp_path):
    log = tmp_path / "advance" / "log.jsonl"
    log.parent.mkdir()
    log.write_text(json.dumps({"kind": "phase", "variant": "small", "phase": "grid", "jobs": ["123"]}) + "\n")
    state, due, _, jobs = advance.decide(tmp_path, "small", active_jobs=["123", "9"])
    assert (state, due.key, jobs) == ("waiting", "grid", ["123"])    # a follow-up then waits on the phase's jobs
    with log.open("a") as stream:
        stream.write(json.dumps({"kind": "followup", "variant": "small", "phase": "grid", "jobs": ["9"]}) + "\n")
    assert advance.decide(tmp_path, "small", active_jobs=["123", "9"])[3] == []    # one is queued already


def _x(gauge, source, seed, lr, val, test):
    return {
        "name": f"{gauge}-{source}-{lr}-s{seed}", "stage": "X", "arch": "deepseek", "gauge": gauge, "transfer_source": source,
        "seed": seed, "log2_lr": lr, "role_lr": {"in": 2.0} if source != "own" else {"in": 0.5}, "val_loss": val, "test_loss": test,
    }


def _transfer_rows(gap, gauges=("mup", "unit")):
    rows = []    # the qualification gap is in val loss; test loss is None, so a test-based criterion would see only divergence
    for gauge in ("mup", "unit"):
        for seed, loss in enumerate((1.0, 1.1, 0.9), 1):
            rows.append(_x(gauge, "own", seed, -8.0, loss, None))
            rows.append(_x(gauge, "llama-zero", seed, -8.0, loss + (gap if gauge in gauges else 1.0), None))
    return rows


def test_xtarget_criterion_both_ways():
    assert sweep.qualifying_transfers(_transfer_rows(0.1))
    assert not sweep.qualifying_transfers(_transfer_rows(0.5))


def test_diverged_selection_inputs_count_as_infinite_loss():
    rows = [{"name": f"r{lr}", "seed": 1, "log2_lr": lr, "val_loss": loss} for lr, loss in ((-9, None), (-8, 2.0), (-7, 1.0))]
    assert analyze.best_lr(rows) == -7
    assert not sweep.qualifying_transfers([{**row, "val_loss": None} if row["transfer_source"] == "llama-zero" and row["seed"] == 2 else row for row in _transfer_rows(0.1)])
    assert sweep.qualifying_transfers([{**row, "val_loss": None} if row["transfer_source"] == "own" and row["seed"] == 1 else row for row in _transfer_rows(0.5)])


def test_retuned_transfer_qualifies_only_at_its_seed_1_val_best_point():
    own = [row for row in _transfer_rows(1.0) if row["transfer_source"] == "own"]
    grid = [_x("mup", "llama-retuned", 1, lr, 2.0 + abs(lr + 9), 1.0) for lr in (-10.0, -9.5, -9.0, -8.5, -8.0)]
    seeds = [_x("mup", "llama-retuned", seed, -9.0, 2.0, 1.0) for seed in (2, 3)]
    off_best = [_x("mup", "llama-retuned", seed, -8.0, 1.0, 9.0) for seed in (2, 3)]    # 3 seeds within noise, not the best point
    assert not sweep.qualifying_transfers(own + grid + seeds + off_best)
    good = [{**row, "val_loss": 1.0} if row["log2_lr"] == -9.0 else row for row in grid + seeds]
    assert [[row["name"] for row in point] for point in sweep.qualifying_transfers(own + good)] == [
        ["mup-llama-retuned--9.0-s1", "mup-llama-retuned--9.0-s2", "mup-llama-retuned--9.0-s3"]
    ]


def _xtarget(tmp_path, rows):
    for row in rows:    # xtarget reads only these rows: a minimal X-stage config each
        config = sweep.base_config("small", "X", "deepseek", "engine", 512, 2, row["log2_lr"], row["seed"])
        config.update(gauge=row["gauge"], transfer_source=row["transfer_source"], role_lr=row["role_lr"], name=row["name"])
        path = tmp_path / "runs" / row["name"]
        path.mkdir(parents=True)
        (path / "final.json").write_text(json.dumps({**config, "config": config, "finished": True, "val_loss": row["val_loss"], "test_loss": row["test_loss"]}))
        (path / "config.json").write_text(json.dumps(config))
    return sweep.generate("small", "XT", "xtarget", tmp_path / "runs")


def test_xtarget_is_one_run_in_the_only_qualifying_gauge(tmp_path):
    (run,) = _xtarget(tmp_path, _transfer_rows(0.1, gauges=("unit",)))
    assert (run["stage"], run["gauge"], run["transfer_source"], run["log2_lr"], run["seed"], run["role_lr"]) == ("XT", "unit", "llama-zero", -8.0, 1, {"in": 2.0})
    w, d = sweep._shape("T", "deepseek", "small")[0]
    engine = sweep.base_config("small", "T", "deepseek", "engine", w, d, -8.0, 1)
    assert {key: run[key] for key in ("width", "depth", "batch_seqs", "tokens", "reference")} == {
        key: engine[key] for key in ("width", "depth", "batch_seqs", "tokens", "reference")
    }    # the T shape, transferred from the proxy like the Engine target run


def test_xtarget_selects_the_qualifying_pair_by_val_not_test(tmp_path):
    rows = []
    for row in _transfer_rows(0.1):
        if row["transfer_source"] == "llama-zero":
            val_gap, test = (0.15, 0.5) if row["gauge"] == "mup" else (0.05, 5.0)
            row = {**row, "val_loss": row["val_loss"] - 0.1 + val_gap, "test_loss": test}
        rows.append(row)
    assert len(sweep.qualifying_transfers(rows)) == 2    # unit's test loss is far outside noise, yet it qualifies on val
    (run,) = _xtarget(tmp_path, rows)
    assert run["gauge"] == "unit"    # mup has the lower test loss, unit the lower val mean


def test_xtarget_refuses_when_no_transfer_qualifies(tmp_path):
    with pytest.raises(ValueError, match="xtarget is not due"):
        _xtarget(tmp_path, _transfer_rows(0.5))


def test_ladder_runs_the_unit_global_seeds_between_the_global_grid_and_the_role_scans(tmp_path):
    keys = []
    while not keys or keys[-1] != "xroles-in":
        state, due, reason, _ = advance.decide(tmp_path, "small")
        assert state == "submit", reason
        configs = advance.expected(due, "small", tmp_path)
        if due.key == "xglobal-seeds":
            rows = sweep._results(tmp_path / "runs")
            assert sorted((c["arch"], c["seed"], c["gauge"], c["log2_lr"], c["role_lr"]) for c in configs) == sorted(
                (arch, seed, "unit", sweep.proxy_lr(rows, arch, gauge="unit"), {}) for arch in ("llama", "deepseek") for seed in (2, 3)
            )
        _finish(tmp_path, configs)
        keys.append(due.key)
    assert keys[-3:] == ["xglobal", "xglobal-seeds", "xroles-in"]


def test_stage3_refuses_without_explicit_go(tmp_path):
    summary = tmp_path / "collect" / "2" / "summary.md"
    summary.parent.mkdir(parents=True)
    summary.write_text("| 2.1 gate | criterion | **PASS** |\n")
    result = subprocess.run(
        ["bash", "experiments/release/slurm/stage3.sh", "--dry-run"],
        cwd=Path(__file__).parents[1],
        env={"PATH": "/usr/bin:/bin", "RELEASE_ROOT": str(tmp_path)},
        text=True,
        capture_output=True,
    )
    assert result.returncode == 1
    assert "GO_MEDIUM" in result.stderr


def test_target_sp_followup_adds_two_best_point_seeds(tmp_path):
    for stage in ("W", "P"):
        _finish(tmp_path, sweep.generate("small", stage, "grid", tmp_path / "runs"))
    grid = sweep.generate("small", "T", "target", tmp_path / "runs")
    _finish(tmp_path, grid)
    followup = sweep.generate("small", "T", "target-seeds", tmp_path / "runs")
    assert sorted((row["arch"], row["seed"]) for row in followup) == [
        ("deepseek", 2),
        ("deepseek", 3),
        ("llama", 2),
        ("llama", 3),
    ]
    for row in followup:
        source = [config for config in grid if config["arch"] == row["arch"] and config["arm"] == "sp" and config["seed"] == 1 and not config.get("transfer_source")]
        assert row["log2_lr"] == analyze.best_lr([
            {**config, "val_loss": (config["log2_lr"] - sweep.PROTOCOL["centres"][config["arch"]]["sp"]) ** 2}
            for config in source
        ])


def test_target_sp_center_skips_a_diverged_w_edge(tmp_path):
    configs = sweep.generate("small", "W", "grid", tmp_path / "runs")
    _finish(tmp_path, configs)
    rows = sweep._results(tmp_path / "runs")
    clean = sweep.target_sp_center(rows, "llama", 2**28)
    _diverge(tmp_path, [curve[-1] for curve in _curves(configs) if curve[0]["arm"] == "sp"])
    assert sweep.target_sp_center(sweep._results(tmp_path / "runs"), "llama", 2**28) == clean    # the parabola uses only the optimum's neighbours


def test_advance_prints_only_the_plan_that_advance_sh_parses(tmp_path, capsys):
    advance.main(["--variant", "small", "--root", str(tmp_path)])
    plan = json.loads(capsys.readouterr().out)    # sweep.generate must not print into the plan
    assert plan["state"] == "submit" and plan["phase"] == "grid" and plan["jobs"] == []


def test_proxy_lr_reads_p_in_the_mup_gauge_and_the_unit_global_grid_in_the_unit_gauge(tmp_path):
    _finish(tmp_path, sweep.generate("small", "P", "grid", tmp_path / "runs"))
    before = {arch: sweep.proxy_lr(sweep._results(tmp_path / "runs"), arch) for arch in ("llama", "deepseek")}
    xglobal = sweep.generate("small", "X", "xglobal", tmp_path / "runs")
    lowest = {arch: min(c["log2_lr"] for c in xglobal if c["arch"] == arch) for arch in before}
    assert {c["gauge"] for c in xglobal} == {"unit"}
    for config in xglobal:    # each curve's best is its lowest point, which differs from P's best
        path = tmp_path / "runs" / config["name"]
        path.mkdir(parents=True)
        (path / "final.json").write_text(json.dumps({**config, "config": config, "finished": True, "val_loss": config["log2_lr"] - lowest[config["arch"]] - 1}))
        (path / "config.json").write_text(json.dumps(config))
    rows = sweep._results(tmp_path / "runs")
    for arch in before:
        assert before[arch] != lowest[arch]
        assert sweep.proxy_lr(rows, arch) == before[arch]
        assert sweep.proxy_lr(rows, arch, gauge="unit") == lowest[arch]
