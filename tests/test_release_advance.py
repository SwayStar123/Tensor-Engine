import json
import subprocess
from pathlib import Path

from experiments.release import advance, sweep


def _finish(root, configs, edge=False):
    for config in configs:
        path = root / "runs" / config["name"]
        path.mkdir(parents=True, exist_ok=True)
        center = min(c["log2_lr"] for c in configs) if edge else sweep.PROTOCOL["centres"][config["arch"]][config["arm"]]
        row = {**config, "config": config, "finished": True, "nonembedding_params": config["width"] ** 2 * config["depth"], "val_loss": (config["log2_lr"] - center) ** 2, "test_loss": 1.0}
        (path / "final.json").write_text(json.dumps(row))
        (path / "config.json").write_text(json.dumps(config))


def test_empty_tree_starts_all_landscape_grids(tmp_path):
    state, due, _ = advance.decide(tmp_path, "small")
    assert state == "submit"
    assert due == advance.Due("grid", ("W", "L", "D", "P"), "grid")


def test_completed_interior_grids_advance_to_seeds(tmp_path):
    due = advance.BASE[0]
    configs = advance.expected(due, "small", tmp_path)
    _finish(tmp_path, configs)
    state, next_due, _ = advance.decide(tmp_path, "small")
    assert state == "submit"
    assert next_due.key == "seeds"


def test_edge_minimum_extends_before_seeds(tmp_path):
    configs = advance.expected(advance.BASE[0], "small", tmp_path)
    _finish(tmp_path, configs, edge=True)
    state, due, _ = advance.decide(tmp_path, "small")
    assert state == "submit"
    assert due.key == "extend"
    assert advance.expected(due, "small", tmp_path)


def test_failed_run_stops_the_ladder(tmp_path):
    configs = advance.expected(advance.BASE[0], "small", tmp_path)
    _finish(tmp_path, configs)
    path = tmp_path / "runs" / configs[0]["name"] / "final.json"
    row = json.loads(path.read_text())
    row["finished"] = False
    path.write_text(json.dumps(row))
    state, due, reason = advance.decide(tmp_path, "small")
    assert state == "failed"
    assert due.key == "grid"
    assert configs[0]["name"] in reason


def test_submitted_phase_is_not_resubmitted(tmp_path):
    log = tmp_path / "advance" / "log.jsonl"
    log.parent.mkdir()
    log.write_text(json.dumps({"kind": "phase", "variant": "small", "phase": "grid", "jobs": ["123"]}) + "\n")
    state, due, _ = advance.decide(tmp_path, "small", active_jobs=["123"])
    assert state == "waiting"
    assert due.key == "grid"


def _transfer_rows(gap):
    rows = []
    for gauge in ("mup", "unit"):
        for seed, loss in enumerate((1.0, 1.1, 0.9), 1):
            rows.append({"stage": "X", "arch": "deepseek", "gauge": gauge, "transfer_source": "own", "seed": seed, "log2_lr": -8.0, "test_loss": loss})
            rows.append({"stage": "X", "arch": "deepseek", "gauge": gauge, "transfer_source": "llama-zero", "seed": seed, "log2_lr": -8.0, "test_loss": loss + gap})
    return rows


def test_xtarget_criterion_both_ways():
    assert advance.transfer_qualifies(_transfer_rows(0.1))
    assert not advance.transfer_qualifies(_transfer_rows(0.5))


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
        assert row["log2_lr"] == sweep.best_lr([
            {**config, "val_loss": (config["log2_lr"] - sweep.PROTOCOL["centres"][config["arch"]]["sp"]) ** 2}
            for config in source
        ])


def test_advance_prints_only_the_plan_that_advance_sh_parses(tmp_path, capsys):
    advance.main(["--variant", "small", "--root", str(tmp_path)])
    plan = json.loads(capsys.readouterr().out)    # sweep.generate must not print into the plan
    assert plan["state"] == "submit" and plan["phase"] == "grid"
