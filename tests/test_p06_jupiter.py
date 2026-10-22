import json
import math
import pytest

from experiments import p06_jupiter as p06


def test_task_lists_are_deterministic_and_unique(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    p06.write_tasks(first, p06.EXPERIMENTS)
    p06.write_tasks(second, p06.EXPERIMENTS)
    for name in p06.EXPERIMENTS:
        a = (first / f"p06_{name}.txt").read_text().splitlines()
        b = (second / f"p06_{name}.txt").read_text().splitlines()
        assert a == b
        assert len(a) == len(set(a)) == len(p06.MATRIX[name])
        assert a[0].endswith(f"run {name} 0000")

    for name in ("hyperp", "rank"):
        for task in p06.MATRIX[name]:
            axis = task.args[task.args.index("--axis") + 1]
            assert ("--width" in task.args) == (axis == "depth")
            assert ("--depth" in task.args) == (axis == "width")


def test_run_uses_own_shard_and_done_is_an_idempotence_marker(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    calls = []
    monkeypatch.setattr(p06.subprocess, "run", lambda command, check: calls.append(command) or type("R", (), {"returncode": 0})())
    assert p06.run_task("lora", "0000") == 0
    assert calls[0][-2:] == ["--out", str(tmp_path / "p06/lora/0000.jsonl")]
    assert (tmp_path / "p06/lora/0000.done").is_file()
    assert p06.run_task("lora", "0000") == 0
    assert len(calls) == 1


def test_run_propagates_failure_without_done(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    monkeypatch.setattr(p06.subprocess, "run", lambda command, check: type("R", (), {"returncode": 7})())
    assert p06.run_task("rank", "0000") == 7
    assert not (tmp_path / "p06/rank/0000.done").exists()


def test_collect_merges_completed_shards_and_records_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    folder = tmp_path / "p06/lora"
    folder.mkdir(parents=True)
    record = _lora_rows()[0]
    (folder / "0000.jsonl").write_text(json.dumps(record) + "\n")
    (folder / "0000.done").touch()
    monkeypatch.setattr(p06, "MATRIX", {**p06.MATRIX, "lora": p06.MATRIX["lora"][:2]})
    monkeypatch.setattr(p06.subprocess, "run", lambda *args, **kwargs: type("R", (), {"returncode": 0})())
    p06.collect(("lora",))
    assert json.loads((tmp_path / "p06/summary/lora.jsonl").read_text()) == record
    assert "L1 INCOMPLETE missing 0001" in (tmp_path / "p06/summary/criteria.txt").read_text()


def _lora_rows(growth=2):
    rows = []
    for width in (256, 512, 1024):
        for seed in (0, 1):
            for k, val in ((1, 2), (2, 1), (4, 2)):
                rows.append({"width": width, "method": "hyperp", "spec": {"init_A": k}, "lr": .1,
                             "seed": seed, "val_loss": val, "test_loss": val, "diag": {"A_growth": {"all": 1}}})
            for method, val in (("mup", 1), ("sp", 1.5)):
                rows.append({"width": width, "method": method, "spec": {}, "lr": .1, "seed": seed,
                             "val_loss": val, "test_loss": val, "diag": {"A_growth": {"all": growth}}})
    return rows


def test_lora_criteria_use_real_losses_and_growth():
    passed = p06._lora(_lora_rows())
    assert any(line.startswith("L1 PASS") and "log2_k=1.000" in line for line in passed)
    failed = p06._lora(_lora_rows(16))
    assert any(line.startswith("L1 FAIL") and "log2_g=4.000" in line for line in failed)


def _transfer_rows(method, slope):
    rows = []
    for size in (64, 128):
        centre = -4 + slope * (0 if size == 64 else 1)
        for seed in range(5):
            for exponent in (-5, -4, -3, -2):
                rows.append({"task": "vit", "axis": "width", "method": method, "steps": 2000,
                             "width": size, "seed": seed, "lr": 2 ** exponent,
                             "val_loss": 1 + (exponent - centre) ** 2, "test_loss": 1})
    return rows


def test_hyperp_criteria_use_per_seed_fits():
    passed = p06._hyper(_transfer_rows("hyperp", -.2) + _transfer_rows("hyperp_spectral", 0)
                        + _transfer_rows("mup", 0))
    assert any(line.startswith("H1 PASS") and "mean=-0.274" in line for line in passed)
    failed = p06._hyper(_transfer_rows("hyperp", .2))
    assert any(line.startswith("H1 INCONCLUSIVE") and "mean=0.193" in line for line in failed)


def test_collect_annotates_and_separates_real_xarch_records(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    folder = tmp_path / "p06/hyperp"
    folder.mkdir(parents=True)
    tasks = []
    cases = (("vit", "width", (64, 128), 4, -.2),
             ("resnet", "depth", (2, 4), 64, .2))
    index = 0
    for task_name, axis, values, fixed, slope in cases:
        for source_value, value in zip((64, 128), values):
            fixed_arg = "--depth" if axis == "width" else "--width"
            tasks.append(p06._task("xarch_transfer", "--task", task_name, "--axis", axis,
                                   "--values", value, fixed_arg, fixed, "--steps", 2000,
                                   "--seeds", 0, "--methods", "hyperp"))
            raw = [row for row in _transfer_rows("hyperp", slope) if row["width"] == source_value]
            for row in raw:
                row.pop("task")
                row.pop("axis")
                if axis == "depth":
                    row["depth"] = value
            shard = folder / f"{p06.task_id(index)}.jsonl"
            shard.write_text("".join(json.dumps(row) + "\n" for row in raw))
            shard.with_suffix(".done").touch()
            index += 1
    monkeypatch.setattr(p06, "MATRIX", {**p06.MATRIX, "hyperp": tuple(tasks)})
    monkeypatch.setattr(p06.subprocess, "run",
                        lambda *args, **kwargs: type("R", (), {"returncode": 0})())

    p06.collect(("hyperp",))

    summary = tmp_path / "p06/summary"
    vit = [json.loads(line) for line in (summary / "hyperp_vit_width_2000.jsonl").read_text().splitlines()]
    resnet = [json.loads(line) for line in (summary / "hyperp_resnet_depth_2000.jsonl").read_text().splitlines()]
    assert {(row["task"], row["axis"], row["steps"], row["depth"]) for row in vit} == {
        ("vit", "width", 2000, 4)}
    assert {(row["task"], row["axis"], row["steps"], row["width"]) for row in resnet} == {
        ("resnet", "depth", 2000, 64)}
    criteria = (summary / "criteria.txt").read_text()
    assert "H1 PASS vit/width" in criteria
    assert "H1 INCONCLUSIVE resnet/depth" in criteria
    assert not (summary / "hyperp.jsonl").exists()


def _frontier_rows(engine_slope):
    rows = []
    for axis in ("width", "depth"):
        for arm in ("engine", "published"):
            slope = engine_slope if arm == "engine" else -1
            for value in (1, 2):
                centre = -4 + slope * math.log2(value)
                for seed in range(5):
                    for exponent in (-6, -5, -4, -3, -2):
                        loss = 1 + .01 * (exponent - centre) ** 2
                        rows.append({"axis": axis, "steps": 600, "arm": arm, "value": value,
                                     "seed": seed, "log2_lr": exponent, "val": loss, "test": loss})
    return rows


def test_frontier_criteria_use_fits_and_regret():
    assert any(line.startswith("F1 PASS") and abs(float(line.split("engine_drift=")[1].split()[0])) < 1e-9
               for line in p06._frontier(_frontier_rows(0)))
    assert any(line.startswith("F1 FAIL") and "engine_drift=1.000" in line
               for line in p06._frontier(_frontier_rows(1)))


def _rank_rows(gap_slope):
    rows = []
    for value in (64, 128):
        for seed in range(5):
            gap = gap_slope * math.log2(value / 64)
            rows.append({"task": "vit", "axis": "width", "method": "hyperp", "value": value,
                         "seed": seed, "measurements": [{"parameter": "w", "step": 100,
                         "fan_in_grows": True, "fan_out_grows": True, "fan_in": value,
                         "fan_out": value, "r_eff": value / 2 ** gap, "rho": 2.0}]})
    return rows


def test_rank_criterion_uses_measurement_window():
    hyper = _transfer_rows("hyperp", -.2)
    assert p06._rank(_rank_rows(.4), hyper)[0].startswith("H2 PASS")
    assert p06._rank(_rank_rows(2), hyper)[0].startswith("H2 FAIL")


def _mhc_rows(power, random_power=0):
    rows = []
    for depth in (1, 2):
        for seed in range(5):
            statistic = {name: {"kappa": depth ** power} for name in ("dA", "dC", "dB", "stream", "logits")}
            control = {name: {"kappa": depth ** random_power} for name in statistic}
            rows.append({"arm": "engine", "steps": 600, "depth": depth, "sublayers": depth,
                         "seed": seed, "trained": statistic, "random_control": control})
    return rows


def test_mhc_criterion_uses_kappa_slopes_and_control():
    assert p06._mhc(_mhc_rows(1))[0].startswith("M1 VALID")
    assert p06._mhc(_mhc_rows(1, 1))[0].startswith("M1 INVALID")


def test_environment_data_roots(monkeypatch, tmp_path):
    from experiments import xarch_common
    monkeypatch.setenv("TE_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("TE_BASES", str(tmp_path / "bases"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert xarch_common.data_root() == tmp_path / "data"
    assert xarch_common.bases_root() == tmp_path / "bases"
    assert xarch_common.hf_hub_root() == tmp_path / "hf/hub"
