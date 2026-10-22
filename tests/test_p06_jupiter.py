import json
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
    (folder / "0000.jsonl").write_text(json.dumps({"claim": "L1", "value": 0, "limit": 1}) + "\n")
    (folder / "0000.done").touch()
    monkeypatch.setattr(p06, "MATRIX", {**p06.MATRIX, "lora": p06.MATRIX["lora"][:2]})
    monkeypatch.setattr(p06.subprocess, "run", lambda *args, **kwargs: type("R", (), {"returncode": 0})())
    p06.collect(("lora",))
    assert json.loads((tmp_path / "p06/summary/lora.jsonl").read_text()) == {
        "claim": "L1", "value": 0, "limit": 1}
    assert "L1 INCOMPLETE missing 0001" in (tmp_path / "p06/summary/criteria.txt").read_text()


@pytest.mark.parametrize("experiment,claims", [
    ("lora", ("L1", "L2", "L3")),
    ("hyperp", ("H1", "H3", "H4")),
    ("rank", ("H2",)),
    ("frontier", ("F1", "F2")),
    ("mhc", ("M1",)),
])
def test_each_criteria_family_has_pass_and_fail(experiment, claims):
    rows = [{"claim": claim, "value": 0.5 if i % 2 == 0 else 2.0, "limit": 1.0}
            for i, claim in enumerate(claims)]
    if len(rows) == 1:
        rows.append({"claim": claims[0], "value": 2.0, "limit": 1.0})
    output = p06.evaluate_criteria({experiment: rows}, {experiment: []})
    relevant = [line for line in output if line.startswith(claims[0] + " ")]
    assert relevant[0].split()[1] in {"PASS", "FAIL"}
    mutated = [{**row, "value": 2.0 if row["value"] <= 1 else 0.5} for row in rows]
    assert p06.evaluate_criteria({experiment: mutated}, {experiment: []}) != output


def test_environment_data_roots(monkeypatch, tmp_path):
    from experiments import xarch_common
    monkeypatch.setenv("TE_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("TE_BASES", str(tmp_path / "bases"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert xarch_common.data_root() == tmp_path / "data"
    assert xarch_common.bases_root() == tmp_path / "bases"
    assert xarch_common.hf_hub_root() == tmp_path / "hf/hub"
