"""`experiments.release.premises`: a run's premise evidence bound to its builds, its gate decided once for every
rank, its record published whole; the sweep's premise runs, the engine key's traced expert axis; old checkpoints."""
import json
from pathlib import Path
from dataclasses import replace

import pytest
import torch

from experiments.release import arms, gates, premises, sweep
from experiments.release.config import RunConfig
from experiments.release.train import _load, _save
from tensor_engine.errors import DerivationError
from tensor_engine.validate import CheckReading

SOURCE = {"engine": "e", "commit": "c", "edits": "d", "seed": 1}
BUILDS = {"target": {"width": 512}, "base": {"width": 256}, "reference": {"width": 256}}


@pytest.mark.parametrize("carried, kept", [
    ({"builds": BUILDS}, True),
    ({"builds": {**BUILDS, "reference": {"width": 1024}}}, False),    # Codex's case: another tuned reference width
    ({}, False),                                                      # evidence that names no builds
])
def test_a_checkpoints_evidence_is_this_runs_only_at_the_builds_it_was_read_for(monkeypatch, carried, kept):
    """A copied checkpoint of the same seed, code and draw but another reference build carries no evidence: its
    ``reference_confirmed`` names were read for that build."""
    monkeypatch.setattr(premises, "builds", lambda cfg: BUILDS)
    found = {"source": SOURCE, "init_digest": "x", **carried}
    assert (premises.carried(None, found, SOURCE, "x") is found) == kept
    assert premises.carried(None, found, SOURCE, "y") is None


def _reader():
    return premises.Reader(None, None, [{"c": CheckReading({"s": (2.0,)}, {})}])


@pytest.mark.parametrize("batch, held", [(128, ["s"]), (512, [])])
def test_the_reference_builds_evidence_is_read_on_the_references_batch(monkeypatch, tmp_path, batch, held):
    """Codex's case: T's reference premise run read its target's 512-window batch though the tuned reference trained
    on 128; a record of the reference build on another batch than the reference's is no evidence for it."""
    from types import SimpleNamespace

    from tensor_engine.assumptions import FLOOR_ROWS_CHECK
    cfg = SimpleNamespace(batch_seqs=512, reference={"batch_seqs": 128})
    monkeypatch.setattr(premises.arms, "target_scale", lambda cfg: {"width": 512})
    monkeypatch.setattr(premises.arms, "tuned_scale", lambda cfg: {"width": 256})
    monkeypatch.setattr(premises, "built", lambda cfg, scale: dict(scale))
    monkeypatch.setattr(premises, "base_build", lambda cfg: {"width": 256})
    record = tmp_path / "runs" / "reference" / premises.RECORD
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"source": SOURCE, "built": {"width": 256, "batch": batch}, "readings": {
        FLOOR_ROWS_CHECK: {"margins": {"s": [2.0]}, "unmeasured": {}, "partial": {}, "failures": {}}}}))
    _, reference_confirmed, _ = premises.evidence(cfg, tmp_path, SOURCE, "x", {}, "w")
    assert sorted(reference_confirmed) == held


def test_rank_zeros_gate_decision_is_every_ranks(monkeypatch, tmp_path):
    """Codex's case: each rank scanned the records itself, so one could refuse while another trained on. Rank 0
    decides and every rank takes its decision, a failure (I/O included) raising on all of them. The collectives are
    stubbed (one process): this shows what each rank sends and does with what it receives."""
    sent = []

    def broadcast(found, src):
        if sent:
            found[0] = sent[0]
        else:
            sent.append(found[0])
    monkeypatch.setattr(premises.dist, "all_gather_object", lambda out, x: out.__setitem__(slice(None), [x, x]))
    monkeypatch.setattr(premises.dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(premises, "evidence", lambda *args: (_ for _ in ()).throw(OSError("records unreadable")))
    monkeypatch.setattr(premises, "builds", lambda cfg: BUILDS)
    logged = []
    for rank in (0, 1):
        with pytest.raises(DerivationError, match="the premise gate failed on rank 0.*records unreadable"):
            premises.gate(None, tmp_path, tmp_path, SOURCE, "x", _reader(), "w", rank, 2, logged.append)
    monkeypatch.setattr(premises, "evidence", lambda *args: ({"s"}, set(), {"readings": {}}))

    def unwritable(record):
        raise OSError("log unwritable")
    sent.clear()
    for rank in (0, 1):    # Codex's case: rank 0's log write failing after the decision went out
        with pytest.raises(DerivationError, match="the premise gate failed on rank 0.*log unwritable"):
            premises.gate(None, tmp_path, tmp_path, SOURCE, "x", _reader(), "w", rank, 2, unwritable)
    sent.clear()
    decided = [premises.gate(None, tmp_path, tmp_path, SOURCE, "x", _reader(), "w", rank, 2, logged.append)
               for rank in (0, 1)]
    assert decided[0] == decided[1] and decided[0]["confirmed"] == ["s"] and decided[0]["builds"] == BUILDS
    assert logged == [{"kind": "premises", **decided[0], "windows": "w"}]       # rank 0 alone logs


def test_a_record_is_published_whole_or_not_at_all(tmp_path, monkeypatch):
    """A reader scanning the records never sees part of one: a publish failing once the new text is staged leaves the
    path as it was, and no staged file."""
    path = tmp_path / premises.RECORD
    premises._published(path, {"readings": 1})

    def interrupted(staged, target):
        assert json.loads(Path(staged).read_text()) == {"readings": 2}
        raise OSError("interrupted")
    monkeypatch.setattr(premises.os, "replace", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        premises._published(path, {"readings": 2})
    assert json.loads(path.read_text()) == {"readings": 1} and [p.name for p in tmp_path.iterdir()] == [path.name]


def test_two_writers_of_one_record_never_share_a_staging_file(tmp_path):
    """Codex's case: a fixed staging path let a duplicate submission write into the other's staged record. A second
    writer's staging file, mid-write, is left as it is."""
    path, other = tmp_path / premises.RECORD, tmp_path / f".{premises.RECORD}.tmp"
    other.write_text("the other writer's")
    premises._published(path, {"readings": 1})
    assert other.read_text() == "the other writer's" and json.loads(path.read_text()) == {"readings": 1}


def test_a_checkpoint_without_premise_evidence_loads_as_none(tmp_path):
    """An older checkpoint's meta.json has no premises field: it carries none (an ordinary arm resumes, an engine
    arm's run is refused for want of evidence)."""
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    _save(tmp_path, model, optimizer, 1, 1.0, 0, 0, 1)
    meta = tmp_path / "step_1" / "meta.json"
    found = json.loads(meta.read_text())
    del found["premises"]
    meta.write_text(json.dumps(found))
    assert _load(tmp_path, model, optimizer, 0, 1) == (1, 1.0, 0, None)


def _deepseek(width=512, depth=4, experts=8, **changes):
    config = sweep.base_config("small", "W", "deepseek", "engine", width, depth, -10.0, 1)
    return {**config, "experts": experts, **changes}


def _cfg(config) -> RunConfig:
    return RunConfig(**{**{k: v for k, v in config.items() if k in RunConfig.__dataclass_fields__}, "name": "r"})


def test_the_engine_key_holds_no_traced_axis_so_the_base_run_shares_its_source():
    """Codex's case: the source key held the target's expert count though experts are traced, so no 4-expert base run
    could match an 8-expert target. A traced axis's size is the build's: the base run and its target share the key
    and the source; an untraced one (depth here) is held."""
    target = _cfg(_deepseek())
    base = replace(target, width=256, depth=1, experts=4)
    assert arms._engine_key(target) == arms._engine_key(base)
    assert premises.source(target, "c", "d", "data", "cpu", 1) == premises.source(base, "c", "d", "data", "cpu", 1)
    untraced = replace(target, trace_axes={"width": [256, 512], "experts": [4, 8]})
    assert arms._engine_key(untraced) != arms._engine_key(replace(untraced, depth=2))


def test_an_engine_run_off_its_base_build_registers_its_premise_runs():
    """A DeepSeek W run at 8 experts needs the base build's run (256 / 1 / 4) and the tuned reference's (the proxy at
    8 experts), each at its source: same seed, reference and executed path (one rank: unwrapped; more: FSDP's BF16
    forward on one node), one step; an SP run needs none, a run at both builds none."""
    config = _deepseek()
    runs = sweep.premise_runs(config)
    proxy = sweep.PROTOCOL["proxy"]["deepseek"]
    assert [(r["width"], r["depth"], r["experts"]) for r in runs] == [(256, 1, 4), (*proxy, 8)]
    for run in runs:
        assert run["stage"] == sweep.PREMISE and run["tokens"] == run["batch_seqs"] * run["seq"]
        assert (run["seed"], run["reference"], run["parallel"], run["nodes"]) == (
            config["seed"], config["reference"], config["parallel"], 1)
        assert (run["ranks_per_node"] > 1) == (config["nodes"] * config["ranks_per_node"] > 1)
        assert arms._engine_key(_cfg(run)) == arms._engine_key(_cfg(config))
    one_per_node = sweep.premise_runs({**config, "nodes": 2, "ranks_per_node": 1})    # reviewer's case: FSDP still
    assert all((run["nodes"], run["ranks_per_node"]) == (1, 2) for run in one_per_node)    # within the target's world
    assert sweep.premise_runs({**config, "arm": "sp"}) == []
    assert sweep.premise_runs(runs[0]) == [{**runs[1], "tokens": runs[0]["tokens"]}]


def _registered(variant):
    """Every engine run ``variant`` registers before any result (`sweep.stage_configs`), and its T, X and XT runs (their
    phases need P's rows: one per target shape)."""
    for stage in ("smoke", "bench", "requeue", "W", "L", "D", "P"):
        yield from (c for c in sweep.stage_configs(variant, stage, []) if c["arm"] == "engine")
    for stage in ("T", "X", "XT"):
        for arch in ("llama", "deepseek"):
            yield from (sweep.base_config(variant, stage, arch, "engine", *shape, -8.0, 1)
                        for shape in sweep._shape(stage, arch, variant))


@pytest.mark.parametrize("variant", ["small", "medium"])
def test_every_prerequisite_run_is_a_runnable_config(variant, tmp_path):
    """Codex's cases, as a dry run of the launch: every premise run of every registered engine run is a valid
    `RunConfig` (a bench run's controls were refused at stage premise), its batch splits into whole micro-batches on
    its ranks (one step: as many as its target has up to a node's), and its reference build's is on the reference's
    batch (T and XT's targets trained on another)."""
    checked = 0
    for config in _registered(variant):
        world = config["nodes"] * config["ranks_per_node"]
        tuned = {axis: config["reference"][axis] for axis in config["trace_axes"]}
        for run in sweep.premise_runs(config):
            (path := tmp_path / "p.json").write_text(json.dumps({**run, "name": "p"}))
            cfg = RunConfig.load(path)      # as the trainer reads it
            assert (cfg.nodes, cfg.ranks_per_node) == (1, min(world, sweep.GPUS_PER_NODE))
            assert cfg.batch_seqs % (cfg.ranks_per_node * cfg.micro_seqs) == 0 and cfg.tokens == cfg.batch_seqs * cfg.seq
            assert cfg.batch_seqs in (config["batch_seqs"], config["reference"]["batch_seqs"])
            if {axis: run[axis] for axis in tuned} == tuned:
                assert cfg.batch_seqs == config["reference"]["batch_seqs"], (config["stage"], run)
            checked += 1
    assert checked


def test_a_grids_runs_share_their_premise_runs():
    """Codex's case: a premise run kept its target's lr and other training controls, so a seven-point grid launched
    seven equivalent reads per seed; step 0's forward reads none of them."""
    config = _deepseek()
    scanned = [{**config, "log2_lr": lr, "role_lr": {"embed": 1.0} if lr > -9 else {}} for lr in (-10.0, -9.0, -8.0)]
    assert all(sweep.premise_runs(c) == sweep.premise_runs(config) for c in scanned)
    bench = {**config, "stage": "bench", "bench": True, "planned_stage": "W", "dense_moe_benchmark": True}
    assert all(RunConfig(**{**run, "name": "p"}).dense_moe_benchmark for run in sweep.premise_runs(bench))


def test_the_premises_phase_lists_and_the_gate_authorizes_exactly_the_registered_runs_premise_runs(tmp_path):
    """The `premises` phase registers each premise run of the stage's registered runs once; `gates.authorize` passes
    each of those and refuses a premise run of another seed and an ordinary run marked a premise run."""
    configs = sweep.phase_configs("small", "smoke", "premises", [])
    expected = [r for c in sweep.stage_configs("small", "smoke", []) for r in sweep.premise_runs(c)]
    assert configs and {json.dumps(c, sort_keys=True) for c in configs} == {
        json.dumps(c, sort_keys=True) for c in expected}
    assert len({json.dumps(c, sort_keys=True) for c in configs}) == len(configs)
    (tmp_path / "data").mkdir()
    check = gates.authorizer(tmp_path)
    assert all(check(sweep.stamped(config, tmp_path)) is None for config in configs)
    for other in ({**configs[0], "seed": 99}, {**sweep.stage_configs("small", "smoke", [])[0], "stage": sweep.PREMISE}):
        assert "premise run of no run registered now" in check(sweep.stamped(other, tmp_path))


def test_a_premise_run_finished_at_other_code_runs_again(tmp_path):
    """Reviewer's case: a finished premise run counted as done whatever its code, though its evidence binds the code:
    one finished at other code is listed again and moved aside (its record kept; a dry run moves nothing); one at this
    code is not."""
    runs = tmp_path / "runs"
    for name, commit in (("old", "c0"), ("current", "c1")):
        (runs / name).mkdir(parents=True)
        (runs / name / "final.json").write_text(json.dumps({"git_commit": commit, "git_edits": "e"}))
    configs = ["configs/old.json", "configs/current.json", "configs/new.json"]
    assert premises.pending(tmp_path, configs, "c1", "e", dry=True) == ["configs/old.json", "configs/new.json"]
    assert sorted(p.name for p in runs.iterdir()) == ["current", "old"]       # a dry run moves nothing
    assert premises.pending(tmp_path, configs, "c1", "e") == ["configs/old.json", "configs/new.json"]
    assert sorted(p.name for p in runs.iterdir()) == ["current", "old.code-c0-e.0"]
    assert premises.pending(tmp_path, ["configs/current.json"], None, None) == ["configs/current.json"]
    for k in range(2):      # reviewer's case: asides of one run at one code outnumber the configs
        (runs / "old").mkdir()
        (runs / "old" / "final.json").write_text(json.dumps({"git_commit": "c0", "git_edits": "e"}))
        premises.pending(tmp_path, ["configs/old.json"], "c1", "e")
    assert {p.name for p in runs.glob("old.*")} == {f"old.code-c0-e.{k}" for k in range(3)}
