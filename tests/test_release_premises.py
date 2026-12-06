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


@pytest.mark.parametrize("batch, micro, held", [(128, 16, ["s"]), (512, 16, []), (128, 32, [])])
def test_the_reference_builds_evidence_is_read_on_the_references_batch(monkeypatch, tmp_path, batch, micro, held):
    """Codex's case: T's reference premise run read its target's 512-window batch though the tuned reference trained
    on 128; a record of the reference build on another batch than the reference's is no evidence for it. Nor is one
    split into other forwards than the run's (the reviewer's case: a check reads each forward whole)."""
    from types import SimpleNamespace

    from tensor_engine.assumptions import FLOOR_ROWS_CHECK
    cfg = SimpleNamespace(batch_seqs=512, reference={"batch_seqs": 128}, nodes=1, ranks_per_node=4, micro_seqs=16)
    monkeypatch.setattr(premises.arms, "target_scale", lambda cfg: {"width": 512})
    monkeypatch.setattr(premises.arms, "tuned_scale", lambda cfg: {"width": 256})
    monkeypatch.setattr(premises, "built", lambda cfg, scale: dict(scale))
    monkeypatch.setattr(premises, "base_build", lambda cfg: {"width": 256})
    record = tmp_path / "runs" / "reference" / premises.RECORD
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"source": SOURCE, "built": {"width": 256, "batch": batch, "ranks": 4, "micro": micro}, "readings": {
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
    8 experts), each at its source (same seed, reference and executed path) and split into the run's forwards (its
    nodes, ranks and micro-batch), one step; an SP run needs none, a run at both builds none."""
    config = _deepseek()
    runs = sweep.premise_runs(config)
    proxy = sweep.PROTOCOL["proxy"]["deepseek"]
    assert [(r["width"], r["depth"], r["experts"]) for r in runs] == [(256, 1, 4), (*proxy, 8)]
    for run in runs:
        assert run["stage"] == sweep.PREMISE and run["tokens"] == run["batch_seqs"] * run["seq"]
        kept = ("seed", "reference", "parallel", "nodes", "ranks_per_node", "micro_seqs")
        assert [run[k] for k in kept] == [config[k] for k in kept]
        assert arms._engine_key(_cfg(run)) == arms._engine_key(_cfg(config))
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
def test_every_prerequisite_run_is_a_runnable_config(variant, tmp_path, monkeypatch):
    """Codex's and the reviewer's cases, as a dry run of the launch: every premise run of every registered engine run is a
    valid `RunConfig` (a bench run's controls were refused at stage premise), one step whose batch splits into whole
    micro-batches on its ranks, and what it records is what its target looks up (`premises.evidence`): the base or
    the reference build's evidence on its batch (the reference's on the reference's: T and XT's targets trained on
    another), read as the target reads (`premises.read_as`) and split into forwards as it splits them. Builds are
    taken on the traced axes (`premises.built` filters both sides alike to the builder's; deriving every registered
    engine would not fit in memory)."""
    monkeypatch.setattr(premises, "built", lambda cfg, scale: {axis: scale[axis] for axis in cfg.trace_axes})
    monkeypatch.setattr(premises, "base_build", lambda cfg: sweep.trace_base(vars(cfg)))
    checked = 0
    for config in _registered(variant):
        target = RunConfig(**{**config, "name": "t"})
        wanted = premises.builds(target)
        for run in sweep.premise_runs(config):
            (path := tmp_path / "p.json").write_text(json.dumps({**run, "name": "p"}))
            cfg = RunConfig.load(path)      # as the trainer reads it
            world = cfg.nodes * cfg.ranks_per_node
            assert cfg.batch_seqs % (world * cfg.micro_seqs) == 0 and cfg.tokens == cfg.batch_seqs * cfg.seq
            assert premises.read_as(cfg, "cuda", world) == premises.read_as(target, "cuda", world)
            on_base = {**wanted["reference"], **premises.base_build(target)}    # `premises.evidence`'s
            assert premises.builds(cfg)["target"] in (wanted["base"], wanted["reference"], on_base), run
            checked += 1
    assert checked


def test_a_grids_runs_share_their_premise_runs():
    """Codex's and the reviewer's cases: a premise run kept its target's lr and other training controls (betas, eps,
    decay, clip, schedule, evaluation), so a seven-point grid launched seven equivalent reads per seed; step 0's forward
    reads none of them. A premise run is named by what its reading is evidence about: another seed, or another split
    of the batch into forwards, is another run."""
    config = _deepseek()
    names = lambda c: [sweep.run_name(run) for run in sweep.premise_runs(c)]
    trained = [{"log2_lr": -10.0, "role_lr": {"embed": 1.0}}, {"betas": [0.8, 0.9], "eps": 1e-6},
               {"weight_decay": 0.3, "clip": 0.5, "warmup_frac": 0.2, "final_lr_frac": 0.5},
               {"eval_tokens": 1024, "final_eval_tokens": 2048, "engine_hold_betas": True, "ckpt_minutes": 5}]
    assert all(names({**config, **controls}) == names(config) for controls in trained)
    read = [{"seed": config["seed"] + 1}, {"micro_seqs": config["micro_seqs"] // 2}]
    assert all(not set(names({**config, **change})) & set(names(config)) for change in read)
    bench = {**config, "stage": "bench", "bench": True, "planned_stage": "W", "dense_moe_benchmark": True}
    assert all(RunConfig(**{**run, "name": "p"}).dense_moe_benchmark for run in sweep.premise_runs(bench))


def test_the_premises_phase_lists_and_the_gate_authorizes_exactly_the_registered_runs_premise_runs(tmp_path):
    """The `premises` phase registers each premise run of the stage's registered runs once; `gates.authorize` passes
    each of those and refuses a premise run of another seed and an ordinary run marked a premise run; and (Codex's
    case: the evidence hash omits them) one not one step long or evaluating (`sweep.premise_contract`)."""
    configs = sweep.premise_configs(tmp_path, "small", "smoke", [])
    expected = {sweep.run_name(r) for c in sweep.stage_configs("small", "smoke", []) for r in sweep.premise_runs(c)}
    assert configs and sorted(sweep.run_name(c) for c in configs) == sorted(expected)
    (tmp_path / "data").mkdir()
    check = gates.authorizer(tmp_path)
    assert all(check(sweep.stamped(config, tmp_path)) is None for config in configs)
    assert "premise run of no run registered now" in check(sweep.stamped({**configs[0], "seed": 99}, tmp_path))
    ordinary = {**sweep.stage_configs("small", "smoke", [])[0], "stage": sweep.PREMISE}
    assert "no one-step premise run" in check(sweep.stamped(ordinary, tmp_path))
    for change in ({"tokens": 0}, {"stop_at_step": 2}, {"eval_every": 1}):
        broken = {**configs[0], **change}
        assert sweep.run_name(broken) == sweep.run_name(configs[0])
        assert "no one-step premise run" in check(sweep.stamped(broken, tmp_path)), change


def test_a_benchmarks_premise_runs_are_authorized_whatever_the_stage_2_calibration(tmp_path):
    """Stage 1b's premise runs come before the benchmarks that refresh calibration/micro.json, but authorizing them
    calibrated every stage's runs, so a stale file refused them: a diagnostic stage's premise runs read no
    calibration."""
    (tmp_path / "data").mkdir()
    (tmp_path / "calibration").mkdir()
    (tmp_path / "calibration" / "micro.json").write_text(json.dumps({"inputs": "stale", "shapes": {}}))
    configs = sweep.generate("small", "bench", "premises", tmp_path / "runs")
    assert configs
    check = gates.authorizer(tmp_path)
    assert [check(config) for config in configs] == [None] * len(configs)


def test_premise_runs_split_their_batch_as_their_targets_train_after_calibration(tmp_path, monkeypatch):
    """Codex's case: the premise registry took each target's estimated micro-batch; stage 1b's calibration halving it
    left the trainer reading at a split no premise run read (the job finished; the target found no evidence). The
    premises phase lists, and the gate authorizes, the calibrated targets' premise runs."""
    registered = [c for variant in gates.STAGES for stage in (*gates.GATED_STAGES, *sweep.DIAGNOSTIC_PHASES)
                  if stage != "parity" for c in sweep.stage_configs(variant, stage, [])
                  if c["stage"] in sweep.CALIBRATED_STAGES]
    shapes = {sweep.shape_key(c): c["micro_seqs"] // 2 for c in registered}
    monkeypatch.setattr(sweep, "calibration", lambda root: (Path(root) / "calibration" / "micro.json", shapes))
    (tmp_path / "data").mkdir()
    named = lambda runs: {sweep.run_name(sweep.stamped(r, tmp_path)) for r in runs}
    targets = sweep.stage_configs("small", "W", [])
    trained = [{**c, "micro_seqs": shapes[sweep.shape_key(c)]} for c in targets]
    needed = named(r for c in trained for r in sweep.premise_runs(c))
    configs = sweep.generate("small", "W", "premises", tmp_path / "runs")
    assert needed != named(r for c in targets for r in sweep.premise_runs(c))
    assert {c["name"] for c in configs} == needed
    check = gates.authorizer(tmp_path)
    assert all(check(config) is None for config in configs)


def test_a_dry_roots_premise_runs_are_its_shrunk_runs(tmp_path):
    """Reviewer's case: at a dry root the smoke phases train their runs shrunk (`sweep.at_root`), but the premise
    registry read the full-size ones, so a dry run's premise runs were no shrunk run's evidence."""
    sweep.mark_dry(tmp_path)
    (tmp_path / "data").mkdir()
    shrunk = [c for phase in sweep.DIAGNOSTIC_PHASES["smoke"] for c in sweep.diagnostic_phase(tmp_path, phase)]
    needed = {sweep.run_name(sweep.stamped(r, tmp_path)) for c in shrunk for r in sweep.premise_runs(c)}
    configs = sweep.generate("small", "smoke", "premises", tmp_path / "runs")
    assert needed and {c["name"] for c in configs} == needed
    check = gates.authorizer(tmp_path)
    assert all(check(config) is None for config in configs)


def test_the_premises_phase_refuses_to_overwrite_an_unreadable_or_foreign_config(tmp_path, monkeypatch):
    """Reviewer's case: a premise run's config file written by another run's grid is kept, but one that is no JSON or
    no run config raised a bare decoding or key error; it is refused by name, as any different config is."""
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    (tmp_path / "data").mkdir()
    argv = ["--variant", "small", "--stage", "smoke", "--phase", "premises"]
    sweep.main(argv)
    sweep.main(argv)    # the same files: kept
    path = sorted((tmp_path / "configs" / "small" / "smoke").glob("*.json"))[0]
    for text in ("{", json.dumps({"name": path.stem})):
        path.write_text(text)
        with pytest.raises(RuntimeError, match=f"refusing to overwrite different config: {path}"):
            sweep.main(argv)


def test_the_premises_phase_refuses_a_kept_config_its_gate_refuses(tmp_path, monkeypatch):
    """A kept premise run's file with its one-step controls changed (tokens 0) keeps its name and recipe, so it was
    listed though its trainer refuses it: the file listed is authorized, not the config generated, and every stage's
    before any task list is written."""
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    (tmp_path / "data").mkdir()
    argv = ["--variant", "small", "--stage", "bench", "smoke", "--phase", "premises"]
    sweep.main(argv)
    lists = sorted((tmp_path / "configs" / "small").glob("*.list"))
    assert {p.name.split("-")[0] for p in lists} == {"bench", "smoke"}
    for p in lists:
        p.unlink()
    bench = sorted((tmp_path / "configs" / "small" / "bench").glob("*.json"))[0]
    bench.unlink()
    path = sorted((tmp_path / "configs" / "small" / "smoke").glob("*.json"))[0]
    path.write_text(json.dumps({**json.loads(path.read_text()), "tokens": 0}))
    with pytest.raises(SystemExit, match=f"{path}: .* is no one-step premise run"):
        sweep.main(argv)
    assert not list((tmp_path / "configs" / "small").glob("*.list")) and not bench.exists()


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
