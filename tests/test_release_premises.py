"""`experiments.release.premises`: the reference build's evidence is read on the reference's batch, and rank zero's gate
decision is every rank's."""

import json
import pytest
from experiments.release import premises, sweep
from tensor_engine.errors import DerivationError
from tensor_engine.validate import CheckReading


SOURCE = {"engine": "e", "commit": "c", "edits": "d", "seed": 1}
BUILDS = {"target": {"width": 512}, "base": {"width": 256}, "reference": {"width": 256}}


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


def _registered(variant):
    """Every engine run ``variant`` registers before any result (`sweep.stage_configs`), and its T runs (their phases
    need P's rows: one per target shape)."""
    for stage in ("smoke", "bench", "requeue", "W", "L", "D", "P"):
        yield from (c for c in sweep.stage_configs(variant, stage, []) if c["arm"] == "engine")
    for arch in ("llama", "deepseek"):
        yield from (sweep.base_config(variant, "T", arch, "engine", *shape, -8.0, 1)
                    for shape in sweep._shape("T", arch, variant))
