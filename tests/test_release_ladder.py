"""The release ladder end to end as bookkeeping: advance decides, sweep generates, synthetic runs finish, collect gates."""

import json
import math

from experiments.release import advance, analyze, collect, sweep
from tests.test_release_tools import nonembedding_params, seed_noise

PARITY_TOKENS = 4096


def _optimum(config):
    """The planted log2 lr optimum: SP's falls half an octave per width doubling, the other arms' sits at -8."""
    return -10 - 0.5 * math.log2(config["width"] / 256) if config["arm"] == "sp" else -8


def _finish(root, config):
    """One finished run as train.py leaves it: seeded seed noise, and W / L runs 1.5 octaves above the optimum diverge."""
    gap = config["log2_lr"] - _optimum(config)
    loss = 1 + 0.2 * gap**2 + seed_noise(config) + sum(math.log2(value) ** 2 for value in config["role_lr"].values())
    row = {
        **config,
        "config": config,
        "finished": True,
        "val_loss": loss,
        "test_loss": loss,
        "gpu_seconds": 3600.0 * config["nodes"] * sweep.GPUS_PER_NODE,
        "nonembedding_params": nonembedding_params(config["arch"], config["width"], config["depth"]),
    }
    if config["stage"] in ("W", "L") and gap >= 1.5:
        row.update(finished=False, diverged=17, val_loss=None, test_loss=None)
    events = []
    if config["stage"] == "parity":
        events.append({"kind": "eval", "step": 100, "split": "test", "loss": loss, "tokens": PARITY_TOKENS})
    path = root / "runs" / config["name"]
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(config))
    (path / "final.json").write_text(json.dumps(row))
    (path / "log.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))


def _climb(root, variant, planned):
    """Run the ladder until it completes; the number of runs each phase submitted."""
    submitted = {}
    while True:
        state, due, reason, _ = advance.decide(root, variant)
        if state == "complete":
            return submitted
        assert state == "submit", reason
        assert due.key not in submitted, f"{due.key} was due twice"
        configs = advance.expected(due, variant, root)
        for config in configs:
            assert planned.setdefault(config["name"], config) == config, f"{config['name']} names two configs"
        done = {path.name for path in (root / "runs").glob("*")} if (root / "runs").exists() else set()
        due_now = [config for config in configs if config["name"] not in done]
        for config in due_now:
            _finish(root, config)
        submitted[due.key] = len(due_now)


def _gates(summary):
    return {line.split()[1]: line.split("**")[1] for line in summary.splitlines() if line.startswith("| 2.")}


def test_small_then_medium_ladder_in_one_root_gates_each_variant(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))    # no calibration: the estimated micro-batches
    monkeypatch.setattr(analyze, "plot_landscapes", lambda _rows, _output: None)    # gating does not read the plots
    (tmp_path / "gpt2_reference.json").write_text(json.dumps({"test_loss": 5.0, "tokens": PARITY_TOKENS}))
    planned = {}
    small = _climb(tmp_path, "small", planned)
    medium = _climb(tmp_path, "medium", planned)

    rows = [json.loads(path.read_text()) for path in (tmp_path / "runs").glob("*/final.json")]
    # curves: W 2 archs x 3 arms x 4 widths, L 2 x 3 x 4 depths, D 2 x 2 arms x 3 durations, P 2 x 3; each gets
    # seeds 2 and 3 at three points. Edge minima extend by two points: μP (planted at -8, grid centre -10) on W, L and
    # P, and SP at d2048 on W (planted at -11.5, the grid's low end).
    assert small == {
        "grid": 168 + 168 + 84 + 54, "extend": 2 * (2 * 5 + 2 * 4 + 2), "seeds": 6 * (24 + 24 + 12 + 6),
        "target": 2 * (5 + 3 + 1 + 2), "target-seeds": 4, "parity": 1, "xglobal": 18, "xglobal-seeds": 4,
        **{f"xroles-{role}": 20 for role in ("in", "hidden", "write", "out", "vector")},
        "xfinal": 12, "xtransfer": 20, "xtransfer-seeds": 4, "xtarget": 1,
    }
    # MEDIUM trains its own W and L (other tokens; Llama's L at d1024), targets and DeepSeek transfer target (the planted
    # transfer qualifies), and shares P, D and X with the pilot
    assert medium == {
        "grid": 168 + 168, "extend": 2 * (2 * 5 + 2 * 4), "seeds": 6 * (24 + 24),
        "target": 2 * (5 + 3 + 1 + 2), "target-seeds": 4, "xtarget": 1,
    }
    tokens = {variant: spec["D_W"] for variant, spec in sweep.PROTOCOL["variants"].items()}
    for variant in ("small", "medium"):
        landscape = [row for row in rows if row["stage"] in ("W", "L") and row["tokens"] == tokens[variant]]
        assert len(landscape) == sum(medium[phase] for phase in ("grid", "extend", "seeds"))

    summaries = {stage: (collect.collect(stage, tmp_path) / "summary.md").read_text() for stage in ("2", "3")}
    for stage, summary in summaries.items():
        gates = _gates(summary)
        assert sorted(gates) == ["2.1", "2.2", "2.3", "2.4", "2.5"]
        assert "MISSING" not in gates.values(), (stage, gates)
        assert "## Failed runs" not in summary
    assert f"tok{tokens['small']}" in summaries["2"] and f"tok{tokens['medium']}" not in summaries["2"]    # diverged runs
    assert f"tok{tokens['medium']}" in summaries["3"] and f"tok{tokens['small']}" not in summaries["3"]
