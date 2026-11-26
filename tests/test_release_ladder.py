"""The release ladder end to end as bookkeeping: advance decides, sweep generates, synthetic runs finish, collect gates."""

import json
import subprocess

from experiments import verdicts
from experiments.release import advance, analyze, collect, gates, sweep
from experiments.release.arms import TUNED_ROLES
from tests.release_fixtures import planted_optimum, planted_result, write_run

PARITY_TOKENS = 4096


def _finish(root, config):
    """One run on the planted landscape; W / L runs 1.5 octaves above the optimum diverge."""
    result = planted_result(config)
    if config["stage"] in ("W", "L") and config["log2_lr"] - planted_optimum(config) >= 1.5:
        result.update(finished=False, diverged=17, val_loss=None, test_loss=None)
    events = []
    if config["stage"] == "parity":
        events.append({"kind": "eval", "step": 100, "split": "test", "loss": result["test_loss"], "tokens": PARITY_TOKENS,
                       "data": "test split"})
    write_run(root, config, events, **result)


def _climb(root, variant, planned, stops):
    """Run the ladder until it completes; the number of runs each phase submitted. The target phase stops until the
    user accepts the derived seed counts: ``stops`` records each stop, and the printed command is run as the user would."""
    submitted = {}
    while True:
        state, due, reason, _ = advance.decide(root, variant)
        if state == "complete":
            return submitted
        if state == "failed" and due.key == "target" and "ACCEPT_SEEDS" in reason:
            counts = sweep.seed_counts(variant, root / "runs")
            assert all(f"{arch} {count}" in reason for arch, count in counts.items()), reason
            stops.append(variant)
            subprocess.run(["bash", "-c", reason.split("accept them with: ")[1].split(", then rerun")[0]], check=True)
            continue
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


def _w_looks(root, variant, blocks):
    """Gate 2.1's later looks the ladder ran in ``variant``: each look an arm's walk reached runs its new seeds on that
    arm's blocks (``blocks``: lrs per seed over the widths)."""
    rows = [row for row in sweep._results(root / "runs") if sweep.in_variant(variant, row)]
    reached = [("engine", analyze.regret_walk(rows, arch).look) for arch in ("llama", "deepseek")]    # SP: look 0 only
    added = {f"w-{look}": (verdicts.DRIFT_LOOKS[look] - verdicts.DRIFT_LOOKS[look - 1])
             * sum(blocks[arm] for arm, last in reached if last >= look)
             for look in range(1, len(verdicts.DRIFT_LOOKS))}
    return {key: runs for key, runs in added.items() if runs}


def _gates(summary):
    return {line.split()[1]: line.split("**")[1] for line in summary.splitlines() if line.startswith("| 2.")}


def test_small_then_medium_ladder_in_one_root_gates_each_variant(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))    # no calibration: the estimated micro-batches
    monkeypatch.setattr(analyze, "plot_landscapes", lambda _rows, _output: None)    # gating does not read the plots
    (tmp_path / "gpt2_reference.json").write_text(json.dumps({"test_loss": 5.0, "tokens": PARITY_TOKENS, "data": "test split"}))
    planned, stops = {}, []
    small = _climb(tmp_path, "small", planned, stops)
    medium = _climb(tmp_path, "medium", planned, stops)
    assert stops == ["small"]    # MEDIUM shares P, so its counts are the accepted ones

    rows = [json.loads(path.read_text()) for path in (tmp_path / "runs").glob("*/final.json")]
    # the target phase's runs follow the power rule's counts n per architecture (P's seed spread; the fixture keeps it
    # small, so n is small) and the X phases DeepSeek's n_ds
    counts = sweep.seed_counts("small", tmp_path / "runs")
    assert sweep.seed_counts("medium", tmp_path / "runs") == counts
    assert all(count > 2 for count in counts.values())
    ds = counts["deepseek"]
    target = {
        "target": sum(2 * sweep.TARGET_GRID_POINTS + 2 * count + len(sweep.TARGET_TRANSFER_ARMS) for count in counts.values()),
        "target-seeds": sum(counts.values()),    # the confirmation seeds at tuned SP's best point; the retuned Engine's is P's lr
    }
    # the GPU-hours formula counts them, and the retuned Engine's seeds as if its best moved
    assert sum(target.values()) + sum(counts.values()) == sum(sweep.target_runs(count, "small") for count in counts.values())
    # curves: W 2 archs x 3 arms x 4 widths, L 2 x 3 x 4 depths, D 2 x 2 arms x 3 durations, P 2 x 3; each gets
    # seeds 2 and 3 at three points, except W's Engine and SP: gate 2.1's compared seeds on seed 1's finite block, per
    # architecture 6 lrs at each Engine width (-9.5..-7; -6.5 diverges) and 6 / 5 / 4 / 5 for SP (the divergence 1.5
    # octaves above its falling optimum cuts the block; d2048's extension adds two). Edge minima extend by two points: μP (planted at -8, grid
    # centre -10) on W, L and P, and SP at d2048 on W (planted at -11.5, the grid's low end).
    blocks = {"engine": 4 * 6, "sp": 6 + 5 + 4 + 5}
    compared = verdicts.DRIFT_LOOKS[0] * 2 * sum(blocks.values())    # gate 2.1's first look
    w_looks = {variant: _w_looks(tmp_path, variant, blocks) for variant in ("small", "medium")}
    # P's sequential κ looks: each look reached by an architecture runs its new seeds at the anchor's three lrs, Engine arm
    p_rows = sweep._results(tmp_path / "runs")
    reached = {arch: analyze.kappa_walk(p_rows, arch).last for arch in ("llama", "deepseek")}
    kappa = {f"kappa-{look}": sum(3 * len(sweep.kappa_seeds(look)) for arch in reached if reached[arch] >= look)
             for look in range(1, len(verdicts.LOOKS) + 1)}
    kappa = {key: runs for key, runs in kappa.items() if runs}
    sequential = {**kappa, **w_looks["small"]}
    assert list(small) == [due.key for due in advance.BASE + advance.ROLES + advance.TAIL
                           if not due.key.startswith(("kappa-", "w-")) or due.key in sequential] + ["xtarget"]
    assert small == {
        "grid": 168 + 168 + 84 + 54, "extend": 2 * (2 * 5 + 2 * 4 + 2), "seeds": 6 * (8 + 24 + 12 + 6) + compared,
        **w_looks["small"], **kappa, **target, "parity": 1,
        **{f"xroles-{role}": 10 for role in TUNED_ROLES},
        "xfinal": 3 + ds, "xtransfer": ds + 7, "xtransfer-seeds": ds, "xtarget": 1,
    }
    # MEDIUM trains its own W and L (other tokens; Llama's L at d1024), targets and DeepSeek transfer target (the planted
    # transfer qualifies), and shares P, D and X with the pilot
    assert medium == {
        "grid": 168 + 168, "extend": 2 * (2 * 5 + 2 * 4), "seeds": 6 * (8 + 24) + compared, **w_looks["medium"],
        **target, "xtarget": 1,
    }
    tokens = {variant: spec["D_W"] for variant, spec in sweep.PROTOCOL["variants"].items()}
    for variant in ("small", "medium"):
        landscape = [row for row in rows if row["stage"] in ("W", "L") and row["tokens"] == tokens[variant]]
        later = sum(w_looks[variant].values())
        assert len(landscape) == sum(medium[phase] for phase in ("grid", "extend", "seeds")) + later

    summaries = {stage: (collect.collect(stage, tmp_path) / "summary.md").read_text() for stage in ("2", "3")}
    for stage, summary in summaries.items():
        statuses = _gates(summary)
        assert sorted(statuses) == ["2.1", "2.2", "2.3", "2.4", "2.5"]
        assert statuses.pop("2.1") == "MISSING" and "MISSING" not in statuses.values(), (stage, statuses)    # step pending
        variant = {"2": "small", "3": "medium"}[stage]
        regret = [item.status for item in gates.verdicts_of(variant, [row for row in rows if sweep.in_variant(variant, row)],
                                                              tmp_path)["2.1"].components if item.name.endswith("regret")]
        assert regret and "MISSING" not in regret
        assert "## Failed runs" not in summary
    diverged = {variant: {row["name"] for row in rows if row.get("diverged") is not None
                          and sweep.in_variant(variant, row) and not sweep.in_variant(other, row)}
                for variant, other in (("small", "medium"), ("medium", "small"))}
    for stage, own, other in (("2", "small", "medium"), ("3", "medium", "small")):    # each lists its own diverged runs
        assert diverged[own] and all(f"`{name}`" in summaries[stage] for name in diverged[own])
        assert not any(name in summaries[stage] for name in diverged[other])
