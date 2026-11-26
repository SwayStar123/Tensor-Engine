import json
import math
import random
import shutil
import subprocess

import pytest

from experiments import verdicts
from experiments.release import advance, analyze, sweep
from experiments.release.arms import TUNED_ROLES
from tests.release_fixtures import due_looks, nonembedding_params, write_planted, write_run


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


def test_diverged_selection_inputs_count_as_infinite_loss(tmp_path, proxy):
    rows = [{"name": f"r{lr}", "seed": 1, "log2_lr": lr, "val_loss": loss} for lr, loss in ((-9, None), (-8, 2.0), (-7, 1.0))]
    assert analyze.best_lr(rows) == -7
    delta = _design(proxy)["delta"]
    zero_diverged = lambda seed: None if seed == 2 else _own(seed) + delta / 4
    assert not sweep.qualifying_transfers(_exploratory(tmp_path / "zero", proxy, zero_diverged))
    own_diverged = lambda seed: None if seed == 2 else _own(seed)    # a seed where only (a) diverged: dropped
    assert sweep.qualifying_transfers(_exploratory(tmp_path / "close", proxy, lambda seed: _own(seed) + delta / 4,
                                                   own=own_diverged))
    assert not sweep.qualifying_transfers(_exploratory(tmp_path / "far", proxy, lambda seed: _own(seed) + 4 * delta,
                                                       own=own_diverged))


def test_retuned_transfer_qualifies_only_at_its_registered_best_point_and_without_seed_1(tmp_path, proxy):
    delta = _design(proxy)["delta"]
    far = lambda seed: _own(seed) + 4 * delta
    rows = _exploratory(tmp_path / "close", proxy, far, retuned=lambda seed: _own(seed) + delta / 4)
    (point,) = sweep.qualifying_transfers(rows)
    grid = _phase(tmp_path / "close", "xtransfer", "llama-retuned")
    assert {row["log2_lr"] for row in point} == {grid[2]["log2_lr"]} and sorted(row["seed"] for row in point) == [
        1, *sweep.exploratory_seeds(_design(proxy)["seeds"])]
    rows = _exploratory(tmp_path / "far", proxy, far, retuned=far)
    off_best = {**grid[3], "seed": 2}    # level with (a) away from the best point: no registered run
    _write(tmp_path / "far", [{**off_best, "name": sweep.run_name(off_best)}], lambda c: _own(2))
    assert not sweep.qualifying_transfers(sweep._results(tmp_path / "far" / "runs"))
    _exploratory(tmp_path / "chooser", proxy, far, retuned=far)
    _write(tmp_path / "chooser", [c for c in grid if c["log2_lr"] == grid[2]["log2_lr"]], lambda c: _own(1) - 9.0)
    assert not sweep.qualifying_transfers(sweep._results(tmp_path / "chooser" / "runs"))    # seed 1 chose, never counts


def test_exploratory_runs_from_before_a_role_refit_are_not_evidence(tmp_path, proxy):
    """(b) and (c) ran at Llama's fits; Llama's last role scan then reads another best multiplier: the runs carry the
    old fits, so no registered comparison holds them and none qualifies."""
    delta = _design(proxy)["delta"]
    close = lambda seed: _own(seed) + delta / 4
    assert sweep.qualifying_transfers(_exploratory(tmp_path, proxy, close, retuned=close))
    last = TUNED_ROLES[-1]
    scan = [row for row in sweep._results(tmp_path / "runs") if row["stage"] == "X" and row["arch"] == "llama"
            and row.get("scan_role") == last]
    _write(tmp_path, [row["config"] for row in scan], lambda c: (math.log2(c["role_lr"][last]) - 2) ** 2)    # refit: 4
    rows = sweep._results(tmp_path / "runs")
    assert sweep.fitted_role_lrs(rows, "llama")[last] == 4.0
    points = sweep.exploratory_points(rows)
    assert points["llama-zero"] is None and points["llama-retuned"] is None and not sweep.qualifying_transfers(rows)


def test_a_diverged_zero_shot_transfer_neither_qualifies_nor_stops_the_ladder(tmp_path, proxy, monkeypatch):
    zero = lambda seed: None if seed == 2 else _own(seed)
    rows = _exploratory(tmp_path, proxy, zero, retuned=_own)
    assert [{row["transfer_source"] for row in point} for point in sweep.qualifying_transfers(rows)] == [{"llama-retuned"}]
    real = advance.expected    # every phase before xtarget complete: only xtarget's configs are due
    monkeypatch.setattr(advance, "expected", lambda due, variant, root: real(due, variant, root) if due.key == "xtarget" else [])
    state, due, reason, _ = advance.decide(tmp_path, "small")
    assert (state, due.key) == ("submit", "xtarget"), reason
    (run,) = advance.expected(due, "small", tmp_path)
    grid = _phase(tmp_path, "xtransfer", "llama-retuned")
    assert (run["transfer_source"], run["log2_lr"]) == ("llama-retuned", grid[2]["log2_lr"])
    monkeypatch.setattr(analyze, "plot_landscapes", lambda _rows, _output: None)
    analyze.main(["--root", str(tmp_path), "--variant", "small"])    # the exploratory report skips the diverged source
    report = (tmp_path / "analysis" / "small" / "exploratory.md").read_text()
    count = _design(proxy)["seeds"]
    assert f"- llama-retuned vs own, seeds 2..{count + 1}: gap" in report
    assert f"- llama-zero vs own, seeds 2..{count + 1}: a diverged seed;" in report


def test_xtransfer_seeds_run_at_the_retuned_best_and_none_after_a_fully_diverged_grid(tmp_path, proxy, capsys):
    shutil.copytree(proxy, tmp_path, dirs_exist_ok=True)
    with pytest.raises(ValueError, match="registered seed-1 grid is incomplete"):
        sweep.generate("small", "X", "xtransfer-seeds", tmp_path / "runs")
    grid = _phase(tmp_path, "xtransfer", "llama-retuned")
    _write(tmp_path, grid, lambda c: abs(c["log2_lr"] - grid[2]["log2_lr"]))
    runs = _phase(tmp_path, "xtransfer-seeds")
    assert [(run["log2_lr"], run["seed"]) for run in runs] == [
        (grid[2]["log2_lr"], seed) for seed in sweep.exploratory_seeds(_design(proxy)["seeds"])]
    _write(tmp_path, grid, lambda c: None)
    assert sweep.generate("small", "X", "xtransfer-seeds", tmp_path / "runs") == []
    assert "the retuned grid diverged at every point" in capsys.readouterr().err


def test_xtarget_is_one_run_of_the_qualifying_transfer(tmp_path, proxy):
    _exploratory(tmp_path, proxy, lambda seed: _own(seed) + _design(proxy)["delta"] / 4)
    (run,) = sweep.generate("small", "XT", "xtarget", tmp_path / "runs")
    (zero, *_) = _phase(tmp_path, "xtransfer", "llama-zero")
    assert (run["stage"], run["transfer_source"], run["log2_lr"], run["seed"], run["role_lr"]) == (
        "XT", "llama-zero", zero["log2_lr"], *sweep.confirmation_seeds(1), zero["role_lr"])
    w, d = sweep._shape("T", "deepseek", "small")[0]
    engine = sweep.base_config("small", "T", "deepseek", "engine", w, d, -8.0, 1)
    assert {key: run[key] for key in ("width", "depth", "batch_seqs", "tokens", "reference")} == {
        key: engine[key] for key in ("width", "depth", "batch_seqs", "tokens", "reference")
    }    # the T shape, transferred from the proxy like the Engine target run


def test_xtarget_selects_the_qualifying_transfer_by_val_not_test(tmp_path, proxy):
    delta = _design(proxy)["delta"]
    rows = _exploratory(tmp_path, proxy, lambda seed: _own(seed) + delta / 4, retuned=lambda seed: _own(seed) + delta / 2)
    for row in rows:    # zero-shot's test loss far worse than the retuned one's
        if row["stage"] == "X" and row.get("transfer_source") in ("llama-zero", "llama-retuned"):
            path = tmp_path / "runs" / row["name"] / "final.json"
            path.write_text(json.dumps({**json.loads(path.read_text()),
                                        "test_loss": 5.0 if row["transfer_source"] == "llama-zero" else 0.5}))
    assert len(sweep.qualifying_transfers(sweep._results(tmp_path / "runs"))) == 2    # it qualifies on val
    (run,) = sweep.generate("small", "XT", "xtarget", tmp_path / "runs")
    assert run["transfer_source"] == "llama-zero"    # retuned has the lower test loss, zero-shot the lower val mean


def test_xtarget_refuses_when_no_transfer_qualifies(tmp_path, proxy):
    _exploratory(tmp_path, proxy, lambda seed: _own(seed) + 4 * _design(proxy)["delta"])
    with pytest.raises(ValueError, match="xtarget is not due"):
        sweep.generate("small", "XT", "xtarget", tmp_path / "runs")


def _proxy_and_width_landscapes(tmp_path):
    """W and P's grids, W SP's follow-ups, P's seeds 2 and 3 and first look with a seed spread: everything the target
    phase derives from."""
    for stage in ("W", "P"):
        _finish(tmp_path, sweep.generate("small", stage, "grid", tmp_path / "runs"))
    _finish(tmp_path, sweep.generate("small", "P", "seeds", tmp_path / "runs"), jitter=0.01)
    _finish(tmp_path, due_looks("small", "P", tmp_path / "runs"), jitter=0.01)
    for config in sweep.generate("small", "P", "grid", tmp_path / "runs"):    # seed 1 sits at -jitter at its own points too
        _finish(tmp_path, [config], jitter=0.01)
    _finish(tmp_path, [c for c in sweep.generate("small", "W", "seeds", tmp_path / "runs") if c["arm"] == "sp"])


def test_target_sp_followup_adds_the_best_point_seeds_up_to_the_derived_count(tmp_path):
    _proxy_and_width_landscapes(tmp_path)
    counts = sweep.seed_counts("small", tmp_path / "runs")
    assert all(count > 2 for count in counts.values())    # more than the old fixed 3 seeds would not show a count's effect
    grid = sweep.generate("small", "T", "target", tmp_path / "runs")
    for arch, count in counts.items():
        runs = [c for c in grid if c["arch"] == arch]
        assert sorted(c["seed"] for c in runs if c["arm"] == "engine" and not c["engine_hold_betas"] and not c["transfer_source"]) == (
            [1] * sweep.TARGET_GRID_POINTS + list(sweep.confirmation_seeds(count)))    # the retuned Engine's seed-1 grid
        assert sorted(c["seed"] for c in runs if c["engine_hold_betas"]) == list(sweep.confirmation_seeds(count))    # paired with the engine's, seed 1 only chooses
    _finish(tmp_path, grid)
    followup = sweep.generate("small", "T", "target-seeds", tmp_path / "runs")
    assert sorted((row["arch"], row["seed"]) for row in followup) == sorted(
        (arch, seed) for arch, count in counts.items() for seed in sweep.confirmation_seeds(count)
    )
    for row in followup:
        source = [config for config in grid if config["arch"] == row["arch"] and config["arm"] == "sp" and config["seed"] == 1 and not config.get("transfer_source")]
        assert row["log2_lr"] == analyze.best_lr([
            {**config, "val_loss": (config["log2_lr"] - sweep.PROTOCOL["centres"][config["arch"]]["sp"]) ** 2}
            for config in source
        ])
    moved = [config for config in grid if config["arch"] == "llama" and config["arm"] == "engine" and config["seed"] == 1]
    best = sweep.proxy_lr(sweep._results(tmp_path / "runs"), "llama") + 0.5
    for config in moved:    # the retuned Engine's seed-1 best half an octave above P's lr
        write_run(tmp_path, config, finished=True, val_loss=(config["log2_lr"] - best) ** 2, test_loss=1.0)
    retuned = [row for row in sweep.generate("small", "T", "target-seeds", tmp_path / "runs") if row["arm"] == "engine"]
    assert sorted((row["arch"], row["log2_lr"], row["seed"]) for row in retuned) == [
        ("llama", best, seed) for seed in sweep.confirmation_seeds(counts["llama"])]


def test_the_target_phase_waits_for_the_users_acceptance_of_the_derived_seed_counts(tmp_path, monkeypatch):
    _proxy_and_width_landscapes(tmp_path)
    real = advance.expected    # every phase before the target complete: only its configs are due
    monkeypatch.setattr(advance, "expected", lambda due, variant, root: real(due, variant, root) if due.key == "target" else [])
    counts = sweep.seed_counts("small", tmp_path / "runs")
    accept = tmp_path / "ACCEPT_SEEDS"
    state, due, reason, _ = advance.decide(tmp_path, "small")    # no acceptance
    assert (state, due.key) == ("failed", "target")
    assert all(f"{arch} {count}" in reason for arch, count in counts.items()) and "stage2.sh --retry" in reason
    for arch, design in sweep.seed_designs("small", tmp_path / "runs").items():    # r̂, Δ, σ̂_d, n and the T cost, per architecture
        assert analyze.design_line(arch, design, "small") in reason
        assert design["r"] == pytest.approx(design["sigma"] / (design["kappa"] * verdicts.STEP**2))
    command = reason.split("accept them with: ")[1].split(", then rerun")[0]
    assert str(accept) in command
    accept.write_text("llama 2\ndeepseek 2\n")    # wrong counts: not what the power rule derived
    assert advance.decide(tmp_path, "small")[0] == "failed"
    accept.write_text(f"llama {counts['llama'] + 1}\ndeepseek {counts['deepseek']}\n")
    assert advance.decide(tmp_path, "small")[0] == "failed"
    subprocess.run(["bash", "-c", command], check=True)    # the command in the reason accepts exactly the derived counts
    state, due, _, _ = advance.decide(tmp_path, "small")
    assert (state, due.key) == ("submit", "target")
    assert sorted(c["seed"] for c in advance.expected(due, "small", tmp_path) if c["arch"] == "llama" and c["arm"] == "engine"
                  and not c["engine_hold_betas"] and not c["transfer_source"]) == (
        [1] * sweep.TARGET_GRID_POINTS + list(sweep.confirmation_seeds(counts["llama"])))


@pytest.mark.parametrize("variant", ["small", "medium"])
def test_a_target_run_costs_the_protocols_compute_arithmetic(variant):
    """Llama: 6 non-embedding params (the untied head among them) + 6 L T d FLOPs per token at the PROTOCOL's assumed MFU."""
    (width, depth), = sweep._shape("T", "llama", variant)
    tokens = sweep.base_config(variant, "T", "llama", "sp", width, depth, 0.0, 1)["tokens"]
    flops = tokens * (6 * nonembedding_params("llama", width, depth) + 6 * depth * 1024 * width)
    mfu = 0.25 if width <= 512 else 0.35 if width <= 1024 else 0.40
    assert sweep.run_gpu_hours(variant, "T", "llama") == pytest.approx(flops / (989e12 * mfu) / 3600)


def test_the_target_phase_is_not_generated_without_a_seed_count(tmp_path, monkeypatch):
    for stage in ("W", "P"):
        _finish(tmp_path, sweep.generate("small", stage, "grid", tmp_path / "runs"))
    _finish(tmp_path, sweep.generate("small", "P", "seeds", tmp_path / "runs"))
    _finish(tmp_path, due_looks("small", "P", tmp_path / "runs"))    # no seed spread: the count is undetermined
    real = advance.expected
    monkeypatch.setattr(advance, "expected", lambda due, variant, root: real(due, variant, root) if due.key == "target" else [])
    state, due, reason, _ = advance.decide(tmp_path, "small")
    assert (state, due.key) == ("failed", "target")
    assert "has no seed count" in reason
    assert not (tmp_path / "ACCEPT_SEEDS").exists()


def test_target_sp_center_skips_a_diverged_w_edge(tmp_path):
    configs = sweep.generate("small", "W", "grid", tmp_path / "runs")
    _finish(tmp_path, configs)
    _finish(tmp_path, [c for c in sweep.generate("small", "W", "seeds", tmp_path / "runs") if c["arm"] == "sp"])
    rows = sweep._results(tmp_path / "runs")
    clean = sweep.target_sp_center(rows, "llama", 2**28)
    _diverge(tmp_path, [curve[-1] for curve in _curves(configs) if curve[0]["arm"] == "sp"])
    assert sweep.target_sp_center(sweep._results(tmp_path / "runs"), "llama", 2**28) == clean    # the parabola uses only the optimum's neighbours


def _w_sp(seed_1, others=None):
    """Registered W SP curves at every width: seed 1's losses {lr: loss} (its grid, and an extension where given), and
    unless ``others`` is None every follow-up point the seeds phase registers from them (`sweep.follow_points`), at
    ``others``' loss for its lr, else seed 1's."""
    rows = []

    def run(config, loss):
        config = {**config, "name": sweep.run_name(config)}
        return {**config, "config": config, "val_loss": loss, "finished": True, "nonembedding_params": config["width"] ** 2}

    for template in sweep.phase_configs("small", "W", "grid", []):
        if (template["arch"], template["arm"]) != ("llama", "sp") or template["log2_lr"] != -10.0:
            continue
        rows += [run({**template, "log2_lr": lr, "seed": 1}, loss) for lr, loss in seed_1.items()]
        if others is not None:
            points = sweep.follow_points(rows, "W", "llama", "sp", width=template["width"])
            rows += [run({**template, "log2_lr": lr, "seed": seed}, others.get(lr, seed_1[lr])) for lr, seed in points]
    return rows


GRID = (-11.5, -11.0, -10.5, -10.0, -9.5, -9.0, -8.5)    # Llama SP's registered W grid


def test_target_sp_center_requires_the_seed_1_best_and_the_seed_averaged_minimum_to_be_interior():
    seed_1 = dict(zip(GRID, (1.6, 1.4, 1.2, 1.0, 1.1, 1.3, 1.4)))    # best at -10.0, interior
    for seeds_2_3 in ({-10.5: 1.2, -10.0: 1.0, -9.5: 1.1}, {-10.5: 1.3, -10.0: 0.9, -9.5: 1.0}):
        assert sweep.target_sp_center(_w_sp(seed_1, seeds_2_3), "llama", 2**20) == -10.0
    low = dict(zip(GRID, (1.2, 1.0, 1.1, 1.3, 1.4, 1.5, 1.6)))    # seed 1's best at -11.0, beside the edge
    with pytest.raises(ValueError, match="lacks a finite interior optimum"):    # seeds 2 and 3 move the averaged minimum to the edge
        sweep.target_sp_center(_w_sp(low, {-11.5: 0.1, -11.0: 1.0, -10.5: 1.1}), "llama", 2**20)
    falling = {**dict(zip(GRID, (1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6))), -12.5: 0.8, -12.0: 0.9}    # extended, still an edge
    with pytest.raises(ValueError, match="a registered follow-up point has no terminal run"):    # no follow-up in
        sweep.target_sp_center(_w_sp(falling), "llama", 2**20)
    with pytest.raises(ValueError, match="lacks a finite interior optimum"):
        sweep.target_sp_center(_w_sp(falling, {}), "llama", 2**20)
    with pytest.raises(ValueError, match="seed 1's registered points are not all terminal"):    # the extension not run
        sweep.target_sp_center(_w_sp({lr: loss for lr, loss in falling.items() if lr in GRID}), "llama", 2**20)
    with pytest.raises(ValueError, match="lacks a finite interior optimum"):    # a diverged neighbour of the seed-1 best
        sweep.target_sp_center(_w_sp(seed_1, {-10.5: None, -10.0: 1.0, -9.5: 1.1}), "llama", 2**20)


def test_a_config_edit_before_medium_keeps_the_shared_proxy_runs(tmp_path, monkeypatch):
    """An execution edit (micro-batch, compile) between the variants leaves the shared P runs MEDIUM's evidence."""
    _finish(tmp_path, sweep.generate("small", "P", "grid", tmp_path / "runs"))
    _finish(tmp_path, sweep.generate("small", "W", "grid", tmp_path / "runs"))
    small_seeds = sweep.generate("small", "P", "seeds", tmp_path / "runs")
    base_config = sweep.base_config

    def edited(*args, **kwargs):    # 1b.2's failure action: another micro-batch and compile setting
        return {**base_config(*args, **kwargs), "compile": False, "micro_seqs": 1}

    monkeypatch.setattr(sweep, "base_config", edited)
    rows = sweep._results(tmp_path / "runs")
    assert all(sweep.in_variant("medium", row) for row in rows if row["stage"] == "P")
    assert not any(sweep.in_variant("medium", row) for row in rows if row["stage"] == "W")    # the variants' W differ in tokens
    medium_seeds = sweep.generate("medium", "P", "seeds", tmp_path / "runs")
    # the shared P runs stay MEDIUM's evidence: the same follow-up recipes, now named for the edited execution
    assert medium_seeds and [c["recipe"] for c in medium_seeds] == [c["recipe"] for c in small_seeds]
    assert {c["name"] for c in medium_seeds}.isdisjoint(c["name"] for c in small_seeds)


def test_advance_prints_only_the_plan_that_advance_sh_parses(tmp_path, capsys):
    advance.main(["--variant", "small", "--root", str(tmp_path)])
    plan = json.loads(capsys.readouterr().out)    # sweep.generate must not print into the plan
    assert plan["state"] == "submit" and plan["phase"] == "grid" and plan["jobs"] == []


def test_proxy_lr_reads_only_p(tmp_path):
    _finish(tmp_path, sweep.generate("small", "P", "grid", tmp_path / "runs"))
    rows = sweep._results(tmp_path / "runs")
    before = {arch: sweep.proxy_lr(rows, arch) for arch in ("llama", "deepseek")}
    for arch in before:    # a lower seed-1 X run at another lr, at the same shape
        lowest = min(row["log2_lr"] for row in rows if row["arch"] == arch)
        config = sweep.base_config("small", "X", arch, "engine", *sweep.PROTOCOL["proxy"][arch], lowest, 1)
        config["name"] = f"x-{arch}"
        write_run(tmp_path, config, finished=True, val_loss=-1.0)
        assert lowest != before[arch]
    rows = sweep._results(tmp_path / "runs")
    assert {arch: sweep.proxy_lr(rows, arch) for arch in before} == before




def _flatten_p(tmp_path):
    """P's seeds all equal: no spread, so no seed count."""
    for path in (tmp_path / "runs").glob("*/final.json"):
        row = json.loads(path.read_text())
        if row["stage"] == "P":
            centre = sweep.PROTOCOL["centres"]["deepseek"][row["arm"]]
            path.write_text(json.dumps({**row, "val_loss": 1 + 0.2 * (row["log2_lr"] - centre) ** 2}))


def test_xtarget_is_judged_only_once_every_earlier_phase_is_complete(tmp_path, proxy, monkeypatch):
    shutil.copytree(proxy, tmp_path, dirs_exist_ok=True)    # DeepSeek's role scans: exploratory runs exist
    _flatten_p(tmp_path)
    state, due, reason, _ = advance.decide(tmp_path, "small")    # P's data cannot give n, but earlier phases are still due
    assert state == "submit" and due.key != "xtarget", reason
    real = advance.expected
    monkeypatch.setattr(advance, "expected", lambda due, variant, root: real(due, variant, root) if due.key == "xtarget" else [])
    state, due, reason, _ = advance.decide(tmp_path, "small")    # every earlier phase complete: xtarget is judged, and named
    assert (state, due) == ("failed", None) and reason.startswith("xtarget: deepseek has no seed count"), reason


def _noisy_p(root, configs, noise):
    """P runs on the planted parabola (κ = 0.4 at h = 0.5, seed 1 exact), the other seeds ``noise`` off by a fixed draw."""
    for config in configs:
        centre = sweep.PROTOCOL["centres"][config["arch"]][config["arm"]]
        jitter = noise * random.Random(config["name"]).gauss(0, 1) if config["seed"] > 1 else 0.0
        write_run(root, config, finished=True, val_loss=0.2 * (config["log2_lr"] - centre) ** 2 + jitter, test_loss=1.0, gpu_seconds=3600.0)


def _p_through_seeds(root, noise):
    for phase in ("grid", "seeds"):
        _noisy_p(root, sweep.generate("small", "P", phase, root / "runs"), noise)


def _kappa_only(monkeypatch):
    """Every phase before the kappa looks complete, and the ones after them judged only at the target."""
    real = advance.expected
    monkeypatch.setattr(advance, "expected", lambda due, variant, root: real(due, variant, root) if due.key.startswith("kappa-") or due.key == "target" else [])


def test_the_kappa_looks_then_gate_2_1s_later_looks_sit_between_seeds_and_the_target():
    """Gate 2.1's regret needs P's Δ, so the κ looks come first."""
    keys = [due.key for due in advance.BASE]
    assert keys[keys.index("seeds") + 1 : keys.index("target")] == (
        [f"kappa-{look}" for look in range(1, len(verdicts.LOOKS) + 1)]
        + [f"w-{look}" for look in range(1, len(verdicts.DRIFT_LOOKS))])


@pytest.mark.parametrize("noise", [0.0, 0.04, 5.0])
def test_the_kappa_looks_run_in_order_until_the_bound_is_precise(tmp_path, monkeypatch, noise):
    _p_through_seeds(tmp_path, noise)
    _kappa_only(monkeypatch)
    visited = []
    while True:
        state, due, reason, _ = advance.decide(tmp_path, "small")
        if due is None or due.key == "target":
            break
        assert state == "submit", reason
        assert due.key not in visited
        visited.append(due.key)
        look = int(due.key.removeprefix("kappa-"))
        configs = advance.expected(due, "small", tmp_path)
        rows = sweep._results(tmp_path / "runs")
        # the archs whose first unresolved look is this one, each with the look's new seeds at its seed-1 anchor
        waiting = [arch for arch in ("llama", "deepseek") if analyze.kappa_walk(rows, arch).due == look]
        assert waiting
        assert sorted((c["stage"], c["arch"], c["arm"], c["seed"], c["log2_lr"]) for c in configs) == sorted(
            ("P", arch, "engine", seed, lr) for arch in waiting for seed in sweep.kappa_seeds(look) for lr in analyze.anchor(rows, arch, "engine")[0]
        )
        _noisy_p(tmp_path, configs, noise)
    rows = sweep._results(tmp_path / "runs")
    final = {arch: analyze.kappa_walk(rows, arch) for arch in ("llama", "deepseek")}
    assert all(walked.due is None for walked in final.values())
    reached = [walked.last for walked in final.values()]
    assert visited == [f"kappa-{look}" for look in range(1, max(reached) + 1)]    # one key per look reached, in order
    assert due_looks("small", "P", tmp_path / "runs") == []    # done: nothing due
    state, due, reason, _ = advance.decide(tmp_path, "small")
    assert due.key == "target"
    if noise == 5.0:    # noise far above what κ resolves: every look negative, so the target phase fails on the tolerance
        assert all(walked.bound is None for walked in final.values())
        assert state == "failed" and "has no tolerance" in reason
    else:
        assert all(walked.bound is not None for walked in final.values())
    if noise == 0.04:
        assert max(reached) > 1    # the sequence was exercised


@pytest.mark.parametrize("phase", ["kappa-2", "target"])
def test_a_diverged_anchor_seed_stops_the_ladder_with_its_reason(tmp_path, monkeypatch, phase):
    """A diverged Engine seed at P's anchor leaves κ, hence Δ and n, undetermined: the phase fails with the reason."""
    _p_through_seeds(tmp_path, 0.04)
    _noisy_p(tmp_path, due_looks("small", "P", tmp_path / "runs"), 0.04)    # the first look is in
    centre = sweep.PROTOCOL["centres"]["llama"]["engine"]
    [config] = [c for c in sweep.generate("small", "P", "seeds", tmp_path / "runs")
                if (c["arch"], c["arm"], c["seed"], c["log2_lr"]) == ("llama", "engine", 2, centre)]
    _diverge(tmp_path, [config])
    real = advance.expected
    monkeypatch.setattr(advance, "expected", lambda due, variant, root: real(due, variant, root) if due.key == phase else [])
    state, due, reason, _ = advance.decide(tmp_path, "small")
    assert (state, due.key) == ("failed", phase)
    assert "llama" in reason and "diverged seed at its anchor" in reason


def test_the_kappa_looks_name_only_runs_the_seeds_phase_did_not_run(tmp_path):
    _p_through_seeds(tmp_path, 0.04)
    names = {row["name"] for row in sweep._results(tmp_path / "runs")}
    assert {c["name"] for c in sweep.generate("small", "P", "seeds", tmp_path / "runs")} <= names
    looks = due_looks("small", "P", tmp_path / "runs")
    assert {c["seed"] for c in looks} == {4, 5}    # the first look's seeds 2 and 3 are the seeds phase's
    assert not {c["name"] for c in looks} & names
