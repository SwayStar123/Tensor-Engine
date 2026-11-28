"""The d6 harness's `Trajectory` leaves the run bitwise unchanged, records each quantity at its own state or step, and
the fingerprints see a one-ulp change of a weight or a gradient."""
import numpy as np
import pytest
import torch

from experiments import d6_makeup as d6

CELL = dict(depth=4, k=1.0, seed=200, steps=40, log2_lr=-7)


@pytest.fixture(scope="module")
def plain():
    return d6.run(**CELL)


@pytest.fixture(scope="module")
def traced(tmp_path_factory):
    out = tmp_path_factory.mktemp("traj")
    row = d6.run(**CELL, traj=out)
    return row, np.load(out / row["traj_file"])


def test_instrumented_run_is_bitwise_identical(plain, traced):
    row, _ = traced
    for key in ("state_sha", "loss_sha", "val", "s", "rho", "dt", "floor", "step1_rho"):
        assert row[key] == plain[key], key


def test_quantities_sit_at_their_state_and_step(plain, traced):
    row, data = traced
    t = row["traj_t"]
    assert t == d6.checkpoints(CELL["steps"]) and t[:2] == [0, 1] and t[-1] == CELL["steps"]
    assert all(len(data[key]) == len(t) for key in data.files if key != "losses")
    assert len(data["losses"]) == CELL["steps"]
    assert [data["losses"][i] for i in t[:-1]] == list(data["loss"][:-1]) and np.isnan(data["loss"][-1])
    assert np.isnan(data["G_U"][-1]).all() and np.isnan(data["grad_total"][-1])
    # U(0) = W(1) - W(0) is both the first step's change and the second checkpoint's change from init and from prev
    assert np.array_equal(data["G_U"][0], data["G_D0"][1]) and np.array_equal(data["G_U"][0], data["G_Dp"][1])
    assert row["traj_rho_W"][-1] == plain["rho"]                      # the last state is the horizon's makeup
    assert np.all(data["grad_block"][:-1].sum(1) <= data["grad_total"][:-1])


@pytest.mark.parametrize("fault", ["weight", "grad"])
def test_fingerprints_see_one_ulp(plain, tmp_path, monkeypatch, fault):
    """Planted faults: an instrumentation that moves one weight (after the step) or one gradient (before it) one ulp."""
    hook = d6.Trajectory.after if fault == "weight" else d6.Trajectory.grads

    def nudged(self, *args):
        hook(self, *args)
        if self.active is not None:
            p = self.model.h[0].c_proj.weight
            x = p if fault == "weight" else p.grad
            with torch.no_grad():
                x.view(-1)[0] = torch.nextafter(x.view(-1)[0], torch.tensor(np.inf))
    monkeypatch.setattr(d6.Trajectory, "after" if fault == "weight" else "grads", nudged)
    row = d6.run(**CELL, traj=tmp_path)
    assert row["state_sha"] != plain["state_sha"] and row["loss_sha"] != plain["loss_sha"]


def test_diverged_run_keeps_one_entry_per_checkpoint(tmp_path):
    row = d6.run(**{**CELL, "log2_lr": 12.0}, traj=tmp_path)
    data = np.load(tmp_path / row["traj_file"])
    assert row["status"] == "diverged"
    assert all(len(data[key]) == len(row["traj_t"]) for key in data.files if key != "losses")
