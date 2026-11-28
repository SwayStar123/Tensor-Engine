"""The d6 harness's `Trajectory` leaves the run bitwise unchanged, and the fingerprint sees a one-ulp change."""
import numpy as np
import pytest
import torch

pytest.importorskip("torch")
from experiments import d6_makeup as d6  # noqa: E402

CELL = dict(depth=4, k=1.0, seed=200, steps=40, log2_lr=-7)


@pytest.fixture(scope="module")
def plain():
    return d6.run(**CELL)


def test_instrumented_run_is_bitwise_identical(plain, tmp_path):
    traced = d6.run(**CELL, traj=tmp_path)
    for key in ("state_sha", "loss_sha", "val", "s", "rho", "dt", "floor", "step1_rho"):
        assert traced[key] == plain[key], key
    assert traced["traj_t"] == d6.checkpoints(CELL["steps"])
    data = np.load(tmp_path / traced["traj_file"])
    n = len(traced["traj_t"])
    assert data["G_W"].shape == (n, 10) and data["G_U"].shape == (n - 1, 10) and len(data["losses"]) == CELL["steps"]
    assert traced["traj_rho_W"][-1] == pytest.approx(plain["rho"], rel=1e-5)   # the last state is the horizon's
    assert traced["traj_loss"][0] == pytest.approx(float(data["losses"][0]))


def test_fingerprint_sees_one_ulp(plain, tmp_path, monkeypatch):
    after = d6.Trajectory.after

    def nudged(self):                   # the planted fault: an instrumentation that moves one weight by one ulp
        after(self)
        with torch.no_grad():
            w = self.model.h[0].c_proj.weight
            w.view(-1)[0] = torch.nextafter(w.view(-1)[0], torch.tensor(np.inf))
    monkeypatch.setattr(d6.Trajectory, "after", nudged)
    assert d6.run(**CELL, traj=tmp_path)["state_sha"] != plain["state_sha"]
