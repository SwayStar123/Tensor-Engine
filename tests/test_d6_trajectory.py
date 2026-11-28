"""The d6 harness's `Trajectory` and `Tangent` leave the run bitwise unchanged, record each quantity at its own state or
step, the tangents are the run's derivatives, and the fingerprints see a one-ulp change of a weight or a gradient."""
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from experiments import d6_makeup as d6

CELL = dict(depth=4, k=1.0, seed=200, steps=40, log2_lr=-7)


@pytest.fixture(scope="module")
def plain():
    return d6.run(**CELL)


@pytest.fixture(scope="module")
def traced(tmp_path_factory):
    out = tmp_path_factory.mktemp("traj")
    row = d6.run(**CELL, traj=out, tangent_threads=2)
    return row, np.load(out / row["traj_file"])


def test_instrumented_run_is_bitwise_identical(plain, traced):
    row, _ = traced
    for key in ("state_sha", "loss_sha", "val", "s", "rho", "dt", "floor", "step1_rho"):
        assert row[key] == plain[key], key


def test_tangent_parts_sum_to_the_logit_tangent(traced):
    row, data = traced
    dz = data["dz"].astype(np.float64).reshape(2, -1)
    assert data["R"].shape == (2, CELL["depth"] + 2, CELL["depth"] + 2) and data["z"].shape == data["dz"].shape[1:]
    assert np.allclose(data["R"].sum((1, 2)), (dz ** 2).sum(1), rtol=1e-4)
    assert set(row["dval"]) == set(d6.TANGENTS) and data["T_G"].shape == (len(row["traj_t"]), 2, CELL["depth"], CELL["depth"])


def test_tangents_are_the_runs_derivatives():
    """The validation loss's and the probe logits' tangents against float64 central differences of a short
    double-precision run. delta = 1e-8:
    Adam's few |g| ~ eps entries make the loss rough in k on a ~1e-5 scale, so wider differences miss the derivative."""
    torch.set_num_threads(1)
    train, val = d6.CodeBytes("train"), d6.CodeBytes("val")
    batches = [val.batch(torch.Generator().manual_seed(9), d6.BATCH)]
    probe = val.batch(torch.Generator().manual_seed(4242), 2)

    def final(k, log2_lr, tangent=False):
        model, opt = d6.model_and_optimizer(2, k, 290, log2_lr)
        tan = d6.Tangent(model, opt, 1) if tangent else None
        gen = torch.Generator().manual_seed(10_290)
        for t in range(8):
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * d6.schedule(t, 8)
            x, y = train.batch(gen, d6.BATCH)
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad()
            loss.backward()
            if tan:
                tan.step(x, y)
            opt.step()
        with torch.no_grad():
            value = float(F.cross_entropy(model(batches[0][0]).flatten(0, 1), batches[0][1].flatten()))
            _, W, z = d6.writes(model, probe[0])
        dz = tan.probe(probe, d6.centred(W).flatten(1), final=True)["dz"] if tan else None
        return value, z, tan, dz
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        _, _, tan, dz = final(1.0, -7, True)
        jvp = tan.val(batches)
        delta = 1e-8
        ends = [(final(1.0 + delta, -7), final(1.0 - delta, -7)), (final(1.0, -7 + delta), final(1.0, -7 - delta))]
    finally:
        torch.set_default_dtype(default)
    fd = [(up[0] - dn[0]) / (2 * delta) for up, dn in ends]
    assert jvp == pytest.approx(fd, rel=1e-4) and all(math.isfinite(v) and v != 0 for v in jvp)
    for j, (up, dn) in enumerate(ends):
        fd_z = (up[1] - dn[1]) / (2 * delta)
        assert float((dz[j] - fd_z).norm() / fd_z.norm()) < 1e-4


def test_quantities_sit_at_their_state_and_step(plain, traced):
    row, data = traced
    t = row["traj_t"]
    assert t == d6.checkpoints(CELL["steps"]) and t[:2] == [0, 1] and t[-1] == CELL["steps"]
    assert all(len(data[key]) == len(t) for key in data.files if key not in ("losses", *d6.FINAL))
    assert len(data["losses"]) == CELL["steps"]
    assert [data["losses"][i] for i in t[:-1]] == list(data["loss"][:-1]) and np.isnan(data["loss"][-1])
    assert np.isnan(data["G_U"][-1]).all() and np.isnan(data["grad_total"][-1])
    # U(0) = W(1) - W(0) is both the first step's change and the second checkpoint's change from init and from prev
    assert np.array_equal(data["G_U"][0], data["G_D0"][1]) and np.array_equal(data["G_U"][0], data["G_Dp"][1])
    assert row["traj_rho_W"][-1] == plain["rho"]                      # the last state is the horizon's makeup
    assert np.all(data["grad_block"][:-1].sum(1) <= data["grad_total"][:-1])
    # the last step's update has no next gradient; every earlier checkpoint's alignment is read at step t + 1
    assert np.isnan(data["align_block"][-1]).all() and np.isfinite(data["align_block"][:-1]).all()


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
    assert all(len(data[key]) == len(row["traj_t"]) for key in data.files if key not in ("losses", *d6.FINAL))
