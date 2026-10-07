"""A norm gain's first Adam step in a square-linear/readout graph."""
import numpy as np
import torch
import torch.nn.functional as F

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer


def _graph():
    graph = Graph()
    hidden, out = graph.dim("hidden", width=1), graph.dim("out")
    x = graph.input("x", hidden)
    z = graph.linear(graph.norm(x, "gain"), hidden, "square")
    graph.loss(graph.linear(z, out, "readout"))
    return graph, z.name


def _slope(widths, values):
    return float(np.polyfit(np.log(widths), np.log(values), 1)[0])


def _draw(seed, widths=(64, 128, 256, 512)):
    graph, z_name = _graph()
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    result = {name: [] for name in ("rms", "aligned", "orthogonal", "loss", "null_aligned", "null_loss")}
    generator = torch.Generator().manual_seed(seed)

    for width in widths:
        ratio = width / widths[0]
        shape = Shape({"hidden": widths[0], "out": 4}, {"width": ratio}, {})
        torch.manual_seed(seed * 1009 + width)
        model = GraphModel(graph, derivation, rules, shape).double()
        x = torch.randn(1, 1, width, generator=generator, dtype=torch.double)
        targets = torch.randint(0, 4, (1, 1), generator=generator)
        (before,), recorded = model(None, record=True, retain_grad=True, inputs={"x": x})
        loss = F.cross_entropy(before.flatten(0, 1), targets.flatten())
        loss.backward()
        z = recorded[z_name][0]
        cotangent = z.grad.detach()
        gain = model.params["gain__0"]
        grad_rms = gain.grad.detach().square().mean().sqrt().item()

        groups = param_groups(model, 1.0, 1e-12, optimizer=ADAM)
        gain_group = next(group for group in groups if group["name"] == "gain__0")
        assert gain_group["lr"] == 1.0
        assert np.isclose(gain_group["eps"], 1e-12 / width)
        for group in groups:
            if group is not gain_group:
                group["lr"] = 0.0
        saved = gain.detach().clone()
        EngineOptimizer(groups).step()
        step = gain.detach() - saved
        with torch.no_grad():
            (after,), changed = model(None, record=True, inputs={"x": x})
        dz = changed[z_name][0] - z.detach()
        unit = cotangent / cotangent.norm()
        aligned = (dz * unit).sum()
        orthogonal = dz - aligned * unit
        dlogit = after - before.detach()
        output_cotangent = before.grad.detach()

        # The null has exactly the shipped step's coordinate magnitudes but signs independent of the gradient.
        with torch.no_grad():
            gain.copy_(saved)
            signs = torch.empty_like(step).bernoulli_(0.5, generator=generator).mul_(2).sub_(1)
            gain.add_(step.abs() * signs)
        with torch.no_grad():
            (null_after,), null_changed = model(None, record=True, inputs={"x": x})
        null_dz = null_changed[z_name][0] - z.detach()

        result["rms"].append(dz.square().mean().sqrt().item())
        result["aligned"].append(aligned.abs().item())
        result["orthogonal"].append(orthogonal.square().mean().sqrt().item())
        result["loss"].append((dlogit * output_cotangent).sum().abs().item())
        result["null_aligned"].append((null_dz * unit).sum().abs().item())
        result["null_loss"].append(((null_after - before.detach()) * output_cotangent).sum().abs().item())

        # The engine's training cotangent and gain-gradient normalisations are both entrywise n^-1.
        assert 0.08 < width * cotangent.square().mean().sqrt().item() < 20
        assert 0.08 < width * grad_rms < 20

    return {name: _slope(widths, values) for name, values in result.items()}


def test_engine_coefficients_for_gain_square_linear_fixed_readout():
    graph, _ = _graph()
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    assert str(derivation.params["gain"].grad_out) == "n^-1"
    assert str(rules["gain"].lr) == "1"
    assert str(rules["gain"].eps) == "n^-1"
    assert str(rules["square"].init_std) == "n^(-1/2)"
    assert str(rules["readout"].init_std) == "n^-1"


def test_shipped_gain_step_has_stable_loss_and_separates_from_independent_null():
    calibration = [_draw(seed) for seed in range(4)]
    held_out = [_draw(seed) for seed in range(4, 8)]

    # Thresholds are fixed only from independent calibration draws, halfway between signal and its null.
    aligned_cut = np.mean([row["aligned"] + row["null_aligned"] for row in calibration]) / 2
    loss_cut = np.mean([row["loss"] + row["null_loss"] for row in calibration]) / 2
    assert np.mean([row["aligned"] for row in held_out]) > aligned_cut
    assert np.mean([row["null_aligned"] for row in held_out]) < aligned_cut
    assert np.mean([row["loss"] for row in held_out]) > loss_cut
    assert np.mean([row["null_loss"] for row in held_out]) < loss_cut
    assert abs(np.mean([row["rms"] for row in held_out])) < 0.15
    assert abs(np.mean([row["orthogonal"] for row in held_out])) < 0.15
    assert abs(np.mean([row["loss"] for row in held_out])) < 0.15
