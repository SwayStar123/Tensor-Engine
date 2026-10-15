"""A norm gain's first Adam step in a square-linear/readout graph."""
import numpy as np
import pytest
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


def _draw(seed, widths=(64, 128, 256, 512), orthogonal_scale=1.0):
    graph, z_name = _graph()
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    names = (
        "rms", "aligned", "orthogonal", "linearization", "logit_norm",
        "exploding_logit_norm", "null_aligned", "null_linearization",
    )
    values = {name: [] for name in names}
    orthogonal_ratios = []
    generator = torch.Generator().manual_seed(seed)

    for width in widths:
        ratio = width / widths[0]
        shape = Shape({"hidden": widths[0], "out": 4}, {"width": ratio}, {})
        torch.manual_seed(seed * 1009 + width)
        model = GraphModel(graph, derivation, rules, shape).double()
        x = torch.randn(1, 1, width, generator=generator, dtype=torch.double)
        (before,), recorded = model(None, record=True, retain_grad=True, inputs={"x": x})
        # Keep the cotangent independent of the initialized weights.  Conditioning on a
        # cross-entropy cotangent would also condition on the softmax probabilities.
        output_cotangent = torch.randn(before.shape, generator=generator, dtype=torch.double)
        output_cotangent /= output_cotangent.norm()
        loss = (before * output_cotangent).sum()
        loss.backward()
        z = recorded[z_name][0]
        cotangent = z.grad.detach()
        gain = model.params["gain__0"]
        gradient = gain.grad.detach().clone()
        grad_rms = gradient.square().mean().sqrt().item()

        # base_eps is the value at the base width; choose it so the width-independent coefficient is 1e-12.
        groups = param_groups(model, 1.0, 1e-12 / widths[0], optimizer=ADAM)
        gain_group = next(group for group in groups if group["name"] == "gain__0")
        assert gain_group["lr"] == 1.0
        assert np.isclose(gain_group["eps"], 1e-12 / width, rtol=1e-12, atol=0)
        for group in groups:
            if group is not gain_group:
                group["lr"] = 0.0
        saved = gain.detach().clone()
        EngineOptimizer(groups).step()
        step = gain.detach() - saved
        expected_step = -gradient / (gradient.abs() + gain_group["eps"])
        torch.testing.assert_close(step, expected_step, rtol=1e-12, atol=1e-14)
        with torch.no_grad():
            (after,), changed = model(None, record=True, inputs={"x": x})
        dz = changed[z_name][0] - z.detach()
        unit = cotangent / cotangent.norm()
        aligned = (dz * unit).sum()
        orthogonal = dz - aligned * unit
        dlogit = after - before.detach()
        torch.testing.assert_close(before.grad, output_cotangent)

        # A growing readout component orthogonal to the objective is invisible to its linearization.
        direction = torch.zeros_like(output_cotangent)
        direction[..., output_cotangent.abs().argmin().item()] = 1
        direction -= (direction * output_cotangent).sum() * output_cotangent
        direction /= direction.norm()
        if (direction * dlogit).sum() < 0:
            direction.neg_()
        exploding_dlogit = dlogit + 10 * np.sqrt(ratio) * dlogit.norm() * direction
        torch.testing.assert_close(
            (exploding_dlogit * output_cotangent).sum(), (dlogit * output_cotangent).sum(),
        )

        # The null has exactly the shipped step's coordinate magnitudes but signs independent of the gradient.
        with torch.no_grad():
            gain.copy_(saved)
            signs = torch.empty_like(step).bernoulli_(0.5, generator=generator).mul_(2).sub_(1)
            gain.add_(step.abs() * signs)
            (null_after,), null_changed = model(None, record=True, inputs={"x": x})
        null_dz = null_changed[z_name][0] - z.detach()

        orthogonal_rms = orthogonal.square().mean().sqrt().item() * orthogonal_scale
        # square has c_W=1 here; norm makes ||xhat||=sqrt(n), so the prediction is one.
        prediction = np.sqrt(1 / width) * np.sqrt(width)
        orthogonal_ratios.append(orthogonal_rms / prediction)
        values["rms"].append(dz.square().mean().sqrt().item())
        values["aligned"].append(aligned.abs().item())
        values["orthogonal"].append(orthogonal_rms)
        values["linearization"].append((dlogit * output_cotangent).sum().abs().item())
        values["logit_norm"].append(dlogit.norm(dim=-1).mean().item())
        values["exploding_logit_norm"].append(exploding_dlogit.norm(dim=-1).mean().item())
        values["null_aligned"].append((null_dz * unit).sum().abs().item())
        values["null_linearization"].append(
            ((null_after - before.detach()) * output_cotangent).sum().abs().item()
        )

        # The engine's training cotangent and gain-gradient normalisations are both entrywise n^-1.
        assert 0.08 < width * cotangent.square().mean().sqrt().item() < 20
        assert 0.08 < width * grad_rms < 20

    slopes = {name: _slope(widths, samples) for name, samples in values.items()}
    return slopes, float(np.sqrt(np.mean(np.square(orthogonal_ratios))))


def _assert_orthogonal_amplitude(ratio):
    assert 0.45 < ratio < 1.55


def _assert_exponent_ci(samples, prediction, tolerance=0.4):
    standard_error = samples.std(ddof=1) / np.sqrt(len(samples))
    assert abs(samples.mean() - prediction) + 2.2 * standard_error < tolerance


def _cross_entropy_draw(seed, *, train_steps=0, gain_lr=0.1, gain_lr_power=0.0,
                        widths=(64, 128, 256, 512)):
    """Run a CE gain step, optionally after ordinary shipped-path training."""
    graph, z_name = _graph()
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    generator = torch.Generator().manual_seed(seed)
    values = {name: [] for name in ("logits", "aligned", "orthogonal", "linearization", "loss")}
    conditions = []
    for width in widths:
        shape = Shape({"hidden": widths[0], "out": 4}, {"width": width / widths[0]}, {})
        torch.manual_seed(seed * 1009 + width)
        model = GraphModel(graph, derivation, rules, shape).double()
        groups = param_groups(model, 0.03, 1e-12 / widths[0], optimizer=ADAM)
        optimizer = EngineOptimizer(groups)
        for step_index in range(train_steps):
            optimizer.zero_grad()
            x_train = torch.randn(4, 1, width, generator=generator, dtype=torch.double)
            (logits_train,), _ = model(None, inputs={"x": x_train})
            targets_train = torch.tensor([(seed + step_index + i) % 4 for i in range(4)])
            F.cross_entropy(logits_train[:, 0], targets_train).backward()
            optimizer.step()

        optimizer.zero_grad()
        x = torch.randn(1, 1, width, generator=generator, dtype=torch.double)
        target = torch.tensor([(seed + 1) % 4])
        (before,), recorded = model(None, record=True, retain_grad=True, inputs={"x": x})
        loss_before = F.cross_entropy(before[:, 0], target)
        loss_before.backward()
        z = recorded[z_name][0]
        cotangent = z.grad.detach()
        gain = model.params["gain__0"]
        gradient = gain.grad.detach().clone()

        # These are the deterministic trained-weight hypotheses used in the finding:
        # bounded scaled operator norms, and non-vanishing signed gain-gradient alignment.
        square = model.params["square__0"].detach()
        readout = model.params["readout__0"].detach()
        op_square = float(torch.linalg.matrix_norm(square, ord=2))
        op_readout = float(torch.linalg.matrix_norm(readout, ord=2) * np.sqrt(width))
        sign_alignment = float(gradient.abs().mean() / gradient.square().mean().sqrt())
        conditions.append((op_square, op_readout, sign_alignment))

        diagnostic_lr = gain_lr * (width / widths[0]) ** gain_lr_power
        diagnostic_groups = param_groups(model, diagnostic_lr, 1e-12 / widths[0], optimizer=ADAM)
        gain_group = next(group for group in diagnostic_groups if group["name"] == "gain__0")
        for group in diagnostic_groups:
            if group is not gain_group:
                group["lr"] = 0.0
        EngineOptimizer(diagnostic_groups).step()
        with torch.no_grad():
            (after,), changed = model(None, record=True, inputs={"x": x})
            loss_after = F.cross_entropy(after[:, 0], target)
        dz = changed[z_name][0] - z.detach()
        unit = cotangent / cotangent.norm()
        aligned = (dz * unit).sum()
        orthogonal = dz - aligned * unit
        dlogit = after - before.detach()
        output_cotangent = before.grad.detach()

        values["logits"].append(dlogit.norm().item())
        values["aligned"].append(aligned.abs().item())
        values["orthogonal"].append(orthogonal.square().mean().sqrt().item())
        values["linearization"].append(-(dlogit * output_cotangent).sum().item())
        values["loss"].append((loss_before - loss_after).item())
    assert min(min(row) for row in conditions) > 0
    return {name: _slope(widths, samples) for name, samples in values.items()}, np.array(conditions)


def test_engine_coefficients_for_gain_square_linear_fixed_readout():
    graph, _ = _graph()
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    assert str(derivation.params["gain"].grad_out) == "n^-1"
    assert str(rules["gain"].lr) == "1"
    assert str(rules["gain"].eps) == "n^-1"
    assert str(rules["square"].init_std) == "n^(-1/2)"
    assert str(rules["readout"].init_std) == "n^-1"


@pytest.mark.slow
def test_shipped_gain_step_has_predicted_signal_and_null_scaling():
    draws = [_draw(seed) for seed in range(64)]
    slopes = {name: np.array([row[0][name] for row in draws]) for name in draws[0][0]}

    # Each prediction is checked directly, rather than merely ordered against a fitted cutoff.
    assert abs(slopes["aligned"].mean() - 0.5) < 0.2
    assert abs(slopes["rms"].mean()) < 0.15
    assert abs(slopes["orthogonal"].mean()) < 0.15
    assert abs(slopes["linearization"].mean()) < 0.15
    _assert_exponent_ci(slopes["logit_norm"], 0.0)
    with pytest.raises(AssertionError):
        _assert_exponent_ci(slopes["exploding_logit_norm"], 0.0)
    # Require the whole confidence interval to be close to the prediction, not merely to contain it.
    for name, prediction in (("null_aligned", 0.0), ("null_linearization", -0.5)):
        _assert_exponent_ci(slopes[name], prediction)

    # Negative control: a sqrt(width) factor shifts either exponent by +1/2.
    for name, prediction in (("null_aligned", 0.0), ("null_linearization", -0.5)):
        with pytest.raises(AssertionError):
            _assert_exponent_ci(slopes[name] + 0.5, prediction)

    ratio = float(np.sqrt(np.mean(np.square([row[1] for row in draws]))))
    _assert_orthogonal_amplitude(ratio)
    # Negative control: slope-only checks cannot notice this attenuation, but the amplitude check must.
    attenuated = [_draw(seed, orthogonal_scale=1e-12)[1] for seed in range(4)]
    with pytest.raises(AssertionError):
        _assert_orthogonal_amplitude(float(np.sqrt(np.mean(np.square(attenuated)))))


@pytest.mark.slow
def test_cross_entropy_gain_step_survives_initialized_logit_dependence():
    draws = [_cross_entropy_draw(seed)[0] for seed in range(12)]
    slopes = {name: np.array([draw[name] for draw in draws]) for name in draws[0]}
    for name in ("logits", "orthogonal", "linearization", "loss"):
        _assert_exponent_ci(slopes[name], 0.0, tolerance=0.45)
    assert abs(slopes["aligned"].mean() - 0.5) < 0.3

    # A width-scaled gain lr shifts every first-order observable and must be detected.
    with pytest.raises(AssertionError):
        _assert_exponent_ci(slopes["linearization"] - 0.5, 0.0, tolerance=0.45)


@pytest.mark.slow
def test_cross_entropy_gain_step_after_shipped_path_training():
    results = [_cross_entropy_draw(seed, train_steps=3) for seed in range(12)]
    slopes = {name: np.array([result[0][name] for result in results]) for name in results[0][0]}
    for name in ("logits", "orthogonal", "linearization", "loss"):
        _assert_exponent_ci(slopes[name], 0.0, tolerance=0.5)
    assert abs(slopes["aligned"].mean() - 0.5) < 0.35

    conditions = np.concatenate([result[1] for result in results])
    assert conditions[:, 0].max() < 3.0
    assert conditions[:, 1].max() < 12.0
    assert conditions[:, 2].min() > 0.25

    # Attenuating the diagnostic gain lr by sqrt(width) changes the predicted exponent.
    attenuated = [_cross_entropy_draw(seed, train_steps=3, gain_lr_power=-0.5)[0]
                  for seed in range(4)]
    attenuated_slopes = np.array([draw["linearization"] for draw in attenuated])
    with pytest.raises(AssertionError):
        _assert_exponent_ci(attenuated_slopes, 0.0, tolerance=0.5)
