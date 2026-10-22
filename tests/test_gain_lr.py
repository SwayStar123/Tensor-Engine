"""A norm gain's first Adam step in a square-linear/readout graph."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine import torch_ops
from tensor_engine.assumptions import GAIN_COTANGENT_NONDEGENERACY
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
    readout_op = next(op for op in graph.ops if op.param is not None and op.param.name == "readout")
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
        assert model.weight_std(readout_op) == widths[0] ** -0.5 / (width / widths[0])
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


def test_gain_cotangent_assumption_is_scoped_to_learned_norm_gain():
    graph, _ = _graph()
    derivation = derive_for(graph, ADAM)
    assert GAIN_COTANGENT_NONDEGENERACY in derivation.stated
    assert GAIN_COTANGENT_NONDEGENERACY in derivation.param_stated["gain"]
    assert GAIN_COTANGENT_NONDEGENERACY not in derivation.param_stated["square"]
    assert GAIN_COTANGENT_NONDEGENERACY not in derivation.param_stated["readout"]
    assert GAIN_COTANGENT_NONDEGENERACY in parameterize(derivation, ADAM)["gain"].assumes

    without_gain = Graph()
    hidden = without_gain.dim("hidden", width=1)
    without_gain.loss(without_gain.norm(without_gain.input("x", hidden), "fixed", gain=False))
    assert GAIN_COTANGENT_NONDEGENERACY not in derive_for(without_gain, ADAM).stated


def _assert_remainders_vanish(draws, widths=(64, 128, 256, 512)):
    widths = np.asarray(widths)
    for name in ("hidden_remainder", "logit_remainder", "linearization_remainder"):
        samples = np.asarray([draw[1][name] for draw in draws])
        slope = _slope(widths, np.sqrt(np.mean(samples ** 2, axis=0)))
        # Corrected held-out slopes were -0.18, -0.35, and -0.61; freeze a margin above the slowest.
        assert slope < -0.1, name


def _first_gain_step(model, gain, gradient, base_lr, base_eps):
    groups = param_groups(model, base_lr, base_eps, optimizer=ADAM)
    gain_group = next(group for group in groups if group["name"] == "gain__0")
    for group in groups:
        if group is not gain_group:
            group["lr"] = 0.0
    gain.grad = gradient
    before = gain.detach().clone()
    EngineOptimizer(groups).step()
    step = gain.detach() - before
    expected = -gain_group["lr"] * gradient / (gradient.abs() + gain_group["eps"])
    torch.testing.assert_close(step, expected, rtol=1e-12, atol=1e-14)


def _gain_premise_draw(seed, readout_power, train_steps, widths=(64, 128, 256, 512)):
    """Measure the gain-cotangent premise through the executed training path."""
    graph, _ = _graph()
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    readout_op = next(op for op in graph.ops if op.param is not None and op.param.name == "readout")
    generator = torch.Generator().manual_seed(seed)
    measurements = []
    readout_rms = []
    for width in widths:
        shape = Shape({"hidden": widths[0], "out": 4}, {"width": width / widths[0]}, {})
        torch.manual_seed(seed * 1009 + width)
        model = GraphModel(graph, derivation, rules, shape).double()
        assert model.weight_std(readout_op) == widths[0] ** -0.5 / (width / widths[0])
        shipped_rms = model.params["readout__0"].square().mean().sqrt().item()
        assert 0.7 < shipped_rms * width / widths[0] ** 0.5 < 1.3
        # The shipped rule is n^-1.  This multiplier also exercises the n^-1/2 case
        # without replacing GraphModel's initializer or the optimizer path.
        with torch.no_grad():
            model.params["readout__0"].mul_((width / widths[0]) ** readout_power)
        readout_rms.append(model.params["readout__0"].square().mean().sqrt().item())
        groups = param_groups(model, 0.03, 1e-12 / widths[0], optimizer=ADAM)
        optimizer = EngineOptimizer(groups)
        for step_index in range(train_steps):
            optimizer.zero_grad()
            x_train = torch.randn(4, 1, width, generator=generator, dtype=torch.double)
            (logits,), _ = model(None, inputs={"x": x_train})
            targets = torch.tensor([(seed + step_index + i) % 4 for i in range(4)])
            F.cross_entropy(logits[:, 0], targets).backward()
            optimizer.step()

        optimizer.zero_grad()
        x = torch.randn(1, 1, width, generator=generator, dtype=torch.double)
        target = torch.tensor([(seed + train_steps + 1) % 4])
        (logits,), recorded = model(None, record=True, retain_grad=True, inputs={"x": x})
        F.cross_entropy(logits[:, 0], target).backward()
        q = recorded["gain"][0].grad.detach().flatten()
        xhat = torch_ops.norm(x, 1, eps=1e-12, kind="rms").detach().flatten()
        gradient = q * xhat
        torch.testing.assert_close(
            gradient.reshape_as(model.params["gain__0"]), model.params["gain__0"].grad,
        )
        noise = torch.randn(q.shape, generator=generator, dtype=q.dtype)
        noise *= 0.1 * q.square().mean().sqrt() / noise.square().mean().sqrt()
        flip_fraction = ((q + noise).sign() != q.sign()).double().mean().item()
        rate_draws = []
        rate_scale = 0.2 * (width / widths[0]) ** (-1 / 3)
        for _ in range(32):
            rate_noise = torch.randn(q.shape, generator=generator, dtype=q.dtype)
            rate_noise *= rate_scale * q.square().mean().sqrt() / rate_noise.square().mean().sqrt()
            rate_draws.append(((q + rate_noise).sign() != q.sign()).double().mean())
        rate_flips = torch.stack(rate_draws).mean().item()
        alignment = gradient.abs().sum() / (q.norm() * xhat.norm())

        # Hoeffding's two-sided conditional bound for independent random signs, at alpha=.01.
        null_cutoff = (
            np.sqrt(2 * np.log(200)) * gradient.norm() / (q.norm() * xhat.norm())
        ).item()

        # Concentrating q where the normalized activation is smallest breaks both
        # coordinate anti-concentration and the weighted-l1 premise.
        broken_q = torch.full_like(q, 0.02 * q.square().mean().sqrt())
        head = xhat.abs().argmin()
        broken_q[head] = torch.sqrt(q.square().sum() - broken_q.square().sum() + broken_q[head].square())
        broken_alignment = (broken_q * xhat).abs().sum() / (broken_q.norm() * xhat.norm())
        broken_noise = torch.randn(broken_q.shape, generator=generator, dtype=q.dtype)
        broken_noise *= 0.1 * broken_q.square().mean().sqrt() / broken_noise.square().mean().sqrt()
        broken_flips = (
            (broken_q + broken_noise).sign() != broken_q.sign()
        ).double().mean().item()

        # Dense controls straddle the predeclared 0.06 flip-fraction acceptance threshold.
        transition_flips = []
        for tail_ratio in (0.2, 0.1):
            control = torch.full_like(q, tail_ratio * q.square().mean().sqrt())
            control[head] = torch.sqrt(q.square().sum() - control.square().sum() + control[head].square())
            draws = []
            for _ in range(32):
                control_noise = torch.randn(control.shape, generator=generator, dtype=q.dtype)
                control_noise *= 0.1 * control.square().mean().sqrt() / control_noise.square().mean().sqrt()
                draws.append(((control + control_noise).sign() != control.sign()).double().mean())
            transition_flips.append(torch.stack(draws).mean().item())
        measurements.append({
            "flips": flip_fraction,
            "rate_flips": rate_flips,
            "alignment": alignment.item(),
            "null_cutoff": null_cutoff,
            "broken_flips": broken_flips,
            "broken_alignment": broken_alignment.item(),
            "transition_flips": transition_flips,
        })
    assert abs(_slope(widths, readout_rms) - (-1 + readout_power)) < 0.1
    return measurements


def _cross_entropy_draw(seed, *, train_steps=0, gain_lr=0.1, gain_lr_power=0.0,
                        widths=(64, 128, 256, 512)):
    graph, z_name = _graph()
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    generator = torch.Generator().manual_seed(seed)
    names = (
        "logits", "aligned", "orthogonal", "linearization", "loss",
        "delta_norm", "perturbation_norm", "hidden_remainder", "logit_remainder",
        "linearization_remainder", "coupled_flips", "independent_flips",
    )
    values = {name: [] for name in names}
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
        loss_before.backward(retain_graph=True)
        output_cotangent = before.grad.detach().clone()
        z = recorded[z_name][0]
        cotangent = z.grad.detach()
        gain = model.params["gain__0"]
        gradient = gain.grad.detach().clone()
        coupled_q = recorded["gain"][0].grad.detach().clone()
        probabilities = before.detach().softmax(dim=-1)
        uniform = torch.full_like(probabilities, 1 / probabilities.shape[-1])
        delta = probabilities - uniform
        model.zero_grad()
        for tensor in recorded["gain"]:
            tensor.grad = None
        a0 = uniform.clone()
        a0[:, 0, target.item()] -= 1
        before.backward(a0)
        independent_q = recorded["gain"][0].grad.detach().clone()
        independent_gradient = gain.grad.detach().clone()
        perturbation = coupled_q - independent_q

        # Draw the control perturbation from independent weights and data, rather than
        # rearranging coordinates of a perturbation coupled to this sample.
        torch.manual_seed((seed + 1) * 104729 + width)
        control_model = GraphModel(graph, derivation, rules, shape).double()
        control_generator = torch.Generator().manual_seed((seed + 1) * 130363 + width)
        control_x = torch.randn(1, 1, width, generator=control_generator, dtype=torch.double)
        (control_before,), control_recorded = control_model(
            None, record=True, retain_grad=True, inputs={"x": control_x},
        )
        control_target = torch.tensor([(seed + 2) % 4])
        F.cross_entropy(control_before[:, 0], control_target).backward(retain_graph=True)
        control_coupled_q = control_recorded["gain"][0].grad.detach().clone()
        control_model.zero_grad()
        for tensor in control_recorded["gain"]:
            tensor.grad = None
        control_a0 = torch.full_like(control_before, 1 / control_before.shape[-1])
        control_a0[:, 0, control_target.item()] -= 1
        control_before.backward(control_a0)
        control_perturbation = control_coupled_q - control_recorded["gain"][0].grad.detach()
        control_norm = control_perturbation.norm()
        assert control_norm > 0
        control_perturbation *= perturbation.norm() / control_norm
        coupled_flips = (coupled_q.sign() != independent_q.sign()).double().mean()
        independent_flips = (
            (independent_q + control_perturbation).sign() != independent_q.sign()
        ).double().mean()
        diagnostic_lr = gain_lr * (width / widths[0]) ** gain_lr_power
        saved = gain.detach().clone()
        _first_gain_step(model, gain, gradient, diagnostic_lr, 1e-12 / widths[0])
        with torch.no_grad():
            (after,), changed = model(None, record=True, inputs={"x": x})
            loss_after = F.cross_entropy(after[:, 0], target)
        dz = changed[z_name][0] - z.detach()
        unit = cotangent / cotangent.norm()
        aligned = (dz * unit).sum()
        orthogonal = dz - aligned * unit
        dlogit = after - before.detach()

        with torch.no_grad():
            gain.copy_(saved)
        _first_gain_step(model, gain, independent_gradient, diagnostic_lr, 1e-12 / widths[0])
        with torch.no_grad():
            (independent_after,), independent_changed = model(
                None, record=True, inputs={"x": x},
            )
        independent_dz = independent_changed[z_name][0] - z.detach()
        independent_dlogit = independent_after - before.detach()

        values["logits"].append(dlogit.norm().item())
        values["aligned"].append(aligned.abs().item())
        values["orthogonal"].append(orthogonal.square().mean().sqrt().item())
        values["linearization"].append(-(dlogit * output_cotangent).sum().item())
        values["loss"].append((loss_before - loss_after).item())
        values["delta_norm"].append(delta.norm().item())
        values["perturbation_norm"].append(perturbation.norm().item())
        values["hidden_remainder"].append(
            (dz - independent_dz).square().mean().sqrt().item()
        )
        values["logit_remainder"].append((dlogit - independent_dlogit).norm().item())
        values["linearization_remainder"].append(
            ((dlogit - independent_dlogit) * output_cotangent).sum().abs().item()
        )
        values["coupled_flips"].append(coupled_flips.item())
        values["independent_flips"].append(independent_flips.item())
    slopes = {name: _slope(widths, samples) for name, samples in values.items()
              if name not in ("coupled_flips", "independent_flips")}
    diagnostics = {
        name: values[name] for name in (
            "coupled_flips", "independent_flips", "hidden_remainder",
            "logit_remainder", "linearization_remainder",
        )
    }
    return slopes, diagnostics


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
    draws = [_cross_entropy_draw(seed) for seed in range(12)]
    slopes = {name: np.array([draw[0][name] for draw in draws]) for name in draws[0][0]}
    # Margins were frozen on seeds 64--75 at held-out widths 80, 160, 320, and 640.
    for name in ("logits", "orthogonal", "linearization", "loss"):
        _assert_exponent_ci(slopes[name], 0.0, tolerance=0.4)
    _assert_exponent_ci(slopes["aligned"], 0.5, tolerance=0.4)
    _assert_exponent_ci(slopes["delta_norm"], -0.5, tolerance=0.25)
    _assert_exponent_ci(slopes["perturbation_norm"], -1.0, tolerance=0.35)
    for name in ("coupled_flips", "independent_flips"):
        pooled = np.mean([draw[1][name] for draw in draws], axis=0)
        assert abs(_slope((64, 128, 256, 512), pooled) + 0.5) < 0.2
    _assert_remainders_vanish(draws)

    # Mutate each diagnostic independently so every assertion has its own power check.
    for name in ("hidden_remainder", "logit_remainder", "linearization_remainder"):
        constant_remainders = []
        for draw_slopes, diagnostics in draws:
            mutated = dict(diagnostics)
            mutated[name] = np.ones_like(diagnostics[name])
            constant_remainders.append((draw_slopes, mutated))
        with pytest.raises(AssertionError):
            _assert_remainders_vanish(constant_remainders)

    # The negative control changes the actual param-group coefficient and optimizer step.
    attenuated = [_cross_entropy_draw(seed, gain_lr_power=-0.5) for seed in range(4)]
    attenuated_slopes = np.array([draw[0]["linearization"] for draw in attenuated])
    with pytest.raises(AssertionError):
        _assert_exponent_ci(attenuated_slopes, 0.0, tolerance=0.4)


@pytest.mark.slow
def test_cross_entropy_gain_step_after_shipped_path_training():
    results = [_cross_entropy_draw(seed, train_steps=3) for seed in range(12)]
    slopes = {name: np.array([result[0][name] for result in results]) for name in results[0][0]}
    # Frozen on seeds 64--75 and held-out widths 80--640; this is finite-width evidence only.
    for name in ("logits", "orthogonal"):
        _assert_exponent_ci(slopes[name], 0.0, tolerance=0.2)
    _assert_exponent_ci(slopes["linearization"], 0.0, tolerance=0.35)
    _assert_exponent_ci(slopes["aligned"], 0.5, tolerance=0.2)

    # Attenuating the diagnostic gain lr by sqrt(width) changes the predicted exponent.
    attenuated = [_cross_entropy_draw(seed, train_steps=3, gain_lr_power=-0.5)
                  for seed in range(4)]
    attenuated_slopes = np.array([draw[0]["linearization"] for draw in attenuated])
    with pytest.raises(AssertionError):
        _assert_exponent_ci(attenuated_slopes, 0.0, tolerance=0.4)


@pytest.mark.slow
def test_gain_cotangent_premise_for_both_readout_initializations_and_training():
    configurations = [
        _gain_premise_draw(seed, readout_power, train_steps)
        for readout_power in (0.0, 0.5)
        for train_steps in (0, 3)
        for seed in range(4)
    ]
    for measurements in configurations:
        flips = np.array([row["flips"] for row in measurements])
        alignments = np.array([row["alignment"] for row in measurements])
        cutoffs = np.array([row["null_cutoff"] for row in measurements])
        gaussian_flip_null = np.arccos(1 / np.sqrt(1 + 0.1 ** 2)) / np.pi
        assert np.max(np.abs(flips - gaussian_flip_null)) < 0.06
        assert np.all(alignments > cutoffs)
        assert alignments.min() > 0.35
        rate_flips = np.array([row["rate_flips"] for row in measurements])
        assert -0.6 < _slope((64, 128, 256, 512), rate_flips) < -0.1

        # The same detector rejects a dense concentrated cotangent constructed at each
        # operating point, rather than merely accepting the measured samples.
        broken_flips = np.array([row["broken_flips"] for row in measurements])
        broken_alignments = np.array([row["broken_alignment"] for row in measurements])
        assert broken_flips.min() > 0.25
        assert np.all(broken_alignments < cutoffs)
        transition = np.array([row["transition_flips"] for row in measurements])
        assert np.max(np.abs(transition[:, 0] - gaussian_flip_null)) < 0.06
        assert np.min(np.abs(transition[:, 1] - gaussian_flip_null)) > 0.06
