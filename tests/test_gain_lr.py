"""A norm gain's first Adam step in a square-linear/readout graph."""
import functools
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.assumptions import Propagation
from tensor_engine.graph import total_size
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tests.slope_null import (FINDING, Mean, alone, deviation, expected_miss, fresh, log_slope, misses, predicted,
                              shifted)

WIDTHS = (64, 128, 256, 512)
EXPLOSION = Fraction(1, 2)      # width exponent of the growing readout component `_draw` adds orthogonally


def _graph():
    graph = Graph()
    hidden, out = graph.dim("hidden", width=1), graph.dim("out")
    x = graph.input("x", hidden)
    z = graph.linear(graph.norm(x, "gain"), hidden, "square")
    graph.loss(graph.linear(z, out, "readout"))
    return graph, z.name


def _exponents(lr=Mono()) -> dict[str, float]:
    """{measured quantity: its width exponent the engine derives for one step of the gain alone, its lr exponent moved
    by ``lr``}; a ``null_`` quantity's for a step whose signs are independent of the gradient: no part of the change
    built through the readout's transpose (`Propagation` with nothing built)."""
    graph, z = _graph()
    d = derive_for(graph, ADAM)
    gain, logits = (next(op.output.name for op in graph.ops if op.param is not None and op.param.name == name)
                    for name in ("gain", "readout"))
    scales = {**alone(d, "gain"), **shifted(d, "gain", lr)}
    step, null = predicted(d, scales), predicted(d, scales, propagation=Propagation(default=None))

    def norm(tensor):           # the width exponent of a vector's norm over a tensor's entries of RMS 1
        return float(total_size(graph.tensors[tensor].dims).get("width")) / 2
    unit = float(d.grad[z].get("width")) + norm(z)          # the norm of the cotangent at z
    change, null_change, init = step["delta", logits], null["delta", logits], step["forward", logits]
    # p - uniform is the softmax's linear response to the init logits (delta_norm); the gradient at the gain moves by
    # that relative amount (perturbation_norm, over the gain's entries), and a coordinate's sign flips with that chance
    # for a smooth law at zero (flips)
    return {"rms": step["delta", z], "orthogonal": step["delta", z], "aligned": change - unit, "linearization": change,
            "logit_norm": change, "logits": change, "loss": change, "null_aligned": null_change - unit,
            "null_linearization": null_change, "delta_norm": init,
            "perturbation_norm": init + float(d.grad[gain].get("width")) + norm(gain), "flips": init}


def _draw(seed, widths=WIDTHS, orthogonal_scale=1.0):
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
        groups = param_groups(model, 1.0, 1e-12 / widths[0], optimizer=ADAM, base_betas=(0.9, 0.99))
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
        exploding_dlogit = dlogit + 10 * ratio ** float(EXPLOSION) * dlogit.norm() * direction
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

    slopes = {name: log_slope(widths, samples) for name, samples in values.items()}
    return slopes, float(np.sqrt(np.mean(np.square(orthogonal_ratios))))


def _assert_orthogonal_amplitude(ratio):
    assert 0.45 < ratio < 1.55


DRAWS, TRAINED_DRAWS = 96, 40
# recorded offsets (regression tripwires, not tests of the exponent), measured on held-out draws DRAWS .. 2 DRAWS - 1
# and TRAINED_DRAWS .. 2 TRAINED_DRAWS - 1 (`FINDING`)
LOGIT_NORM = -0.023
TRAINED_OFFSETS = {"orthogonal": -0.034, "aligned": 0.043}
# at the band's edge: the held-out draws put it beyond the band (+0.042, band 0.041), the gated ones within: gated apart
TRAINED_EDGE = {"logits": 0.042}


def _assert_conforms(slopes, names, expected, offsets=None):
    """Each quantity's slope over the draws at the engine's exponent (`slope_null.misses`; ``offsets``: recorded
    finite-width offsets beyond the band, `FINDING`)."""
    deviations = [deviation(name, offset, FINDING) for name, offset in (offsets or {}).items()]
    assert not misses({name: Mean.of(slopes[name]) for name in names}, expected, deviations)


def _pooled(draws, name, size):
    """Width slopes of ``name``'s RMS pooled over consecutive groups of ``size`` draws, one per group: a single draw
    can have no sign flip at a width, so no remainder (a log of zero)."""
    values = np.asarray([draw[1][name] for draw in draws])
    return [log_slope(WIDTHS, np.sqrt(np.mean(values[k:k + size] ** 2, axis=0)))
            for k in range(0, len(values), size)]


REMAINDERS = {"hidden_remainder": "orthogonal", "logit_remainder": "logits", "linearization_remainder": "linearization"}


def _remainders_vanish(draws, size, expected):
    """Each remainder's pooled slope below the first-order term's exponent, outside its calibrated band. One-sided, with
    no power check: the engine derives no exponent for a remainder (open, findings 2026-11-06 'Measured slopes sit
    off...')."""
    means = {name: Mean.of(_pooled(draws, name, size)) for name in REMAINDERS}
    return all(m.value < expected[REMAINDERS[name]] and not m.within(expected[REMAINDERS[name]])
               for name, m in means.items())


def _first_gain_step(model, gain, gradient, base_lr, base_eps):
    groups = param_groups(model, base_lr, base_eps, optimizer=ADAM, base_betas=(0.9, 0.99))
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
        groups = param_groups(model, 0.03, 1e-12 / widths[0], optimizer=ADAM, base_betas=(0.9, 0.99))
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
    slopes = {name: log_slope(widths, samples) for name, samples in values.items()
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
    """Every measured slope at the engine's exponent (the null's: signs independent of the gradient), and the aligned
    and null readings told apart; the explosion orthogonal to the objective is seen in the logits' norm."""
    draws = [_draw(seed) for seed in range(DRAWS)]
    slopes = {name: np.array([row[0][name] for row in draws]) for name in draws[0][0]}
    expected = _exponents()
    _assert_conforms(slopes, ("rms", "orthogonal", "aligned", "linearization", "logit_norm", "null_aligned",
                              "null_linearization"), expected, {"logit_norm": LOGIT_NORM})
    for name in ("aligned", "linearization"):
        null = expected[f"null_{name}"]
        assert Mean.of(slopes[name]).rejects(null, at=expected[name]), name
        assert Mean.of(slopes[f"null_{name}"]).rejects(expected[name], at=null), name
    exploding = expected["logit_norm"] + float(EXPLOSION)
    assert Mean.of(slopes["exploding_logit_norm"]).rejects(expected["logit_norm"], at=exploding)

    ratio = float(np.sqrt(np.mean(np.square([row[1] for row in draws]))))
    _assert_orthogonal_amplitude(ratio)
    # Negative control: slope-only checks cannot notice this attenuation, but the amplitude check must.
    attenuated = [_draw(seed, orthogonal_scale=1e-12)[1] for seed in range(4)]
    with pytest.raises(AssertionError):
        _assert_orthogonal_amplitude(float(np.sqrt(np.mean(np.square(attenuated)))))


ATTENUATION = Fraction(-1, 2)       # the gain lr's width exponent in the negative control


def _assert_attenuation_detected(train_steps):
    """Attenuating the diagnostic gain lr by width^ATTENUATION moves the linearization to the engine's exponent for it,
    away from the shipped one: the param-group coefficient and the optimizer step themselves change."""
    shipped, moved = (_exponents(lr)["linearization"] for lr in (Mono(), Mono.of(width=ATTENUATION)))
    def attenuated_draw(seed):
        return _cross_entropy_draw(seed, train_steps=train_steps, gain_lr_power=float(ATTENUATION))[0]["linearization"]
    attenuated = fresh(attenuated_draw, shipped, moved, pilot=32)
    assert not misses({"linearization": attenuated}, {"linearization": moved})
    assert attenuated.rejects(shipped, at=moved), attenuated


@pytest.mark.slow
def test_cross_entropy_gain_step_survives_initialized_logit_dependence():
    """Draws pooled three at a time for the sign-flip diagnostics (`_pooled`): 16 sets keep their band within the
    allowance."""
    draws = [_cross_entropy_draw(seed) for seed in range(48)]
    slopes = {name: np.array([draw[0][name] for draw in draws]) for name in draws[0][0]}
    expected = _exponents()
    _assert_conforms(slopes, ("logits", "orthogonal", "linearization", "loss", "aligned", "delta_norm",
                              "perturbation_norm"), expected)
    assert Mean.of(slopes["aligned"]).rejects(expected["null_aligned"], at=expected["aligned"])
    flips = {name: Mean.of(_pooled(draws, name, 3)) for name in ("coupled_flips", "independent_flips")}
    assert not misses(flips, dict.fromkeys(flips, expected["flips"]))
    assert _remainders_vanish(draws, 3, expected)

    # Mutate each remainder independently, keeping its noise: every draw rescaled so the pooled mean slope sits at the
    # first-order term's exponent; the check must then fail.
    for name, first in REMAINDERS.items():
        shift = expected[first] - Mean.of(_pooled(draws, name, 3)).value
        mutated = [(draw_slopes, {**diagnostics, name: np.asarray(diagnostics[name]) * np.asarray(WIDTHS) ** shift})
                   for draw_slopes, diagnostics in draws]
        assert not _remainders_vanish(mutated, 3, expected), name
    _assert_attenuation_detected(0)


@functools.cache
def _trained_slopes(first=0):
    """{quantity: slopes of TRAINED_DRAWS draws from ``first``} after three shipped-path steps."""
    results = [_cross_entropy_draw(seed, train_steps=3) for seed in range(first, first + TRAINED_DRAWS)]
    return {name: np.array([result[0][name] for result in results]) for name in results[0][0]}


@pytest.mark.slow
def test_cross_entropy_gain_step_after_shipped_path_training():
    """Finite-width evidence after three shipped-path steps; `TRAINED_EDGE` apart."""
    names = [name for name in ("logits", "orthogonal", "linearization", "aligned") if name not in TRAINED_EDGE]
    _assert_conforms(_trained_slopes(), names, _exponents(), TRAINED_OFFSETS)
    _assert_attenuation_detected(3)


@pytest.mark.slow
def test_cross_entropy_gain_step_after_training_at_the_band_edge():
    """`TRAINED_EDGE`'s slopes: a strict expected miss of their recorded offsets (`expected_miss`)."""
    measured = {name: Mean.of(_trained_slopes()[name]) for name in TRAINED_EDGE}
    deviations = [deviation(name, offset, FINDING) for name, offset in TRAINED_EDGE.items()]
    expected_miss(misses(measured, _exponents(), deviations), f"offset at the band's edge ({FINDING})")
