"""A probe or measurement never returns NaN or infinity unannounced: each refuses with `UnsupportedMeasurementError`
naming the quantity. Documented answers stay: `gradient_noise_scale`'s infinite ratio at a non-positive signal and its
NaN variances (fewer than three microbatches, or no positive signal), and `effective_positions`' infinity at zero
coherence."""
import math

import pytest
import torch
from torch import nn

from tensor_engine import probes, validate
from tensor_engine.calculus import ADAM
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.model_zoo.models import dropout_mlp
from tests.test_dropout import single_dropout
from tests.test_validate_dropout import BASE


def test_a_non_finite_microbatch_gradient_has_no_noise_scale():
    model = nn.Linear(3, 1)
    gradients = [{p: torch.randn_like(p) for p in model.parameters()} for _ in range(3)]
    gradients[1][model.weight][0, 0] = math.nan
    with pytest.raises(UnsupportedMeasurementError, match="noise-scale signal and noise is non-finite"):
        probes.gradient_noise_scale(model, gradients)


def test_documented_infinite_answers_stay():
    model = nn.Linear(3, 1)
    gradients = [{p: torch.ones_like(p) * s for p in model.parameters()} for s in (1.0, -1.0)]
    assert probes.gradient_noise_scale(model, gradients)["overall"].noise_scale == math.inf
    assert probes.effective_positions([torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 1.0])]) == math.inf


def test_attention_effective_keys_of_a_row_with_no_mass_is_refused():
    probabilities = torch.full((1, 2, 3, 4), 0.25)
    probabilities[0, 0, 1] = 0.0
    with pytest.raises(UnsupportedMeasurementError, match="no probability mass"):
        probes.attention_effective_keys(probabilities)
    probabilities[0, 0, 1] = math.nan
    with pytest.raises(UnsupportedMeasurementError, match="sum of squares is non-finite"):
        probes.attention_effective_keys(probabilities)


def test_the_participation_ratio_of_zero_energy_is_refused():
    with pytest.raises(UnsupportedMeasurementError, match="participation ratio is undefined for zero energy"):
        probes.muon_effective_rank(torch.zeros(3, 4))
    with pytest.raises(UnsupportedMeasurementError, match="Muon gradient is non-finite"):
        probes.muon_effective_rank(torch.full((3, 4), math.nan))


def test_a_non_finite_rotated_energy_is_refused_not_dropped():
    gradient = torch.randn(4, 4)
    gradient[0, 0] = math.nan
    basis = torch.eye(4)
    with pytest.raises(UnsupportedMeasurementError, match="rotated energy is non-finite"):
        probes.soap_rotated_spread(gradient, basis, basis)


def test_a_position_correlation_without_gradient_energy_is_refused():
    with pytest.raises(UnsupportedMeasurementError, match="all-zero use gradients"):
        probes.position_correlation_beta([torch.zeros(5), torch.zeros(5)])
    with pytest.raises(UnsupportedMeasurementError, match="use gradient is non-finite"):
        probes.position_correlation_beta([torch.ones(5), torch.full((5,), math.nan)])


def test_a_forward_with_non_finite_values_has_no_noise_or_signal():
    x = torch.randn(8, 4, 7)
    x[0, 0, 0] = math.nan
    with pytest.raises(UnsupportedMeasurementError, match="drop's .* mean square measured nan"):
        validate.measure_noise_layers(single_dropout(0.2), {"x": x}, ["drop"])


def test_a_first_step_with_non_finite_values_is_refused(monkeypatch):
    def poison(self):
        for group in self.param_groups:
            for p in group["params"]:
                p.data.fill_(math.nan)
    monkeypatch.setattr(validate.EngineOptimizer, "step", poison)
    with pytest.raises(UnsupportedMeasurementError, match="first step's .* measured nan"):
        validate.measure_first_step(dropout_mlp(), ADAM, BASE, {}, batch=4, seq=4)


def test_a_key_masked_tensors_masked_entries_are_not_a_non_finite_reading():
    """`measure_noise_layers` over every tensor of a causal-window graph leaves the -inf scores out (as `_rms`)."""
    from tensor_engine import derive_for, parameterize
    from tensor_engine.model_zoo.models import parallel_block
    from tensor_engine.torch_model import GraphModel, Shape
    graph = parallel_block()
    d = derive_for(graph, ADAM)
    base = {"vocab": 32, "d_model": 16, "d_ff": 16, "heads": 2, "kv_heads": 1, "head_dim": 8}
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape(base, {"width": 1.0}, {}))
    tokens = torch.nn.functional.one_hot(torch.randint(0, 32, (2, 8)), 32).float()
    for pairs in validate.measure_noise_layers(model, {"tokens": tokens}, pairs=1).values():
        assert all(math.isfinite(v) for layer in pairs for v in layer)


def test_a_nan_loss_gradient_is_not_called_zero(monkeypatch):
    record = validate._record_pass

    def nan_gradient(*args, **kwargs):
        logits, rec, t_out = record(*args, **kwargs)
        rec[t_out.name][0].grad.fill_(math.nan)
        return logits, rec, t_out
    monkeypatch.setattr(validate, "_record_pass", nan_gradient)
    with pytest.raises(UnsupportedMeasurementError, match="loss gradient's norm measured nan"):
        validate.measure_first_step(dropout_mlp(), ADAM, BASE, {}, batch=4, seq=4, groups={"readout": ["W_out"]})


def test_a_non_finite_rms_along_an_axis_is_a_typed_refusal(monkeypatch):
    """`validate.conformance` reads each quantity's RMS across the ratios: a NaN one refuses, not as a ValueError."""
    from tensor_engine.model_zoo.models import mlp
    monkeypatch.setattr(validate, "_rms", lambda *args, **kwargs: math.nan)
    with pytest.raises(UnsupportedMeasurementError, match="non-finite or negative RMS"):
        validate.conformance(mlp(), ADAM.with_base(eps=validate.BASE_EPS), "width", ratios=(1, 2),
                             base={"in": 8, "hidden": 8, "out": 8}, seeds=1, batch=2, seq=2)


def test_a_non_finite_effective_positions_argument_is_a_typed_refusal():
    update, values = torch.ones(1, 2), torch.ones(2)
    with pytest.raises(UnsupportedMeasurementError, match="effective positions is NaN"):
        probes.tested_use_noncancellation(update, values, math.nan)
    probes.tested_use_noncancellation(update, values, math.inf)      # infinite: zero response, documented


def test_non_finite_spectral_features_are_refused(monkeypatch):
    from tensor_engine.model_zoo.models import mlp
    record = validate._backward_pass

    def poisoned(*args, **kwargs):
        out = record(*args, **kwargs)
        for values in out[3].values():
            for x in values:
                x.data.fill_(math.nan)
        return out
    monkeypatch.setattr(validate, "_backward_pass", poisoned)
    with pytest.raises(UnsupportedMeasurementError, match="spectral probe's features are non-finite"):
        validate.measure_spectra(mlp(), ADAM, {"in": 8, "hidden": 8, "out": 8}, {"width": 1.0}, batch=64, seq=1)
