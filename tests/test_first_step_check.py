"""The checks read on one executed optimizer step from init (`ShippedModel.step`): `damping_above_roundoff`,
`normal_range` and `gradient_free_slice`. Each is exact (the executed roundoff, the format's range, a zero step), so no
null is sampled: they confirm on default models and refute exactly the planted sites."""
import torch

from tensor_engine import ADAM, MUON, SOAP, derive_for, parameterize
from tensor_engine.calculus import DAMPING_ABOVE_ROUNDOFF, DAMPING_ABOVE_ROUNDOFF_BEYOND_SAMPLE
from tensor_engine.formats import BF16, E4M3
from tensor_engine.model_zoo.models import mlp
from tensor_engine.parts import GRADIENT_FREE_SLICE
from tensor_engine.precision.rounding import NORMAL_RANGE_BEYOND_SAMPLE, rounding_noise
from tensor_engine.sde import TrainingScale
from tensor_engine.validate import (ShippedModel, Stepping, UserModule, _params_stating, damping_above_roundoff,
                                    gradient_free_slice, normal_range)
from tests.test_fused_slices import Attention, DetachedValue, derived, example

MLP = {"in": 16, "hidden": 64, "out": 8}
MATRICES = {"W_in", "W_h1", "W_out"}


def soap_mlp(**stepping) -> ShippedModel:
    return ShippedModel(derive_for(mlp(), SOAP), SOAP, MLP, stepping=Stepping(**stepping))


def adam_mlp(fmt, **stepping):
    d = derive_for(mlp(), ADAM)
    return ShippedModel(d, ADAM, MLP, stepping=Stepping(**stepping)), rounding_noise(d, ADAM, TrainingScale(), fmt)


def detached(optimizer, module: bool, **stepping):
    build = lambda w: DetachedValue(w, "chunk")      # noqa: E731
    traced, d = derived(build, optimizer)
    if module:
        return UserModule(build, example, traced, d, parameterize(d, optimizer), optimizer=optimizer,
                          stepping=Stepping(**stepping))
    return ShippedModel(d, optimizer, stepping=Stepping(**stepping))


def test_the_split_states_the_remainder_beside_the_checked_part():
    d = derive_for(mlp(), SOAP)
    assert all({DAMPING_ABOVE_ROUNDOFF, DAMPING_ABOVE_ROUNDOFF_BEYOND_SAMPLE} <= set(d.param_stated[w]) for w in MATRICES)
    _, noise = adam_mlp(BF16)
    assert all(NORMAL_RANGE_BEYOND_SAMPLE in record.assumes for record in noise.values())


def test_damping_confirms_in_float64_and_reads_every_stating_matrix():
    reading = damping_above_roundoff(soap_mlp())
    assert reading.confirmed and set(reading.margins) == MATRICES


def test_damping_refutes_the_attention_output_whose_gradient_spans_more_decades_than_float64():
    """On the fused attention module at eps 1e-12, in float64: o's gradient's singular values span ~17 decades, so
    eigh's u ||L|| / gap roundoff off the diagonal (~1e-9) exceeds eps; the other matrices hold. In float32, as built,
    every one fails."""
    traced, d = derived(Attention, SOAP)
    module = UserModule(Attention, example, traced, d, parameterize(d, SOAP), optimizer=SOAP)
    reading = damping_above_roundoff(module, dtype=torch.float64)
    assert set(reading.margins) == set(_params_stating(d, DAMPING_ABOVE_ROUNDOFF)) and reading.refuted == ("o.weight",)
    assert set(damping_above_roundoff(module).refuted) == set(reading.margins)


def test_damping_refutes_float32_roundoff_above_a_small_eps_and_a_zero_eps():
    """In float32 the eigh roundoff left off the diagonal (~u ||G||, u = 2^-24) is far above eps = 1e-12; at eps = 0
    every nonzero roundoff entry is normalised to O(1)."""
    float32 = damping_above_roundoff(soap_mlp(base_eps=1e-12), dtype=torch.float32)
    assert set(float32.refuted) == MATRICES
    assert set(damping_above_roundoff(soap_mlp(base_eps=0.0)).refuted) == MATRICES


def test_damping_has_no_site_without_a_rotated_step():
    reading = damping_above_roundoff(adam_mlp(BF16)[0])
    assert not reading.margins and not reading.unmeasured and not reading.confirmed


def test_normal_range_confirms_in_bf16_on_every_trained_parameter():
    model, noise = adam_mlp(BF16)
    reading = normal_range(model, noise)
    assert reading.confirmed and set(reading.margins) == set(noise)


def test_normal_range_refutes_a_step_overflowing_e4m3():
    """Adam's first step is ~lr per entry: at lr 1e3 every stepped value exceeds e4m3's max 448."""
    reading = normal_range(*adam_mlp(E4M3, base_lr=1e3))
    assert set(reading.refuted) == set(adam_mlp(E4M3)[1])


def test_gradient_free_slice_confirms_on_module_and_shipped_model():
    for optimizer in (ADAM, MUON, SOAP):
        for module in (True, False):
            reading = gradient_free_slice(detached(optimizer, module))
            assert reading.confirmed and set(reading.margins) == {"qkv.weight"}, (optimizer.name, module)


def test_gradient_free_slice_refutes_weight_decay():
    """Decoupled decay shrinks every row, the detached value slice's too: it leaves its init."""
    for module in (True, False):
        assert gradient_free_slice(detached(ADAM, module, base_weight_decay=0.1)).refuted == ("qkv.weight",)


def test_unmeasured_without_an_optimizer_or_a_base_build():
    traced, d = derived(lambda w: DetachedValue(w, "chunk"), ADAM)
    module = UserModule(lambda w: DetachedValue(w, "chunk"), example, traced, d, parameterize(d, ADAM))
    reading = gradient_free_slice(module)
    assert not reading.confirmed and "no optimizer given" in reading.unmeasured["qkv.weight"]
    unbuilt = damping_above_roundoff(ShippedModel(derive_for(mlp(), SOAP), SOAP))
    assert not unbuilt.confirmed and set(unbuilt.unmeasured) == MATRICES
    assert GRADIENT_FREE_SLICE in d.param_stated["qkv.weight"]
