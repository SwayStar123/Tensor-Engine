"""The checks read on one executed optimizer step from init (`ShippedModel.step`): `damping_above_roundoff`,
`normal_range` and `gradient_free_slice`. Each is exact (the executed roundoff, the format's range, a zero update), so
no null is sampled: they confirm on default models and refute exactly the planted sites; a step on a module's surrogate
loss, or of a parameter with no stored copy, is unmeasured."""
from dataclasses import replace

import torch

from tensor_engine import ADAM, MUON, SOAP, Sphere, derive_for, parameterize
from tensor_engine.calculus import DAMPING_ABOVE_ROUNDOFF, DAMPING_ABOVE_ROUNDOFF_BEYOND_SAMPLE
from tensor_engine.formats import BF16, E4M3
from tensor_engine.model_zoo.models import mlp
from tensor_engine.parts import GRADIENT_FREE_SLICE
from tensor_engine.precision.rounding import NORMAL_RANGE_BEYOND_SAMPLE, rounding_noise
from tensor_engine.sde import TrainingScale
from tensor_engine.premise_checks import _param_premises, damping_above_roundoff, gradient_free_slice, normal_range
from tensor_engine.validate import NO_COPY, ShippedModel, Stepping, UserModule
from tests.test_fused_slices import Attention, DetachedValue, derived, example

MLP = {"in": 16, "hidden": 64, "out": 8}
MATRICES = {"W_in", "W_h1", "W_out"}


def soap_mlp(**stepping) -> ShippedModel:
    return ShippedModel(derive_for(mlp(), SOAP), SOAP, MLP, stepping=Stepping(**stepping))


def adam_mlp(fmt, **stepping):
    """(the Adam MLP stored in ``fmt``, the rounding records the precision lint states on it)."""
    d = derive_for(mlp(), ADAM)
    return (ShippedModel(d, ADAM, MLP, stepping=Stepping(storage=fmt, **stepping)),
            rounding_noise(d, ADAM, TrainingScale(), fmt))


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


def test_damping_reads_the_attention_graph_and_not_the_module_surrogate_step():
    """The fused attention module returns logits: its step is on a surrogate loss, unmeasured at every stating matrix.
    The shipped graph steps on its cross-entropy and confirms in float64."""
    traced, d = derived(Attention, SOAP)
    stating = set(_param_premises(d, DAMPING_ABOVE_ROUNDOFF.check))
    module = damping_above_roundoff(UserModule(Attention, example, traced, d, parameterize(d, SOAP), optimizer=SOAP),
                                    dtype=torch.float64)
    assert not module.margins and set(module.unmeasured) == stating
    assert all("surrogate" in why for why in module.unmeasured.values())
    shipped = damping_above_roundoff(ShippedModel(d, SOAP), dtype=torch.float64)
    assert shipped.confirmed and set(shipped.margins) == stating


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
    reading = normal_range(model)
    assert reading.confirmed and set(reading.margins) == set(noise)


def test_normal_range_refutes_a_step_overflowing_e4m3():
    """Adam's first step is ~lr per entry: at lr 1e3 every stepped value exceeds e4m3's max 448."""
    reading = normal_range(adam_mlp(E4M3, base_lr=1e3)[0])
    assert set(reading.refuted) == set(adam_mlp(E4M3)[1])


def test_normal_range_reads_no_record_without_a_storage_format():
    reading = normal_range(ShippedModel(derive_for(mlp(), ADAM), ADAM, MLP))
    assert not reading.margins and not reading.unmeasured and not reading.confirmed


def test_gradient_free_slice_confirms_on_the_shipped_model_and_leaves_the_module_surrogate_unmeasured():
    for optimizer in (ADAM, MUON, SOAP):
        reading = gradient_free_slice(detached(optimizer, module=False))
        assert reading.confirmed and set(reading.margins) == {"qkv.weight"}, optimizer.name
        module = gradient_free_slice(detached(optimizer, module=True))
        assert not module.margins and "surrogate" in module.unmeasured["qkv.weight"], optimizer.name


def test_gradient_free_slice_sets_weight_decay_aside_and_refutes_a_whole_matrix_retraction():
    """Decoupled decay, which the statement leaves to its own rule, does not refute; a sphere of one radius per matrix
    rescales every row after the others' update, the detached value slice's too: it moves without a gradient."""
    assert gradient_free_slice(detached(ADAM, module=False, base_weight_decay=0.1)).confirmed
    assert gradient_free_slice(detached(Sphere(ADAM), module=False)).refuted == ("qkv.weight",)


def test_unmeasured_without_an_optimizer_or_a_base_build():
    traced, d = derived(lambda w: DetachedValue(w, "chunk"), ADAM)
    module = UserModule(lambda w: DetachedValue(w, "chunk"), example, traced, d, parameterize(d, ADAM))
    assert "no optimizer given" in module.step(["qkv.weight"], 0)["qkv.weight"]
    stored = normal_range(replace(module, stepping=Stepping(storage=BF16)))
    assert not stored.margins and "qkv.weight" in stored.unmeasured
    assert all(why.startswith("no optimizer given") for why in stored.unmeasured.values())
    unbuilt = damping_above_roundoff(ShippedModel(derive_for(mlp(), SOAP), SOAP))
    assert not unbuilt.confirmed and set(unbuilt.unmeasured) == MATRICES
    assert GRADIENT_FREE_SLICE in d.param_stated["qkv.weight"]


def test_a_parameter_with_no_stored_copy_is_unmeasured_not_confirmed(monkeypatch):
    """A site the step returns no copy of (zero at init, its op dropped) is read as nothing, not as holding."""
    model = adam_mlp(BF16)[0]
    monkeypatch.setattr(ShippedModel, "step", lambda self, params, seed, dtype=None: dict.fromkeys(params, []))
    for reading in (normal_range(model), gradient_free_slice(detached(ADAM, module=False)),
                    damping_above_roundoff(soap_mlp())):
        assert not reading.margins and reading.unmeasured and set(reading.unmeasured.values()) == {NO_COPY}
