import pytest

from tensor_engine.activations import ACTIVATIONS, SCALE_CLASSES, Activation


def test_an_unknown_scale_class_is_rejected():
    relu = ACTIVATIONS["relu"]
    assert relu.scale in SCALE_CLASSES
    with pytest.raises(ValueError, match="not one of"):
        Activation("homogenous", relu.torch, relu.numpy, lipschitz=relu.lipschitz, magnitude=relu.magnitude)


def test_family_members_declare_the_executed_image_of_zero():
    import torch
    from tensor_engine.activations import key, resolve

    for name, a in ACTIVATIONS.items():
        p = a.parameter
        if p is None:
            continue
        for frac in (0.25, 0.75):
            fn = key(name, {p.option: p.low + frac * (p.high - p.low)})
            assert fn not in ACTIVATIONS and ACTIVATIONS.registered(fn)
            member = ACTIVATIONS[fn]
            y = resolve(member.torch)(torch.zeros((), dtype=torch.float64))
            assert member.zero_at_zero == (y.item() == 0) == (member.numpy(0.) == 0)


def test_family_eligibility_does_not_run_or_mask_a_broken_constructor(monkeypatch):
    from dataclasses import replace

    def broken(value):
        raise ValueError("broken member")

    name = "leaky_relu"
    a = ACTIVATIONS[name]
    monkeypatch.setitem(ACTIVATIONS, name, replace(a, parameter=replace(a.parameter, member=broken)))
    assert not any(ACTIVATIONS.registered(k) for k in ("missing", "relu@0.2", "leaky_relu@bad", "leaky_relu@2"))
    assert ACTIVATIONS.registered("leaky_relu@0.2")
    with pytest.raises(ValueError, match="broken member"):
        ACTIVATIONS["leaky_relu@0.2"]
