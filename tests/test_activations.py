import pytest

from tensor_engine.activations import ACTIVATIONS, SCALE_CLASSES, Activation


def test_an_unknown_scale_class_is_rejected():
    relu = ACTIVATIONS["relu"]
    assert relu.scale in SCALE_CLASSES
    with pytest.raises(ValueError, match="not one of"):
        Activation("homogenous", relu.torch, relu.numpy, lipschitz=relu.lipschitz, magnitude=relu.magnitude)
