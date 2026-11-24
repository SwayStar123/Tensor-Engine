import torch

from model import BATCH, CHANNELS, IMAGE, Model
from tensor_engine import ADAM, derive_for, parameterize, trace

AXES = {"width": (32, 64), "depth": (1, 2), "experts": (4, 8)}


def build(width, depth, experts):
    return Model(width=width, depth=depth, experts=experts)


def example(_model):
    return (torch.randn(BATCH, CHANNELS, IMAGE, IMAGE),)


def freeze():
    traced = trace(build, example, None, {"image": "BCHW"}, axes=AXES)
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=ADAM,
                model=build(*(AXES[axis][0] for axis in ("width", "depth", "experts"))))
