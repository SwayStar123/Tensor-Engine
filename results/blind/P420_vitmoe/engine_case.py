import torch

from tensor_engine import ADAM, derive_for, parameterize, trace

from model import CHANNELS, IMAGE, Model

AXES = {"width": (32, 64), "depth": (1, 2), "experts": (4, 8)}


def freeze():
    traced = trace(lambda width, depth, experts: Model(width=width, depth=depth, experts=experts),
                   lambda model: (torch.randn(2, CHANNELS, IMAGE, IMAGE),), None, {"image": "BCHW"}, axes=AXES)
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=ADAM,
                model=Model(width=AXES["width"][0], depth=AXES["depth"][0], experts=AXES["experts"][0]))
