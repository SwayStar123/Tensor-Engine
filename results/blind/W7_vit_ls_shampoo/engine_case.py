import torch

from model import BATCH, CHANNELS, IMAGE, Model
from tensor_engine import SHAMPOO, derive_for, parameterize, trace

OPT = SHAMPOO
AXES = {"width": (32, 64), "depth": (1, 2)}


def freeze():
    traced = trace(lambda width, depth: Model(width=width, depth=depth),
                   lambda model: (torch.randn(BATCH, CHANNELS, IMAGE, IMAGE),), None, {"image": "BCHW"}, axes=AXES)
    derivation = derive_for(traced.graph, OPT)
    rules = parameterize(derivation, OPT)
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=OPT,
                model=Model(width=AXES["width"][0], depth=AXES["depth"][0]))
