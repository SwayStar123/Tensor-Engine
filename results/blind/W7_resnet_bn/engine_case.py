from fractions import Fraction

import torch

from tensor_engine import SGD, TrainingScale, derive_for, parameterize, trace

from model import CHANNELS, IMAGE, Model

AXES = {"width": (32, 64), "depth": (1, 2)}
BATCH = 4
BASES = {"batch": BATCH, "tokens": 4096}
TRAINING = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))


def freeze():
    traced = trace(lambda width, depth: Model(width=width, depth=depth),
                   lambda model: (torch.randn(BATCH, CHANNELS, IMAGE, IMAGE),), None, {"x": "BCHW"},
                   axes=AXES, scale_bases=BASES)
    derivation = derive_for(traced.graph, SGD)
    rules = parameterize(derivation, SGD, training=TRAINING)
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=SGD,
                model=Model(width=AXES["width"][0], depth=AXES["depth"][0]))
