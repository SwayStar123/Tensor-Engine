from fractions import Fraction

import torch

from tensor_engine import ADAM, TrainingScale, derive_for, parameterize, trace

from model import DATA_DIM, LATENT_DIM, VAE

AXES = {"width": (32, 64), "depth": (1, 2)}
BATCH = 8
STEPS = 1000
TRAINING = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))


def freeze():
    traced = trace(lambda width, depth: VAE(width=width, depth=depth),
                   lambda model: (torch.randn(BATCH, DATA_DIM), torch.randn(BATCH, LATENT_DIM)),
                   None, {"x": "BF", "noise": "BF"}, axes=AXES,
                   scale_bases={"batch": BATCH, "tokens": BATCH * STEPS})
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM, training=TRAINING)
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=ADAM,
                model=VAE(width=AXES["width"][0], depth=AXES["depth"][0]))
