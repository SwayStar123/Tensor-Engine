"""W7 case `dit_ademamix`: DiT with adaLN-Zero (model.py, heads fixed at 2), AdEMAMix (ADEMAMIX: alpha 5, slow EMA
1 - beta3 = (1 - beta1) / 1000, no warmup), width x depth, with batch and duration factors on the noise-dominated
iso-horizon family at the matched duration exponent gamma_D = -1/2."""
from fractions import Fraction

import torch

from model import BATCH, Model, training_batch
from tensor_engine import ADEMAMIX, TrainingScale, derive_for, parameterize, trace

AXES = {"width": (32, 64), "depth": (1, 2)}
LAYOUTS = {"x": "BCHW", "t": "B", "y": "B"}
STEPS = 100_000                                  # base run length (steps); tokens = images seen = BATCH * STEPS
OPT = ADEMAMIX
TRAINING = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))


def example(_model):
    torch.manual_seed(0)
    return training_batch(BATCH)[0]


def freeze():
    traced = trace(lambda width, depth: Model(width=width, depth=depth), example, None, LAYOUTS, axes=AXES,
                   scale_bases={"batch": BATCH, "tokens": BATCH * STEPS})
    derivation = derive_for(traced.graph, OPT)
    rules = parameterize(derivation, OPT, training=TRAINING)
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=OPT,
                model=Model(**{axis: values[0] for axis, values in AXES.items()}))
