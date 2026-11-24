import torch

from model import BATCH, CHANNELS, IMAGE, STEPS, Model
from tensor_engine import ADAFACTOR, derive_for, parameterize, trace

OPT = ADAFACTOR
AXES = {"width": (32, 64), "depth": (1, 2)}


def freeze():
    traced = trace(lambda width, depth: Model(width=width, depth=depth),
                   lambda model: (torch.randn(BATCH, CHANNELS, IMAGE, IMAGE), torch.randint(0, STEPS, (BATCH,))),
                   None, {"x": "BCHW", "timesteps": "B"}, axes=AXES)
    derivation = derive_for(traced.graph, OPT)
    rules = parameterize(derivation, OPT)
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=OPT, model=Model(width=32, depth=1))
