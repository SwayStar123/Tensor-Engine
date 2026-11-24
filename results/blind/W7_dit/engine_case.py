"""W7 case `dit`: DiT with adaLN-Zero (model.py), AdamW (ADAM), width x depth x heads (head dim = width / heads)."""
import torch

from model import BATCH, Model, training_batch
from tensor_engine import ADAM, derive_for, parameterize, trace

AXES = {"width": (32, 64), "depth": (1, 2), "heads": (2, 4)}
LAYOUTS = {"x": "BCHW", "t": "B", "y": "B"}
OPT = ADAM


def example(_model):
    torch.manual_seed(0)
    return training_batch(BATCH)[0]


def freeze():
    traced = trace(lambda width, depth, heads: Model(width=width, depth=depth, heads=heads), example, None, LAYOUTS,
                   axes=AXES)
    derivation = derive_for(traced.graph, OPT)
    rules = parameterize(derivation, OPT)
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=OPT,
                model=Model(**{axis: values[0] for axis, values in AXES.items()}))
