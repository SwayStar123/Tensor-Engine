import torch

from model import BATCH, SEQ, VOCAB, Model
from tensor_engine import ADAFACTOR, derive_for, parameterize, trace

OPT = ADAFACTOR


def freeze():
    traced = trace(lambda width, depth: Model(width=width, depth=depth),
                   lambda model: (torch.randint(0, VOCAB, (BATCH, SEQ)),), None, {"idx": "BT"},
                   axes={"width": (32, 64), "depth": (1, 2)})
    derivation = derive_for(traced.graph, OPT)
    rules = parameterize(derivation, OPT)
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=OPT, model=Model(width=32, depth=1))
