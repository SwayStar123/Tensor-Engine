from fractions import Fraction

import torch

from model import BATCH, SEQ, VOCAB, Model
from tensor_engine import derive_for, parameterize, trace
from tensor_engine.calculus import Chain, Rotated

# SOAP with a declared spread: (output side 3/4, input side 1/4), on the rank-one model it requires
OPT = Chain(Rotated(True, True, rank="one", spread=(Fraction(3, 4), Fraction(1, 4))), "soap")


def freeze():
    traced = trace(lambda width, depth: Model(width=width, depth=depth),
                   lambda model: (torch.randint(0, VOCAB, (BATCH, SEQ)),), None, {"idx": "BT"},
                   axes={"width": (32, 64), "depth": (1, 2)})
    derivation = derive_for(traced.graph, OPT)
    rules = parameterize(derivation, OPT)
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=OPT, model=Model(width=32, depth=1))
