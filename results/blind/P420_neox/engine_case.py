import torch

from model import SEQ_LEN, VOCAB, Model
from tensor_engine import ADAM, derive_for, parameterize, trace

AXES = {"width": (32, 64), "depth": (1, 2)}


def freeze():
    traced = trace(lambda width, depth: Model(width=width, depth=depth),
                   lambda m: (torch.randint(0, VOCAB, (2, SEQ_LEN)),), None, {"idx": "BT"}, axes=AXES)
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=ADAM,
                model=Model(width=AXES["width"][0], depth=AXES["depth"][0]))
