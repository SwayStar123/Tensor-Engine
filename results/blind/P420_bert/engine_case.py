import torch

from model import BATCH, SEQ, TYPE_VOCAB, VOCAB, Model
from tensor_engine import ADAM, derive_for, parameterize, trace

AXES = {"width": (32, 64), "depth": (1, 2)}


def example(_model):
    return torch.randint(0, VOCAB, (BATCH, SEQ)), torch.randint(0, TYPE_VOCAB, (BATCH, SEQ))


def freeze():
    traced = trace(Model, example, None, {"tokens": "BT", "token_types": "BT"}, axes=AXES)
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=ADAM, model=Model(width=32, depth=1))
