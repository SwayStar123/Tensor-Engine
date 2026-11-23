"""Engine hook for the t5 blind case: trace model.py, derive under ADAM, parameterize."""
import torch

from model import BATCH, SRC_LEN, TGT_LEN, VOCAB, Model
from tensor_engine import ADAM, derive_for, parameterize, trace

AXES = {"width": (32, 64), "depth": (1, 2)}
LAYOUTS = {"tokens": "BT", "decoder_tokens": "BT"}


def example(_model):
    return torch.randint(0, VOCAB, (BATCH, SRC_LEN)), torch.randint(0, VOCAB, (BATCH, TGT_LEN))


def freeze():
    traced = trace(Model, example, None, LAYOUTS, axes=AXES)
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=ADAM, model=Model(width=32, depth=1))
