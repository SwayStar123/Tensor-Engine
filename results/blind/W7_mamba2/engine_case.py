"""Mamba-2 blind case: model.py, AdamW (ADAM), width and depth."""
import torch

import model as M
from tensor_engine import ADAM, derive_for, parameterize, trace

AXES = {"width": (32, 64), "depth": (1, 2)}


def traced_model(cls=M.Model):
    return trace(cls, lambda m: (torch.randn(M.BATCH, M.SEQ, M.FEATURES),), None, {"x": "BTF"}, axes=AXES)


def freeze():
    traced = traced_model()
    derivation = derive_for(traced.graph, ADAM)
    return dict(traced=traced, derivation=derivation, rules=parameterize(derivation, ADAM), optimizer=ADAM,
                model=M.Model(width=AXES["width"][0], depth=AXES["depth"][0]))
