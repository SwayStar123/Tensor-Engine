"""Freeze the engine's answer for the Gemma-2-style soft-capped LM (`P420_pipeline/freeze.py`)."""
import torch

from model import BATCH, SEQ, VOCAB, Model
from tensor_engine import ADAM, derive_for, parameterize, trace

AXES = {"width": (32, 64), "depth": (1, 2)}
FREE = {"lm_head": ("width", "depth")}


def example(_model):
    return (torch.randint(0, VOCAB, (BATCH, SEQ)),)


def freeze():
    traced = trace(lambda width, depth: Model(width=width, depth=depth), example, None, {"tokens": "BT"},
                   free=FREE, axes=AXES)
    derivation = derive_for(traced.graph, ADAM)
    return dict(traced=traced, derivation=derivation, rules=parameterize(derivation, ADAM), optimizer=ADAM,
                model=Model(width=AXES["width"][0], depth=AXES["depth"][0]))
