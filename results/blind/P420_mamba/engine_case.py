"""Mamba blind case: model.py (Mamba with A = -1 fixed and the depthwise conv as unfold windows; author_notes.md
says why), AdamW (ADAM), width and depth."""
import torch

import model as M
from tensor_engine import ADAM, derive_for, parameterize, trace

AXES = {"width": (32, 64), "depth": (1, 2)}


def freeze():
    traced = trace(M.Model, lambda m: (torch.randint(0, M.VOCAB, (M.BATCH, M.SEQ)),), None, {"tokens": "BT"},
                   axes=AXES)
    derivation = derive_for(traced.graph, ADAM)
    return dict(traced=traced, derivation=derivation, rules=parameterize(derivation, ADAM), optimizer=ADAM,
                model=M.Model(width=32, depth=1))
