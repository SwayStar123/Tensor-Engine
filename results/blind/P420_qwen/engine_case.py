"""P420 blind case `qwen`: Qwen3-style GQA + QK-norm decoder, AdamW, width (heads grow at fixed head dim) x depth."""
import torch

from tensor_engine import ADAM, derive_for, parameterize, trace

from model import SEQ, VOCAB, Model

AXES = {"width": (32, 64), "depth": (1, 2)}


def freeze():
    traced = trace(lambda width, depth: Model(width=width, depth=depth),
                   lambda model: (torch.randint(0, VOCAB, (2, SEQ)),), None, {"idx": "BT"}, axes=AXES)
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=ADAM, model=Model(width=32, depth=1))
