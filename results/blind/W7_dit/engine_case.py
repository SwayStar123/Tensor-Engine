"""W7 case `dit`: DiT with adaLN-Zero (model.py), AdamW (ADAM), along head_dim (per-head size h, heads fixed), depth
and heads (head count H at fixed h); the model width is n = H h. (Traced along (width, heads) with h = n / H, the
derivation crashes: repro_heads_width_scores.py, author_notes.md; (h, H) are the same family in other coordinates.)"""
import torch

from model import BATCH, Model, training_batch
from tensor_engine import ADAM, derive_for, parameterize, trace

AXES = {"head_dim": (16, 32), "depth": (1, 2), "heads": (2, 4)}
LAYOUTS = {"x": "BCHW", "t": "B", "y": "B"}
OPT = ADAM


def build(head_dim, depth, heads):
    return Model(width=head_dim * heads, depth=depth, heads=heads)


def example(_model):
    torch.manual_seed(0)
    return training_batch(BATCH)[0]


def freeze():
    traced = trace(build, example, None, LAYOUTS, axes=AXES)
    derivation = derive_for(traced.graph, OPT)
    rules = parameterize(derivation, OPT)
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=OPT,
                model=build(**{axis: values[0] for axis, values in AXES.items()}))
