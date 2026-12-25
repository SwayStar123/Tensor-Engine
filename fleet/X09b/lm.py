"""F200-X09b task 1: X09's small LM (embedding, one pre-norm MLP block, final norm, untied bias-free readout) and its
engine setup through the shipped path (trace -> derive_for(ADAM) -> parameterize -> init_ -> param_groups)."""
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, CROSS_ENTROPY, derive_for, parameterize, trace

REFERENCE = {"width": 64, "vocab": 16}     # the build the base constants and both inits are anchored at


class LM(nn.Module):
    def __init__(self, width, vocab):
        super().__init__()
        self.emb, self.n1 = nn.Embedding(vocab, width), nn.LayerNorm(width)
        self.fc1, self.fc2 = nn.Linear(width, width), nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.lm = nn.Linear(width, vocab, bias=False)

    def features(self, tokens):
        x = self.emb(tokens)
        return self.norm(x + self.fc2(F.gelu(self.fc1(self.n1(x)))))

    def forward(self, tokens):
        return self.lm(self.features(tokens))


def engine():
    """The traced LM and its Adam rules along width and vocab."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traced = trace(LM, lambda m: (torch.randint(0, m.emb.num_embeddings, (8, 8)),), None, {"tokens": "BT"},
                       axes={"width": (16, 32), "vocab": (16, 32)}, objective=CROSS_ENTROPY)
        derivation = derive_for(traced.graph, ADAM)
        return traced, derivation, parameterize(derivation, ADAM)
