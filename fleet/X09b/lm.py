"""F200-X09b task 1: X09's small LM (embedding, one pre-norm MLP block, final norm, untied bias-free readout) set up
through the shipped path per fixed vocab (trace along width -> derive_for(ADAM) -> init_ -> param_groups)."""
import functools
import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, CROSS_ENTROPY, EngineOptimizer, derive_for, factor_branches, parameterize, trace

REFERENCE, V0, BASE_LR, BASE_EPS, BETAS = {"width": 64}, 16, 3e-3, 1e-12, (0.9, 0.999)
CHANNELS = {"emb": ("emb.",), "hidden": ("n1.", "fc1.", "fc2."), "out": ("norm.",)}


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


@functools.cache
def engine(vocab):
    """The LM traced along width at this vocab, with its Adam derivation and rules."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traced = trace(lambda width: LM(width, vocab), lambda m: (torch.randint(0, vocab, (8, 8)),), (16, 32),
                       {"tokens": "BT"}, objective=CROSS_ENTROPY)
        derivation = derive_for(traced.graph, ADAM)
        return traced, derivation, parameterize(derivation, ADAM)


def build(width, vocab, init, seed, lr_multiplier=1.0):
    """Model and EngineOptimizer from the shipped setup; `engine` init scales the readout by (V / V0)^1/2 by hand
    (`init_` refuses the joint table's envelope at fixed width), `blind` leaves the width-only init (V^0)."""
    traced, derivation, rules = engine(vocab)
    torch.manual_seed(seed)
    model, scale = LM(width, vocab), {"width": width}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traced.apply_multipliers(model, rules, scale, factors=derivation.factors, branches=factor_branches(derivation))
        traced.init_(model, rules, scale)
        groups = traced.param_groups(model, rules, scale, base_lr=BASE_LR * lr_multiplier, base_eps=BASE_EPS,
                                     base_betas=BETAS, optimizer=ADAM, reference=REFERENCE)
    if init == "engine":
        with torch.no_grad():
            model.lm.weight.mul_(math.sqrt(vocab / V0))
    return model, EngineOptimizer(groups)
