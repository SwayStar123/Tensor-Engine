"""Small pre-norm decoder (README quickstart) set up by the engine at each width; base constants anchored at width 16."""
import warnings

import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, CROSS_ENTROPY, EngineOptimizer, derive_for, factor_branches, parameterize, trace, validate

VOCAB, SEQ, DEPTH, REFERENCE = 32, 16, 2, {"width": 16}


class Block(nn.Module):
    def __init__(self, width, heads=2):
        super().__init__()
        self.heads = heads
        self.attn_norm, self.mlp_norm = nn.RMSNorm(width), nn.RMSNorm(width)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width, bias=False) for _ in range(4))
        self.up, self.down = nn.Linear(width, 4 * width, bias=False), nn.Linear(4 * width, width, bias=False)

    def forward(self, x):
        batch, seq, _ = x.shape
        z = self.attn_norm(x)
        q, k, v = (proj(z).view(batch, seq, self.heads, -1).transpose(1, 2) for proj in (self.q, self.k, self.v))
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(x.shape))
        return x + self.down(F.gelu(self.up(self.mlp_norm(x))))


class Decoder(nn.Module):
    def __init__(self, width, vocab=VOCAB):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(DEPTH))
        self.norm, self.head = nn.RMSNorm(width), nn.Linear(width, vocab, bias=False)

    def forward(self, ids):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


class Setup:
    """Trace and derive once; build engine-parameterised (model, optimizer) pairs at any width."""

    def __init__(self):
        tokens = torch.randint(0, VOCAB, (8, SEQ), generator=torch.Generator().manual_seed(0))
        self.example = lambda model: (tokens,)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.traced = trace(Decoder, self.example, None, {"ids": "BT"}, axes={"width": (16, 32)},
                                objective=CROSS_ENTROPY)
            self.derivation = derive_for(self.traced.graph, ADAM)
            self.rules = parameterize(self.derivation, ADAM)
        self.warnings = sorted({f"{w.category.__name__}: {str(w.message)[:200]}" for w in caught})
        self.base = self._read(None)
        self._held = {}

    def _read(self, at):
        return validate.UserModule(Decoder, self.example, self.traced, self.derivation, self.rules, scale=at,
                                   inputs_are_data=True)

    def held(self, width):
        if width not in self._held:
            readings = validate.premise_readings(self._read({"width": width}), self.base).values()
            self._held[width] = frozenset().union(*(reading.held for reading in readings))
        return self._held[width]

    def build(self, width, seed, base_lr, betas=(0.9, 0.99), base_eps=1e-8):
        scale, confirmed = {"width": width}, self.held(width)
        torch.manual_seed(seed)
        model = Decoder(width)
        self.traced.apply_multipliers(model, self.rules, scale, factors=self.derivation.factors,
                                      branches=factor_branches(self.derivation), confirmed=confirmed)
        self.traced.init_(model, self.rules, scale, confirmed=confirmed)
        groups = self.traced.param_groups(model, self.rules, scale, base_lr=base_lr, base_eps=base_eps,
                                          base_betas=betas, optimizer=ADAM, reference=REFERENCE,
                                          confirmed=confirmed, reference_confirmed=self.held(REFERENCE["width"]))
        return model, EngineOptimizer(groups)
