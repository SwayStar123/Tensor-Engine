"""F200-X09: the engine's rules for the five cases, through the public workflow (trace -> derive_for -> parameterize).
Run: python fleet/X09/engine_rules.py [case ...]"""
import sys
import traceback
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, CROSS_ENTROPY, MSE, derive_for, format_stated, format_table, parameterize, trace

V, T, B = 16, 8, 8


class LM(nn.Module):
    """Embedding, one pre-norm MLP block, final norm, head (tied or not)."""
    def __init__(self, width, vocab=V, tied=False):
        super().__init__()
        self.emb, self.n1 = nn.Embedding(vocab, width), nn.LayerNorm(width)
        self.fc1, self.fc2 = nn.Linear(width, width), nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.lm = nn.Linear(width, vocab, bias=False)
        if tied:
            self.lm.weight = self.emb.weight

    def forward(self, tokens):
        x = self.emb(tokens)
        return self.lm(self.norm(x + self.fc2(F.gelu(self.fc1(self.n1(x))))))


class LoRA(nn.Module):
    """A frozen MLP whose hidden matrix carries a LoRA adapter (alpha / rank) * B A, B zero."""
    def __init__(self, width, rank=4, alpha=4.0):
        super().__init__()
        self.inp, self.hid, self.out = nn.Linear(8, width), nn.Linear(width, width), nn.Linear(width, 2)
        for p in self.parameters():
            p.requires_grad_(False)
        self.A, self.B = nn.Linear(width, rank, bias=False), nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.B.weight)
        self.gamma = alpha / rank

    def forward(self, x):
        h = torch.tanh(self.inp(x))
        return self.out(torch.tanh(self.hid(h) + self.gamma * self.B(self.A(h))))


class InfoNCE(nn.Module):
    """Two towers, cosine similarities times a learned logit scale exp(t); returns the B x B logits."""
    def __init__(self, width):
        super().__init__()
        self.a1, self.a2 = nn.Linear(8, width), nn.Linear(width, width)
        self.b1, self.b2 = nn.Linear(8, width), nn.Linear(width, width)
        self.t = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, y):
        u = F.normalize(self.a2(torch.tanh(self.a1(x))), dim=-1)
        v = F.normalize(self.b2(torch.tanh(self.b1(y))), dim=-1)
        return self.t.exp() * (u @ v.T)


class Head(nn.Module):
    def __init__(self, width, out=4):
        super().__init__()
        self.fc1, self.fc2, self.head = nn.Linear(8, width), nn.Linear(width, width), nn.Linear(width, out)

    def forward(self, x):
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))


def tokens(model):
    return (torch.randint(0, model.emb.num_embeddings, (B, T)),)


def features(_model):
    return (torch.randn(B, 8),)


def pair(_model):
    return torch.randn(B, 8), torch.randn(B, 8)


W = (16, 32)
CASES = {
    "1_tied_free": lambda: trace(lambda w: LM(w, tied=True), tokens, W, {"tokens": "BT"}, free={"lm": ("width",)},
                                 objective=CROSS_ENTROPY),
    "1_tied_absorbed": lambda: trace(lambda w: LM(w, tied=True), tokens, W, {"tokens": "BT"},
                                     objective=CROSS_ENTROPY),
    "2_untied_width": lambda: trace(LM, tokens, W, {"tokens": "BT"}, objective=CROSS_ENTROPY),
    "2_untied_vocab": lambda: trace(LM, tokens, None, {"tokens": "BT"},
                                    axes={"width": W, "vocab": (16, 32)}, objective=CROSS_ENTROPY),
    "3_lora": lambda: trace(LoRA, features, None, {"x": "BF"}, axes={"width": W, "rank": (2, 4)},
                            pretrained=True, objective=MSE),
    "3_lora_fixed_gamma": lambda: trace(lambda width, rank: LoRA(width, rank, alpha=rank), features, None,
                                        {"x": "BF"}, axes={"width": W, "rank": (2, 4)}, pretrained=True,
                                        objective=MSE),
    "4_infonce": lambda: trace(InfoNCE, pair, W, {"x": "BF", "y": "BF"}, objective=CROSS_ENTROPY),
    "5_head_mse": lambda: trace(Head, features, W, {"x": "BF"}, objective=MSE),
    "5_head_ce": lambda: trace(Head, features, W, {"x": "BF"}, objective=CROSS_ENTROPY),
}


def main(names):
    for name in names or CASES:
        print(f"\n===== {name} =====")
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                traced = CASES[name]()
                derivation = derive_for(traced.graph, ADAM)
                rules = parameterize(derivation, ADAM)
            print(format_table(rules))
            print("factors:", derivation.factors)
            print(format_stated(derivation.stated))
            for w in {str(w.message)[:300] for w in caught}:
                print("WARNING:", w)
        except Exception:
            traceback.print_exc(limit=3)


if __name__ == "__main__":
    main(sys.argv[1:])
