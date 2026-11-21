"""Four small next-token models isolating an operation that combines or routes activations. Each embeds 256 token ids
into width n (`tok`), applies hidden layers, the operation under study, a hidden width-n layer `b`, and an untied output
layer `out` to 256 logits. ProbeConcat: two hidden layers of width n/2 concatenated along the channels. ProbeDropout:
inverted dropout (rate 0.1, training mode) between `a` and `b`. ProbeDetach: the hidden layer's output read by `b` and,
with its gradient stopped, by `c`. ProbeMix: a data-dependent weighted sum of 4 candidate vectors, with sigmoid
weights."""
import torch
import torch.nn as nn

VOCAB = 256
CANDIDATES = 4            # candidate vectors mixed by ProbeMix (fixed)
RATE = 0.1                # dropout rate (fixed)


def mix(weights, values):
    """Weighted sum over the weights' last dim: weights (..., n), values (..., n, *rest) -> (..., *rest)."""
    extra = values.dim() - weights.dim()
    w = weights.reshape(*weights.shape, *([1] * extra))
    return (w * values).sum(dim=weights.dim() - 1)


class ProbeConcat(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width // 2, bias=False)
        self.c = nn.Linear(width, width // 2, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        u, v = self.a(x), self.c(x)                         # [t1] (a's output), [t2] (c's output)
        j = torch.cat([u, v], dim=-1)                       # [t3]
        return self.out(self.b(j))


class ProbeDropout(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.drop = nn.Dropout(RATE)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        d = self.drop(h)                                    # [t2]
        return self.out(self.b(d))


class ProbeDetach(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.c = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        s = h.detach()                                      # [t2]
        y = self.b(h) + self.c(s)                           # [t3]
        return self.out(y)


class ProbeMix(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.v = nn.Linear(width, CANDIDATES * width, bias=False)
        self.g = nn.Linear(width, CANDIDATES, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx)
        values = self.v(x).view(B, T, CANDIDATES, -1)       # [t1]
        weights = torch.sigmoid(self.g(x))                  # [t2]
        m = mix(weights, values)                            # [t3]
        return self.out(self.b(m))
