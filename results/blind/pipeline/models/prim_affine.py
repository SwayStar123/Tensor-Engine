"""Three small next-token models isolating an elementwise affine map. Each embeds 256 token ids into width n (`tok`),
applies a hidden width-n layer `a`, the map under study, a hidden width-n layer `b`, and an untied output layer `out` to
256 logits. ProbeGain: a learned per-channel gain (init 1). ProbeScale: a fixed multiplier (256 / n)^(1/2) after a ReLU
(equal to 1 at n = 256). ProbeOffset: a fixed constant 1 added to every entry."""
import torch
import torch.nn as nn

VOCAB = 256


class ProbeGain(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.gain = nn.Parameter(torch.ones(width))
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        g = h * self.gain                                   # [t2]
        return self.out(self.b(g))


class ProbeScale(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.scale = (256 / width) ** 0.5                   # a fixed number, not a parameter
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = torch.relu(self.a(self.tok(idx)))               # [t1]
        s = h * self.scale                                  # [t2]
        return self.out(self.b(s))


class ProbeOffset(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        o = h + 1.0                                         # [t2]
        return self.out(self.b(o))
