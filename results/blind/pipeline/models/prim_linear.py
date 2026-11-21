"""Two small next-token models isolating a linear layer. Each embeds 256 token ids into width n (`tok`), applies a hidden
width-n layer `a`, the layer under study, a hidden width-n layer `b`, and an untied output layer `out` to 256 logits.
ProbeLinear: `a` without bias, `b` with bias (the layers themselves are the subject). ProbeGrouped: between `a` and `b`
a block-diagonal map of four independent (n/4 x n/4) blocks, written as a kernel-1 grouped 1-D convolution over the
channels."""
import torch.nn as nn

VOCAB = 256
GROUPS = 4                # blocks of the grouped map (fixed)


class ProbeLinear(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)                                   # [t1]
        h = self.a(x)                                       # [t2]
        y = self.b(h)                                       # [t3]
        return self.out(y)


class ProbeGrouped(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.mid = nn.Conv1d(width, width, 1, groups=GROUPS, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        B, T, n = h.shape
        g = self.mid(h.reshape(B * T, n, 1)).view(B, T, n)  # [t2]
        return self.out(self.b(g))                          # b's output: [t3]
