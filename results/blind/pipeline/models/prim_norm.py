"""Four small next-token models isolating a normalisation or a fixed feature reduction. Each embeds 256 token ids into
width n (`tok`), applies a hidden width-n layer `a`, the operation under study, a hidden layer `b`, and an untied output
layer `out` to 256 logits. ProbeRMSNorm: RMSNorm over the n channels with a learned gain. ProbeLayerNorm: LayerNorm over
the n channels with a learned gain and bias. ProbeHeadNorm: the n channels split into n/32 heads of 32, each head
RMS-normalised over its 32 channels, with one learned 32-entry gain shared by every head. ProbeFeatureMean: the n
channels split into n/32 heads of 32 and averaged over the heads, leaving 32 channels (so `b` maps 32 -> n)."""
import torch.nn as nn

VOCAB = 256
HEAD = 32                 # channels per head (fixed)


class ProbeRMSNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.norm = nn.RMSNorm(width)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        z = self.norm(h)                                    # [t2]
        return self.out(self.b(z))


class ProbeLayerNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        z = self.norm(h)                                    # [t2]
        return self.out(self.b(z))


class ProbeHeadNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.heads = width // HEAD
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.norm = nn.RMSNorm(HEAD)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        h = self.a(self.tok(idx))                           # [t1]
        z = self.norm(h.view(B, T, self.heads, HEAD))       # [t2]
        return self.out(self.b(z.reshape(B, T, -1)))


class ProbeFeatureMean(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.heads = width // HEAD
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(HEAD, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        h = self.a(self.tok(idx))                           # [t1]
        m = h.view(B, T, self.heads, HEAD).mean(2)          # [t2]
        return self.out(self.b(m))                          # b's output: [t3]
