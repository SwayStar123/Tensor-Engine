"""Two small token models isolating a reduction over positions. Each embeds 256 token ids into width n (`tok`), applies
hidden layers, the pooling under study, a hidden width-n layer `b`, and an untied output layer `out` to 256 logits.
ProbePositionMean: the mean over the 16 positions, so the model gives one set of logits per sequence, shape (B, 256).
ProbePool: learned softmax pooling over blocks of 4 consecutive positions, per channel: block i outputs
sum_j softmax_j(z_j + P_j) v_j over its 4 positions j, with values v and logits z two hidden layers of the embedding and
P a learned (4 x n) positional bias (init 0), so the model gives logits for each of the 4 blocks, shape (B, 4, 256)."""
import torch
import torch.nn as nn

VOCAB = 256
RATIO = 4                 # positions pooled per block (fixed)


def pool(values, logits, ratio: int, bias):
    """Softmax pooling over blocks of ``ratio`` positions, per channel: values, logits (batch, T, d) ->
    (batch, T // ratio, d); ``bias`` (ratio, d) added to the logits."""
    B, T = values.shape[:2]
    blocks = T // ratio
    shape = (B, blocks, ratio) + tuple(values.shape[2:])
    v = values[:, :blocks * ratio].reshape(shape)
    z = logits[:, :blocks * ratio].reshape(shape) + bias
    return (torch.softmax(z, dim=2) * v).sum(dim=2)


class ProbePositionMean(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        h = self.a(self.tok(idx))                           # [t1]
        p = h.mean(dim=1)                                   # [t2]
        return self.out(self.b(p))


class ProbePool(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.v = nn.Linear(width, width, bias=False)
        self.z = nn.Linear(width, width, bias=False)
        self.pos_bias = nn.Parameter(torch.zeros(RATIO, width))
        self.b = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        v, z = self.v(x), self.z(x)                         # [t1] v, [t2] z
        p = pool(v, z, RATIO, bias=self.pos_bias)           # [t3]
        return self.out(self.b(p))
