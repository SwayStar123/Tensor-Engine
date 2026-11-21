"""Three small next-token models isolating a residual stream over a stack of L blocks. Each embeds 256 token ids into
width n (`tok`), runs L blocks, and applies an untied output layer `out` to 256 logits. Every block's branch is the
same two-layer ReLU MLP b(relu(a(h))) (a, b: n -> n); only how the branch reads and writes the stream differs.
ProbeResidual: a plain residual stream, x <- x + b(relu(a(x))). ProbeHyper: 4 parallel copies of the stream (all equal
to the embedding at the start); each block reads a sigmoid-weighted sum of the copies, mixes the copies by a
doubly-stochastic matrix (Sinkhorn normalisation of logits computed from the RMS-normalised copies) and writes its
branch into every copy with a sigmoid weight; a final sigmoid-weighted sum of the copies feeds `out`. ProbeDepthRead:
the stream is the list of what was written (the embedding, then each block's output); each block, and the output
layer, reads a softmax mixture over the list with a learned query (init 0) scoring each RMS-normalised entry."""
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 256
STREAMS = 4               # copies of the stream in ProbeHyper (fixed)
SINKHORN_ITERS, SINKHORN_EPS = 20, 1e-6
KEY_EPS = 1e-12           # the depth read's RMS normalisation


def mix(weights, values):
    """Weighted sum over the weights' last dim: weights (..., n), values (..., n, *rest) -> (..., *rest)."""
    extra = values.dim() - weights.dim()
    w = weights.reshape(*weights.shape, *([1] * extra))
    return (w * values).sum(dim=weights.dim() - 1)


def sinkhorn(logits):
    """Alternate row and column normalisations of square logits (..., n, n), ending on the columns."""
    x = logits.softmax(dim=-1) + SINKHORN_EPS
    x = x / (x.sum(dim=-2, keepdim=True) + SINKHORN_EPS)
    for _ in range(SINKHORN_ITERS - 1):
        x = x / (x.sum(dim=-1, keepdim=True) + SINKHORN_EPS)
        x = x / (x.sum(dim=-2, keepdim=True) + SINKHORN_EPS)
    return x


def hyper_residual(stream, mixing, write, branch):
    """out[..., k, :] = sum_j mixing[..., j, k] stream[..., j, :] + write[..., k] branch[..., :]: stream (B, T, n, d),
    mixing (B, T, n, n), write (B, T, n), branch (B, T, d)."""
    lead = mixing.dim() - 2
    extra = stream.dim() - lead - 1
    mixed = (mixing.reshape(*mixing.shape, *([1] * extra)) * stream.unsqueeze(lead + 1)).sum(lead)
    lead = write.dim() - 1
    return mixed + write.reshape(*write.shape, *([1] * (branch.dim() - lead))) * branch.unsqueeze(lead)


def depth_stack(x):
    """A list of entries holding x (batch, positions, features) as its first entry: (batch, positions, 1, features)."""
    return x.unsqueeze(2)


def depth_push(stack, entry):
    """Append ``entry`` (batch, positions, features) to ``stack`` (batch, positions, entries, features)."""
    return torch.cat([stack, entry.unsqueeze(2)], dim=2)


def depth_read(stack, query):
    """sum_s softmax_s(query . RMSNorm(v_s)) v_s over the entries v_s of ``stack``; ``query`` (features,)."""
    keys = stack * torch.rsqrt(stack.pow(2).mean((3,), keepdim=True) + KEY_EPS)
    logits = (keys * query).sum((3,))                                           # (batch, positions, entries)
    alpha = torch.softmax(logits, dim=2)
    return (alpha.reshape(*alpha.shape, 1) * stack).sum(2)


class MLP(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)

    def forward(self, h):
        return self.b(F.relu(self.a(h)))


class ResidualBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.mlp = MLP(width)

    def forward(self, x):
        return x + self.mlp(x)                              # [t2] (the stream after the block)


class ProbeResidual(nn.Module):
    def __init__(self, width: int, depth: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList([ResidualBlock(width) for _ in range(depth)])
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)                                   # [t1]
        for block in self.blocks:
            x = block(x)
        return self.out(x)


class HyperBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.flat = STREAMS * width
        self.read = nn.Linear(self.flat, STREAMS, bias=False)
        self.write = nn.Linear(self.flat, STREAMS, bias=False)
        self.mixing = nn.Linear(self.flat, STREAMS * STREAMS, bias=False)
        self.mlp = MLP(width)

    def forward(self, X):
        B, T = X.shape[:2]
        z = F.rms_norm(X.flatten(-2), (self.flat,))
        pre = torch.sigmoid(self.read(z))
        post = torch.sigmoid(self.write(z))                 # [t3]
        res = sinkhorn(self.mixing(z).view(B, T, STREAMS, STREAMS))     # [t2]
        branch = self.mlp(mix(pre, X))                      # [t4]
        return hyper_residual(X, res, post, branch)         # [t5] (the copies after the block)


class ProbeHyper(nn.Module):
    def __init__(self, width: int, depth: int):
        super().__init__()
        self.flat = STREAMS * width
        self.tok = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList([HyperBlock(width) for _ in range(depth)])
        self.collapse = nn.Linear(self.flat, STREAMS, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        X = self.tok(idx).unsqueeze(2).expand(-1, -1, STREAMS, -1)     # [t1] (B, T, 4, n)
        for block in self.blocks:
            X = block(X)
        weights = torch.sigmoid(self.collapse(F.rms_norm(X.flatten(-2), (self.flat,))))
        return self.out(mix(weights, X))


class DepthBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(width))
        self.mlp = MLP(width)

    def forward(self, stack):
        h = depth_read(stack, self.query)                   # [t2]
        return depth_push(stack, self.mlp(h))               # the block's output (pushed): [t3]


class ProbeDepthRead(nn.Module):
    def __init__(self, width: int, depth: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList([DepthBlock(width) for _ in range(depth)])
        self.query = nn.Parameter(torch.zeros(width))
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        stack = depth_stack(self.tok(idx))                  # [t1]
        for block in self.blocks:
            stack = block(stack)
        return self.out(depth_read(stack, self.query))      # the final read: [t4]
