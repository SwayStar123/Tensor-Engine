"""GCN and GAT built at (width, nodes): degree-normalised index_add aggregation, attention over neighbours."""
import torch
from torch import nn

D_IN, CLASSES, DEGREE, SCORE = 8, 4, 4, 2


def edges(nodes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A fixed DEGREE-regular circulant graph plus self loops (src, dst)."""
    i = torch.arange(nodes)
    hops = [0] + [h for k in range(1, DEGREE // 2 + 1) for h in (k, -k)]
    return torch.cat([(i + h) % nodes for h in hops]), i.repeat(len(hops))


class GCN(nn.Module):
    layout = "TF"

    def __init__(self, width: int, nodes: int = 32):
        super().__init__()
        self.nodes = nodes
        src, dst = edges(nodes)
        deg = torch.zeros(nodes).index_add_(0, dst, torch.ones(dst.numel()))
        self.register_buffer("src", src)
        self.register_buffer("dst", dst)
        self.register_buffer("norm", (deg[src] * deg[dst]).rsqrt().unsqueeze(-1))
        self.fc1 = nn.Linear(D_IN, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, CLASSES, bias=False)

    def aggregate(self, h):
        return torch.zeros_like(h).index_add_(0, self.dst, h[self.src] * self.norm)

    def forward(self, x):
        h = torch.relu(self.aggregate(self.fc1(x)))
        h = torch.relu(self.aggregate(self.fc2(h)))
        return self.aggregate(self.head(h))


class GAT(nn.Module):
    layout = "BTF"     # one graph as a batch of one: attention reads a batch and two position axes

    def __init__(self, width: int, nodes: int = 32):
        super().__init__()
        self.nodes = nodes
        i = torch.arange(nodes)       # a windowed graph (self + DEGREE predecessors): the engine reads no general adjacency
        self.register_buffer("mask", (i[None, :] <= i[:, None]) & (i[None, :] >= i[:, None] - DEGREE))
        self.fc1 = nn.Linear(D_IN, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.att_src = nn.Linear(width, SCORE, bias=False)
        self.att_dst = nn.Linear(width, SCORE, bias=False)
        self.head = nn.Linear(width, CLASSES, bias=False)

    def attend(self, z):
        """Softmax over each node's neighbours (the adjacency as a score mask), then the weighted neighbour sum."""
        # GAT's additive score d_i + s_j is not expressible in the engine; a rank-SCORE bilinear score keeps its width
        # structure (score vectors read from width to a fixed size)
        e = nn.functional.leaky_relu(self.att_dst(z) @ self.att_src(z).transpose(1, 2), 0.2)
        return torch.softmax(e.masked_fill(~self.mask, float("-inf")), dim=-1) @ z

    def forward(self, x):
        h = torch.relu(self.attend(self.fc1(x)))
        h = torch.relu(self.attend(self.fc2(h)))
        return self.head(h)
