"""Message passing over a FIXED edge list (a buffer) written with index_select, as PyG's MessagePassing gathers."""
import torch
import torch.nn as nn

from tensor_engine import ADAM, derive_for, trace

EDGES = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 2, 4, 1], [1, 2, 3, 4, 5, 0, 3, 5, 1, 4]])


class Net(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("edges", EDGES)
        self.enc = nn.Linear(4, width)
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        h = self.enc(x)
        return self.head(h + torch.zeros_like(h).index_add_(0, self.edges[1], h.index_select(0, self.edges[0])))


traced = trace(Net, lambda _m: (torch.randn(6, 4),), (32, 64), {"x": "TF"})
print(derive_for(traced.graph, ADAM))
