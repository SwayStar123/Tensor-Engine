"""PyG-style message passing: the edge list (senders, receivers) is an input of the step (each batch has its own
graphs); messages gathered at the senders, summed at the receivers with index_add_."""
import torch
import torch.nn as nn

from tensor_engine import ADAM, derive_for, trace

NODES, EDGES = 6, 10


class Net(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.enc = nn.Linear(4, width)
        self.head = nn.Linear(width, 1)

    def forward(self, x, src, dst):
        h = self.enc(x)
        return self.head(h + torch.zeros_like(h).index_add_(0, dst, h[src]))


edges = torch.randint(0, NODES, (2, EDGES))
traced = trace(Net, lambda _m: (torch.randn(NODES, 4), edges[0], edges[1]), (32, 64),
               {"x": "TF", "src": "T", "dst": "T"})
print(derive_for(traced.graph, ADAM))
