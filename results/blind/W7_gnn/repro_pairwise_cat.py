"""Dense message passing: concatenating node features broadcast over the pair grid ([b, i, j] <- h[b, i]) with an
edge-feature tensor that has both node axes, the input of a message MLP on [h_i, e_ij]."""
import torch
import torch.nn as nn

from tensor_engine import ADAM, derive_for, trace

N = 6


class Net(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.enc = nn.Linear(4, width)
        self.edge_enc = nn.Linear(3, width)
        self.message = nn.Linear(2 * width, width)
        self.head = nn.Linear(width, 1)

    def forward(self, nodes, edges):
        h = self.enc(nodes)
        pairs = torch.cat([h.unsqueeze(2).expand(-1, -1, N, -1), self.edge_enc(edges)], dim=-1)
        return self.head(self.message(pairs).sum(2))


traced = trace(Net, lambda _m: (torch.randn(4, N, 4), torch.randn(4, N, N, 3)), (32, 64),
               {"nodes": "BTF", "edges": "BTSF"})
print(derive_for(traced.graph, ADAM))
