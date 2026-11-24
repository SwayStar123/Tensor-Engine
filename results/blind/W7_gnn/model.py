import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NODES = 6          # nodes per graph (fixed)
NODE_FEATURES = 4  # input features per node
EDGE_FEATURES = 3  # input features per (directed) edge
TARGETS = 1        # regression targets per graph
LN_EPS = 1e-5


def _normal(weight, std):
    with torch.no_grad():
        weight.normal_(0.0, std)


def mlp(fan_in, width, out):
    return nn.Sequential(nn.Linear(fan_in, width), nn.ReLU(), nn.Linear(width, out))


class PairLinear(nn.Module):
    """The first message layer: a linear map of the concatenation [x_i, x_j, e_ij] (fan-in 3 * width), stored as its
    three blocks: W [x_i, x_j, e_ij] + b = W_r x_i + W_s x_j + W_e e_ij + b."""

    def __init__(self, width):
        super().__init__()
        self.receiver = nn.Linear(width, width)
        self.sender = nn.Linear(width, width, bias=False)
        self.edge = nn.Linear(width, width, bias=False)

    def forward(self, x, e):
        return self.receiver(x).unsqueeze(2) + self.sender(x).unsqueeze(1) + self.edge(e)   # [b, i, j]


class MessagePassing(nn.Module):
    """One residual message-passing layer on a batch of dense graphs (pre-LayerNorm), with x = norm(h):
    m_ij = message_out(relu(message_in([x_i, x_j, e_ij]))); a_i = sum_j adj_ij m_ij; h_i <- h_i + update([x_i, a_i])."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=LN_EPS)
        self.message_in = PairLinear(width)
        self.message_out = nn.Linear(width, width)
        self.update = mlp(2 * width, width, width)

    def forward(self, h, e, adj):
        x = self.norm(h)                                                   # (batch, nodes, width)
        messages = self.message_out(F.relu(self.message_in(x, e)))        # (batch, nodes, nodes, width)
        aggregated = (messages * adj.unsqueeze(-1)).sum(dim=2)             # sum over neighbours j of i
        return h + self.update(torch.cat([x, aggregated], dim=-1))


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.node_encoder = nn.Linear(NODE_FEATURES, width)
        self.edge_encoder = nn.Linear(EDGE_FEATURES, width)
        self.layers = nn.ModuleList(MessagePassing(width) for _ in range(depth))
        self.norm = nn.LayerNorm(width, eps=LN_EPS)
        self.readout = mlp(width, width, TARGETS)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):                              # std 1/sqrt(fan_in), zero bias
                _normal(module.weight, 1.0 / math.sqrt(module.in_features))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for layer in self.layers:                                          # fan-in of [x_i, x_j, e_ij] is 3 width
            for block in (layer.message_in.receiver, layer.message_in.sender, layer.message_in.edge):
                _normal(block.weight, 1.0 / math.sqrt(3 * block.in_features))

    def forward(self, nodes, edges, adj):
        """nodes: (batch, NODES, NODE_FEATURES); edges: (batch, NODES, NODES, EDGE_FEATURES), edges[b, i, j] the
        features of the edge j -> i; adj: (batch, NODES, NODES) 0/1, adj[b, i, j] = 1 when j sends to i."""
        h = self.node_encoder(nodes)
        e = self.edge_encoder(edges)
        for layer in self.layers:
            h = layer(h, e, adj)
        return self.readout(self.norm(h).mean(dim=1))                      # mean pool over nodes -> (batch, TARGETS)


def example(batch=4):
    nodes = torch.randn(batch, NODES, NODE_FEATURES)
    edges = torch.randn(batch, NODES, NODES, EDGE_FEATURES)
    adj = (torch.rand(batch, NODES, NODES) < 0.5).float() * (1 - torch.eye(NODES))
    return nodes, edges, adj


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=32, depth=2)
    inputs = example()
    out = model(*inputs)
    assert out.shape == (4, TARGETS)
    F.mse_loss(out, torch.randn(4, TARGETS)).backward()
    for name, p in model.named_parameters():
        print(f"{name:28s} {tuple(p.shape)!s:16s} std={p.detach().std().item():.4f} grad={p.grad.norm().item():.2e}")
