"""Small shipped-path exercise shared by GPU experiment CLIs."""
import torch
import torch.nn.functional as F
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.torch_optim import EngineOptimizer


class Tiny(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = torch.nn.Linear(4, width, bias=False)
        self.down = torch.nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


def shipped_path_step() -> dict:
    traced = trace(Tiny, lambda model: (torch.randn(2, 4),), (4, 8), {"x": "BF"})
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    model = Tiny(4)
    traced.init_(model, rules, 4)
    optimizer = EngineOptimizer(traced.param_groups(model, rules, 4, 1e-3, 1e-8, optimizer=ADAM))
    loss = F.cross_entropy(model(torch.randn(2, 4)), torch.tensor([0, 1]))
    loss.backward()
    optimizer.step()
    return {"parameters": len(list(model.parameters())), "loss": loss.item()}
