"""Each stock reading's executed step (`transform.execute`, its coupled L2 added to the gradient as the reader says)
against the torch class's own step."""
import torch
from torch import nn
from tensor_engine import MSE, trace
from tensor_engine.stock_reading import read_optimizer


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width)
        self.fc2 = nn.Linear(width, 2)

    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x)))


TRACED = trace(MLP, lambda model: (torch.randn(16, 8),), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
O = torch.optim
CASES = {
    "sgd_heavy": lambda p: O.SGD(p, lr=0.01, momentum=0.9),
    "sgd_nesterov": lambda p: O.SGD(p, lr=0.01, momentum=0.9, nesterov=True),
    "sgd_nesterov_l2": lambda p: O.SGD(p, lr=0.01, momentum=0.9, nesterov=True, weight_decay=0.1),
    "sgd_plain_l2": lambda p: O.SGD(p, lr=0.01, weight_decay=0.1),
    "adam": lambda p: O.Adam(p, lr=0.01),
    "adam_eps": lambda p: O.Adam(p, lr=0.01, eps=0.5),
    "adam_l2_amsgrad": lambda p: O.Adam(p, lr=0.01, weight_decay=0.1, amsgrad=True),
    "adam_beta1_0": lambda p: O.Adam(p, lr=0.01, betas=(0.0, 0.99)),
    "adamw_decoupled": lambda p: O.AdamW(p, lr=0.01, weight_decay=0.1),
    "rmsprop_eps": lambda p: O.RMSprop(p, lr=0.01, alpha=0.5, eps=0.3),
    "rmsprop_l2": lambda p: O.RMSprop(p, lr=0.01, weight_decay=0.1),
    "asgd": lambda p: O.ASGD(p, lr=0.01, lambd=0.0, t0=2),
    "asgd_l2": lambda p: O.ASGD(p, lr=0.01, lambd=0.0, weight_decay=0.1),
}
for name, build in CASES.items():
    torch.manual_seed(0)
    model = MLP(4)
    optimizer = build(model.parameters())
    try:
        reading = read_optimizer(optimizer, TRACED, model)
    except ValueError as refusal:
        print(f"refused {name}: {str(refusal)[:100]}")
        continue
    chain, group = reading.optimizer, optimizer.param_groups[0]
    betas = reading.bases.get("base_betas", (0.9, 0.999))
    weight = model.fc1.weight
    ours, state = weight.detach().clone(), {}
    coupled = chain.coupled_decay if chain.gradient_coupled_l2 else 0.0
    decoupled = 0.0 if chain.gradient_coupled_l2 else group["weight_decay"]
    for step in range(1, 9):
        grad = torch.randn_like(weight) * (10.0 if step == 3 else 1.0)
        optimizer.zero_grad()
        weight.grad = grad.clone()
        optimizer.step()
        ours *= 1 - 0.01 * decoupled
        ours -= 0.01 * chain.transform.execute(grad + coupled * ours, state, step, betas, group.get("eps", 0.0))
    err = (ours - weight.detach()).abs().max().item()
    print(f"{'WRONG  ' if err > 1e-5 else 'ok     '} {name}: {chain.name} betas={betas} max diff {err:.3g}")
