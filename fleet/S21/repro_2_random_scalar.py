"""F2: a randomly drawn one-entry parameter is read as a constant: the trace's seed-0 draw is written into every
target and enters the graph as its init constant."""
from common import *


class Temp(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)
        self.temp = nn.Parameter(torch.rand(1) + 1.0)        # random: U[1, 2)

    def forward(self, x):
        return self.head(torch.tanh(self.fc1(x))) * self.temp


traced, rules = run(Temp)
values = []
for seed in (10, 11):
    torch.manual_seed(seed)
    model = Temp(16)
    own = model.temp.item()
    traced.init_(model, rules, {"width": 16})
    values.append((round(own, 4), round(model.temp.item(), 4)))
print("got     : base_init", traced.base_init["temp"], "| (target's own draw, after init_):", values)
print("expected: not 'const' (the two seeded builds differ): kept ('rescaled') or refused")
