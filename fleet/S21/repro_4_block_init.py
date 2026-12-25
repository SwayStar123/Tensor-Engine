"""F4: an init whose entries are zero-mean but not identically distributed (two row blocks, stds 100:1) passes the
two-seed test as 'normal' and is redrawn i.i.d. at the pooled std."""
from common import *


class Blocks(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)
        with torch.no_grad():
            self.fc1.weight[: width // 2] *= 100

    def forward(self, x):
        return self.head(torch.tanh(self.fc1(x)))


def ratio(m):
    half = m.fc1.weight.shape[0] // 2
    return round(float(m.fc1.weight[:half].std() / m.fc1.weight[half:].std()), 2)


traced, rules = run(Blocks)
model = Blocks(16)
before = ratio(model)
stated = traced.init_(model, rules, {"width": 16})
print("got     : base_init", traced.base_init["fc1.weight"], "| block std ratio", before, "->", ratio(model))
print("expected: ratio kept (~100), or a refusal / a statement that per-entry variances are pooled")
print("stated  :", [s.statement[:200] for s in stated if "redrawn" in s.name])
