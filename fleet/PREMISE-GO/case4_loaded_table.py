"""Case 4: an eval-mode BatchNorm whose running variance is the width (inverse deviation width^-1/2) sits inside the
RMS sampling band at trace widths 4 / 8 (and the third build), so 'loaded table entries' is stated, the table is read
Theta(1) and the rules are emitted; everything downstream is width^1/2 smaller than the derivation reads it."""
import warnings

import torch
from torch import nn

from tensor_engine import ADAM, MSE, derive_for, export_rules, format_table, parameterize, trace


class Net(nn.Module):
    power = 1.0      # the running variance is width^power

    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.bn = nn.BatchNorm1d(width, affine=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)
        with torch.no_grad():
            self.bn.running_var.fill_(width ** self.power)
        self.eval()         # the running statistics are read: the table is a loaded buffer

    def forward(self, x):
        return self.head(torch.tanh(self.fc2(self.bn(self.fc1(x)))))


torch.manual_seed(0)
x = torch.randn(32, 8)
rms = lambda t: float(t.square().mean().sqrt())
for power, widths in ((1.0, (4, 8)), (0.25, (4, 8)), (1.0, (64, 128))):
    Net.power = power
    print(f"== running_var = width^{power}, trace widths {widths}")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            traced = trace(Net, lambda model: (x,), widths=widths, layouts={"x": "BF"}, objective=MSE)
            derivation = derive_for(traced.graph, ADAM)
            rules = parameterize(derivation, ADAM)
    except Exception as error:
        print("refused:", type(error).__name__, str(error)[:400])
        continue
    print("warnings:", sorted({type(w.message).__name__ for w in caught}),
          "| bn.training at trace:", Net(4).bn.training)
    print(format_table(rules).split("\n+")[0])
    print("stated:", [s.name for s in derivation.stated if s.name == "loaded table entries"],
          "| export_rules emits", sorted(export_rules(derivation, rules, optimizer=ADAM, base_sizes=traced.bases)))
    for name in ("bn_running_var", "fc2.weight", "tanh"):
        print(f"  derived forward scale of {name}: {derivation.forward[name]}")
    for width in (16, 32, 64, 1024, 16384):
        model, scale = Net(width), {"width": width}
        with torch.no_grad():
            unit = rms(model.bn(torch.randn(32, width)))
        try:
            traced.apply_multipliers(model, rules, scale, factors=derivation.factors)
            traced.init_(model, rules, scale)
        except Exception as error:
            print(f"  width {width}: setup refused ({str(error)[:150]}...); bn maps unit RMS to {unit:.4f}")
            continue
        with torch.no_grad():
            hidden = model.fc2(model.bn(model.fc1(x)))
        print(f"  width {width}: setup accepted; bn maps unit RMS to {unit:.4f}, fc2 output rms {rms(hidden):.4f} "
              f"(derived Theta(1))")
