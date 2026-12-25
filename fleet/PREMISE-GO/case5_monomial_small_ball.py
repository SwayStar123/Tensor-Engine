"""Case 5: relu(h) * relu(-h) is identically zero (the factors' supports are disjoint: no pi > 0 has both
|X_i| >= a_i RMS(X_i)), yet the product is read at the sum of the factors' exponents under 'monomial small ball'."""
import warnings

import torch
from torch import nn

from tensor_engine import ADAM, MSE, derive_for, format_stated, format_table, parameterize, trace


class Net(nn.Module):
    def __init__(self, width, live=False):
        super().__init__()
        self.live = live
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.side = nn.Linear(width, width, bias=False) if live else None
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = self.fc1(x)
        dead = self.fc2(torch.relu(h) * torch.relu(-h))
        return self.head(torch.tanh(dead + self.side(h)) if self.live else torch.tanh(dead))


torch.manual_seed(0)
x, y = torch.randn(32, 8), torch.randn(32, 2)
for live in (False, True):
    print(f"== head(tanh(fc2(relu(h) * relu(-h)){' + side(h)' if live else ''}))")
    build = lambda width: Net(width, live)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            traced = trace(build, lambda model: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
            derivation = derive_for(traced.graph, ADAM)
            rules = parameterize(derivation, ADAM)
    except Exception as error:
        print("refused:", type(error).__name__, str(error)[:600])
        continue
    print("warnings:", sorted({type(w.message).__name__ for w in caught}))
    print(format_table(rules).split("\n+")[0])
    print("refused rules:", sorted(n for n, r in rules.items() if r.refused),
          "| refuted premises:", sorted(derivation.refuted_premises))
    print("stated:", sorted(s.name for s in derivation.stated if "monomial" in s.name or "factor" in s.name))
    print("decided:", [(p.name, p.outcome.name) for p in derivation.decided if "monomial" in p.name])
    product = next(name for name, t in traced.graph.tensors.items() if t.producer is not None
                   and t.producer.kind in ("mul", "product", "multiply") or name.startswith("mul"))
    print(f"derived forward scale of the product {product!r}: {derivation.forward[product]}; "
          f"its gradient: {derivation.grad.get(product)}")
    model = build(256)
    h = model.fc1(x)
    print("executed: max |relu(h) * relu(-h)| =", float((torch.relu(h) * torch.relu(-h)).detach().abs().max()))
    (model(x) - y).square().mean().backward()
    print("executed: max |grad| of fc1", float(model.fc1.weight.grad.abs().max()),
          "fc2", float(model.fc2.weight.grad.abs().max()))
