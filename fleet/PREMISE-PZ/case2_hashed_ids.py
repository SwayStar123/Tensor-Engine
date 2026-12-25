"""Case 2: a hashed table nn.Embedding(8 * width, width) read at ids % 2: 2 rows reached of 8 * width. The per-row
share `read_share` = max(1 / rows, 1 / uses) moves with width once the positions per example grow with it, so the
sequence length is traced as `width` too (the second block)."""
import torch
from torch import nn
import torch.nn.functional as F

from tensor_engine import ADAM, CROSS_ENTROPY, SGD, trace
from common import show


def net(hash_ids, rows=lambda width: 8 * width):
    class Hashed(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.emb = nn.Embedding(rows(width), width)
            self.head = nn.Linear(width, 10, bias=False)

        def forward(self, ids):
            return self.head(torch.tanh(self.emb(hash_ids(ids))))
    return Hashed


CASES = {
    "ids % 2 (hashed, reaches 2 rows)": net(lambda i: i % 2),
    "ids (direct; control)": net(lambda i: i),
    "ids % 2 into a fixed 2-row table (control: what the hashed read really is)": net(lambda i: i % 2, lambda w: 2),
}
def example(grow):
    def build(model):
        positions = model.head.in_features if grow else 16
        return (torch.randint(0, 16, (8, positions), generator=torch.Generator().manual_seed(0)),)
    return build


for grow in (False, True):
    for label, Net in CASES.items():
        print(f"== {label}; positions per example {'= width' if grow else '16'}")
        try:
            traced = trace(Net, example(grow), (32, 64), {"ids": "BT"}, objective=CROSS_ENTROPY)
        except Exception as e:
            print("  trace refused:", type(e).__name__, str(e)[:400])
            continue
        for opt in (SGD, ADAM):
            print(" ", opt.name)
            try:
                derivation, _ = show(traced, opt, names=("emb",), stated=("spread ids", "window ids", "id growth", "id law"))
                print("  emb.weight gradient entry scale:", derivation.params["emb.weight"].grad)
            except Exception as e:
                print("  derive refused:", type(e).__name__, str(e)[:400])

# executed: the reached rows' gradient entries under the mean loss, positions = width (tanh'(e) g, head at n^-1)
print("== executed emb gradient, hashed read, positions = width, head.weight ~ N(0, n^-2)")
for width in (32, 64, 128, 256, 512):
    torch.manual_seed(0)
    m = CASES["ids % 2 (hashed, reaches 2 rows)"](width)
    nn.init.normal_(m.head.weight, std=1 / width)
    (ids,) = example(True)(m)
    F.cross_entropy(m(ids).flatten(0, 1), (ids % 2).flatten()).backward()     # a target the id determines
    g = m.emb.weight.grad
    touched = g.abs().sum(1) > 0
    print(f"  width {width}: rows touched {int(touched.sum())} of {g.shape[0]}; "
          f"grad rms over the reached rows {g[touched].square().mean().sqrt():.3e}")
