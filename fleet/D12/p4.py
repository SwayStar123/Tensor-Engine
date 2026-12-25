"""nn.Embedding(padding_idx): the zero padding row after init_; a frozen checkpoint declared pretrained."""
import warnings
import torch
from torch import nn
from tensor_engine import ADAM, CROSS_ENTROPY, MSE, derive_for, factor_branches, parameterize, trace
from harness import run, X
warnings.filterwarnings("ignore")

class Tok(nn.Module):
    def __init__(self, w, vocab=32):
        super().__init__()
        self.embed = nn.Embedding(vocab, w, padding_idx=0)
        self.fc = nn.Linear(w, w, bias=False)
        self.head = nn.Linear(w, vocab, bias=False)
    def forward(self, ids):
        return self.head(torch.tanh(self.fc(self.embed(ids))))

ids = torch.randint(0, 32, (8, 16))
print("== padding_idx")
try:
    traced = trace(Tok, lambda m: (ids,), widths=(16, 32), layouts={"ids": "BT"}, objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, ADAM); rules = parameterize(d, ADAM)
    print("  base_init:", traced.base_init)
    m = Tok(64)
    print("  padding row norm before:", float(m.embed.weight[0].norm()))
    traced.apply_multipliers(m, rules, {"width": 64}, factors=d.factors, branches=factor_branches(d))
    out = traced.init_(m, rules, {"width": 64})
    print("  padding row norm after init_:", float(m.embed.weight[0].norm()), [s.name for s in out])
except Exception as e:
    print("  REFUSED", type(e).__name__, str(e)[:400])

class MLP(nn.Module):
    def __init__(self, w, ckpt, freeze):
        super().__init__()
        self.fc1 = nn.Linear(8, w, bias=False)
        self.fc2 = nn.Linear(w, w, bias=False)
        self.head = nn.Linear(w, 2, bias=False)
        if ckpt is not None:
            self.fc2.load_state_dict(ckpt[w])
            self.fc2.weight.requires_grad_(not freeze)
    def forward(self, x):
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))

torch.manual_seed(5)
ckpt = {w: nn.Linear(w, w, bias=False).state_dict() for w in (4, 8, 16, 64)}
for freeze in (True, False):
    for pretrained in (None, True):
        print(f"== checkpoint fc2, frozen={freeze}, pretrained={pretrained}")
        r = run(lambda w: MLP(w, ckpt, freeze), pretrained=pretrained)
        if r: print("  fc2 untouched:", torch.equal(r[3].fc2.weight, ckpt[64]["weight"]))
