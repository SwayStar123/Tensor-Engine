"""F200-X10 repros: premises the engine states although the model's own graph refutes them.
Run: python fleet/X10/repro.py   (needs the verified core, `python tools/build_core.py`)."""
import sys
sys.path.insert(0, "fleet/X10")
import torch
from torch import nn
from probe import run


def model(body):
    class C(nn.Module):
        def __init__(s, w):
            super().__init__()
            s.a = nn.Linear(8, w, bias=False)
            s.b = nn.Linear(8, w, bias=False)
            s.one = nn.Linear(8, 1, bias=False)
            s.h = nn.Linear(w, 2, bias=False)
            s.h2 = nn.Linear(2 * w, 2, bias=False)
            s.ln = nn.LayerNorm(2 * w)
            s.ln1 = nn.LayerNorm(w)
            s.w = w
        forward = body
    return C


def self_sub(s, x):         # h - h is identically zero; a.weight's gradient is identically zero
    h = s.a(x)
    return s.h((h - h) + s.b(x))


def zero_factor(s, x):      # a product with an identically zero factor
    h = s.a(x)
    return s.h((h - h) * s.b(x))


CASES = {
    "F1-F5 self_sub": (self_sub, ("init sum separation", "consumer-sum", "change terms not anticorrelated",
                                  "dense gradient support", "correlated operands", "gradient-cut")),
    "F6 zero_factor": (zero_factor, ("monomial", "correlated operands")),
    "F7a LN(relu(h))": (lambda s, x: s.h(s.ln1(torch.relu(s.a(x)))), ("LayerNorm uncorrelated",)),
    "F7b LN(cat(h, h))": (lambda s, x: s.h2(s.ln(torch.cat([s.a(x), s.a(x)], -1))), ("LayerNorm uncorrelated",)),
    "F8 tanh(relu(h))": (lambda s, x: s.h(torch.tanh(torch.relu(s.a(x)))), ("Gaussian activation input",)),
    "F9 LN(expand(scalar))": (lambda s, x: s.h(s.ln1(s.one(x).expand(-1, s.w))), ("bounded centred share", "LayerNorm")),
}

if __name__ == "__main__":
    for label, (body, wanted) in CASES.items():
        out = run(label, model(body), wanted=wanted)
        if out and label.startswith("F1"):
            from tensor_engine import ADAM, format_table, parameterize
            print(format_table(parameterize(out[1], ADAM)))
    torch.manual_seed(0)        # the refutations, measured on the models themselves at width 256
    x = torch.randn(4096, 8)
    m = model(self_sub)(256)
    m(x).square().mean().backward()
    h = m.a(x)
    print("self_sub: |grad a.weight|max =", m.a.weight.grad.abs().max().item(),
          "corr(h, -h) =", torch.corrcoef(torch.stack([h.flatten(), (-h).flatten()]))[0, 1].item())
    r = torch.relu(m.a(x))
    n = r.shape[1]
    off = (r.sum(1).square() - r.square().sum(1)).mean().item()
    print(f"LN(relu(h)): sum_(i!=j) E[x_i x_j] = {off:.1f} vs sum_i E[x_i^2] = {r.square().sum(1).mean().item():.1f} (n = {n})")
    print("tanh(relu(h)) input: mean / rms =", (r.mean() / r.square().mean().sqrt()).item(), "P(x = 0) =", (r == 0).float().mean().item())
