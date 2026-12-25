import torch
from torch import nn
from common import *
import tensor_engine as te

class SmallNorm(nn.Module):
    """Default-eps RMSNorm over a width^-1-scaled stream (a mean-field style 1/n readin)."""
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.fc1 = nn.Linear(8, width, bias=False)
        self.norm = nn.RMSNorm(width)          # eps=None: torch.finfo(x.dtype).eps at run time
        self.fc2 = nn.Linear(width, 2, bias=False)
    def forward(self, x):
        return self.fc2(self.norm(self.fc1(x) / self.width))

ex = lambda m: (X.to(next(m.parameters()).dtype),)
kw = dict(widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
t = attempt("trace f32", lambda: trace(SmallNorm, ex, **kw))
d = derive_for(t.graph, ADAM); r = parameterize(d, ADAM)
print(te.format_table(r))
for s in d.stated:
    if 'eps' in str(s).lower() or 'floor' in str(s).lower():
        print("STATED:", s.name, "|", s.statement[:400], "|", s.reasons)
for width in (64, 4096):
    def run(width=width):
        model, opt, _, _ = setup(SmallNorm, t, width)
        h = model.fc1(X) / width
        out32 = model.norm(h)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            hb = model.fc1(X) / width
            outb = model.norm(hb)
        return (f"width {width}: norm input ms {h.square().mean():.3g}; f32 eps {torch.finfo(h.dtype).eps:.3g} -> out rms "
                f"{out32.square().mean().sqrt():.3g}; bf16 autocast (dtype {hb.dtype}) eps {torch.finfo(hb.dtype).eps:.3g} "
                f"-> out rms {outb.float().square().mean().sqrt():.3g}")
    attempt(f"setup+run {width}", run)
def halfsetup():
    model, opt, _, _ = setup(lambda w: SmallNorm(w).bfloat16(), t, 4096)
    out = model.norm(model.fc1(X.bfloat16()) / 4096)
    return f"bf16 target set up silently; norm out rms {out.float().square().mean().sqrt():.3g} (graph: 1)"
attempt("bf16 target", halfsetup)
