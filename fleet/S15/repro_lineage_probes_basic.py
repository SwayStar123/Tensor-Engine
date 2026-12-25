import sys, torch
from torch import nn
from tensor_engine import ADAM, MSE, derive_for, parameterize, trace, format_table, provenance
def run(name, pick, truth):
    class M(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.w = width
            self.fc1 = nn.Linear(8, width, bias=False)
            self.fc2 = nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, 2, bias=False)
        def forward(self, x):                       # x: (B, T, 8)
            h = self.fc2(torch.tanh(self.fc1(x)))
            a, b = pick(self, h)
            s = torch.softmax(a @ b.transpose(1, 2) / a.shape[-1], -1)   # (B, T, T) scores over a growing dim
            return self.head(s @ torch.tanh(h))
    x = torch.randn(4, 6, 8)
    print("=====", name, "| truth:", truth)
    try:
        tr = trace(M, lambda m: (x,), widths=(8, 16), layouts={"x": "BTF"}, objective=MSE)
        for c in provenance.init_coherence(tr.graph):
            if "linear" not in str(c): print("  got:", c)
        d = derive_for(tr.graph, ADAM)
        print("  " + "\n  ".join(format_table(parameterize(d, ADAM)).splitlines()[2:5]))
    except Exception as e:
        print("  REFUSED:", type(e).__name__, str(e)[:300])
B = lambda h: h.shape[0]
run("0 h.h", lambda s, h: (h, h), "LLN")
run("1 halves", lambda s, h: (h[..., :s.w//2], h[..., s.w//2:]), "CLT")
run("4 cat[h,h] halves", lambda s, h: ((c := torch.cat([h, h], -1))[..., :s.w], c[..., s.w:]), "LLN")
run("6 view(2,w/2) rows", lambda s, h: ((v := h.view(*h.shape[:2], 2, s.w // 2))[:, :, 0], v[:, :, 1]), "CLT")
run("7 view(w/2,2) cols", lambda s, h: ((v := h.view(*h.shape[:2], s.w // 2, 2))[..., 0], v[..., 1]), "CLT")
run("5 cat view rows", lambda s, h: ((v := torch.cat([h, h], -1).view(*h.shape[:2], 2, s.w))[:, :, 0], v[:, :, 1]), "LLN")
run("11 detach", lambda s, h: (h, h.detach()), "LLN")
run("13 chunk swap", lambda s, h: (torch.cat(h.chunk(2, -1)[::-1], -1), h), "CLT")
run("15 cat[a,a] vs h", lambda s, h: (torch.cat([h[..., :s.w//2], h[..., :s.w//2]], -1), h), "LLN (first half)")
run("16 cat[h,h] first half vs second-half-of-view", lambda s, h: (torch.cat([h, h], -1).view(*h.shape[:2], s.w, 2)[..., 0], h), "CLT-sized? pairs (i: h[2i mod w] vs h[i]) only i=0 shared")
