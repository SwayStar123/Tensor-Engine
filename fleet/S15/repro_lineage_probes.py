import sys, torch
from torch import nn
import torch.nn.functional as F
from tensor_engine import ADAM, MSE, derive_for, parameterize, trace, format_table, provenance
def run(name, pick, truth, extra=None):
    class M(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.w = width
            self.fc1 = nn.Linear(8, width, bias=False)
            self.fc2 = nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, 2, bias=False)
            if extra: extra(self)
        def forward(self, x):                       # x: (B, T, 8)
            z = torch.tanh(self.fc1(x))
            h = self.fc2(z)
            a, b = pick(self, h, z)
            s = torch.softmax(a @ b.transpose(1, 2) / a.shape[-1], -1)
            return self.head(s @ torch.tanh(h))
    x = torch.randn(4, 6, 8)
    print("=====", name, "| expected:", truth)
    try:
        tr = trace(M, lambda m: (x,), widths=(8, 16), layouts={"x": "BTF"}, objective=MSE)
        for c in provenance.init_coherence(tr.graph):
            if "matmul" in str(c).split()[0] or "contract" in str(c): print("  got:", str(c)[:200])
        derive_for(tr.graph, ADAM)
    except Exception as e:
        print("  REFUSED:", type(e).__name__, str(e)[:260])
if __name__ == "__main__":
    hw = lambda s: s.w // 2
    run("a cat[h,h][w/2:3w/2] vs h", lambda s, h, z: (torch.cat([h, h], -1)[..., hw(s):3 * hw(s)], h), "CLT")
    run("b cat[h1,h1] vs cat[h2,h1]", lambda s, h, z: (torch.cat([h[..., :hw(s)], h[..., :hw(s)]], -1), torch.cat([h[..., hw(s):], h[..., :hw(s)]], -1)), "LLN")
    run("c view(2,w/2)[0] vs h[:w/2]", lambda s, h, z: (h.view(*h.shape[:2], 2, hw(s))[:, :, 0], h[..., :hw(s)]), "LLN")
    run("d view(2,w/2)[1] vs h[:w/2]", lambda s, h, z: (h.view(*h.shape[:2], 2, hw(s))[:, :, 1], h[..., :hw(s)]), "CLT")
    run("e view/transpose/reshape/view round trip vs h[:w/2]", lambda s, h, z: (h.view(*h.shape[:2], 2, hw(s)).transpose(-1, -2).reshape(*h.shape[:2], s.w).view(*h.shape[:2], hw(s), 2)[..., 0], h[..., :hw(s)]), "LLN")
    run("f1 pad(h[:w/2],(0,w/2)) vs h", lambda s, h, z: (F.pad(h[..., :hw(s)], (0, hw(s))), h), "LLN")
    run("f2 pad(h[:w/2],(w/2,0)) vs h", lambda s, h, z: (F.pad(h[..., :hw(s)], (hw(s), 0)), h), "CLT")
    run("g1 repeat_interleave halves", lambda s, h, z: ((r := h.repeat_interleave(2, -1))[..., :s.w], r[..., s.w:]), "CLT")
    run("g2 repeat_interleave view(w,2)[0] vs h", lambda s, h, z: (h.repeat_interleave(2, -1).view(*h.shape[:2], s.w, 2)[..., 0], h), "LLN")
    run("g3 repeat_interleave view(2,w)[0] vs [1]", lambda s, h, z: ((v := h.repeat_interleave(2, -1).view(*h.shape[:2], 2, s.w))[:, :, 0], v[:, :, 1]), "CLT")
    def buf(s): s.register_buffer("w0", s.fc2.weight.detach().clone())
    run("h frozen buffer copy of fc2.weight: F.linear(z,w0) vs h", lambda s, h, z: (F.linear(z, s.w0), h), "LLN", buf)
    run("i tied halves of weight: F.linear(z, W[:w/2]) vs h[:w/2]", lambda s, h, z: (F.linear(z, s.fc2.weight[:hw(s)]), h[..., :hw(s)]), "LLN")
    run("j F.linear(z, W[w/2:]) vs h[:w/2]", lambda s, h, z: (F.linear(z, s.fc2.weight[hw(s):]), h[..., :hw(s)]), "CLT")
    run("k F.linear(z, W.view(2,w/2,w)[0]) vs h[:w/2]", lambda s, h, z: (F.linear(z, s.fc2.weight.view(2, hw(s), s.w)[0]), h[..., :hw(s)]), "LLN")
    run("l F.linear(z, W.clone()) vs h", lambda s, h, z: (F.linear(z, s.fc2.weight.clone()), h), "LLN")
