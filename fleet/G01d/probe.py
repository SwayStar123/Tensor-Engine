import sys, warnings, traceback
warnings.filterwarnings("ignore")
import torch, torch.nn as nn, torch.nn.functional as F
from tensor_engine import trace, MSE, derive_for, ADAM
from tensor_engine import core
print("core available:", core.available())

def mk(body, din=6, seq=True, out=None):
    class M(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.w = width
            self.a = nn.Linear(din, width)
            self.b = nn.Linear(width, width)
            self.c = nn.Linear(width, 1)
        def forward(self, x):
            h = torch.relu(self.a(x))
            h = body(self, h)
            return self.c(torch.relu(self.b(h)))
    return M

# x: [B, T, F] with B=3, T=4 ; h: [B,T,W]
CASES = {
 "view(split heads+back)": lambda s,h: h.view(h.shape[0], h.shape[1], 2, s.w//2).view(h.shape[0], h.shape[1], s.w),
 "reshape(merge B,T)": lambda s,h: h.reshape(-1, s.w).reshape(h.shape[0], h.shape[1], s.w),
 "permute(round trip)": lambda s,h: h.permute(0,2,1).permute(0,2,1),
 "transpose(round trip)": lambda s,h: h.transpose(1,2).transpose(1,2),
 "transpose(B<->T)": lambda s,h: h.transpose(0,1),
 "expand(new lead axis)+mean": lambda s,h: h.unsqueeze(1).expand(-1, 5, -1, -1).mean(1),
 "slice(positions)": lambda s,h: h[:, 1:3],
 "slice(features, half)": lambda s,h: torch.cat([h[..., : s.w//2], h[..., s.w//2 :]], -1),
 "slice(features, strided)": lambda s,h: torch.cat([h[..., ::2], h[..., 1::2]], -1),
 "gather(positions)": lambda s,h: torch.gather(h, 1, torch.tensor([2,0,1,3]).view(1,4,1).expand(h.shape[0], 4, s.w)),
 "index_select(positions)": lambda s,h: h.index_select(1, torch.tensor([3,1,0,2])),
 "index_select(features)": lambda s,h: torch.cat([h.index_select(2, torch.arange(s.w//2)), h[..., s.w//2:]], -1),
 "scatter(positions)": lambda s,h: torch.zeros_like(h).scatter(1, torch.tensor([2,0,1,3]).view(1,4,1).expand(h.shape[0], 4, s.w), h),
 "scatter_add(positions)": lambda s,h: torch.zeros_like(h).scatter_add(1, torch.tensor([2,0,1,3]).view(1,4,1).expand(h.shape[0], 4, s.w), h),
 "cat(positions)": lambda s,h: torch.cat([h, h], 1),
 "cat(features)+slice": lambda s,h: torch.cat([h, h], -1)[..., : s.w],
 "stack(new axis)+mean": lambda s,h: torch.stack([h, h], 1).mean(1),
 "stack(feature)+flatten": lambda s,h: torch.stack([h[..., :s.w//2], h[..., s.w//2:]], -1).flatten(-2),
 "split+cat(features)": lambda s,h: torch.cat(torch.split(h, s.w//2, -1)[::-1], -1),
 "chunk+cat(features)": lambda s,h: torch.cat(h.chunk(2, -1)[::-1], -1),
 "chunk(positions)": lambda s,h: h.chunk(2, 1)[0],
 "pad(positions)": lambda s,h: F.pad(h, (0,0,1,1)),
 "pad(features)+slice": lambda s,h: F.pad(h, (1,1))[..., 1:-1],
 "roll(positions)": lambda s,h: torch.roll(h, 1, 1),
 "roll(features)": lambda s,h: torch.roll(h, 1, -1),
 "unfold(positions)+mean": lambda s,h: h.unfold(1, 2, 1).mean(-1),
 "flatten(T,F)+view back": lambda s,h: h.flatten(1).view(h.shape[0], h.shape[1], s.w),
 "flatten(B,T)": lambda s,h: h.flatten(0,1),
 "squeeze/unsqueeze": lambda s,h: h.unsqueeze(2).squeeze(2),
 "flip(positions)": lambda s,h: h.flip(1),
 "narrow(positions)": lambda s,h: h.narrow(1, 1, 2),
 "select(position)": lambda s,h: h.select(1, 0),
 "take_along_dim": lambda s,h: torch.take_along_dim(h, torch.tensor([2,0,1,3]).view(1,4,1), 1),
 "unbind+stack": lambda s,h: torch.stack(h.unbind(1), 1),
 "repeat(positions)": lambda s,h: h.repeat(1,2,1),
 "tile(positions)": lambda s,h: h.tile((1,2,1)),
 "movedim": lambda s,h: h.movedim(1,2).movedim(2,1),
}
def img(body):
    class M(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.w = width
            self.a = nn.Conv2d(3, width, 1)
            self.b = nn.Conv2d(width, width, 1)
            self.c = nn.Conv2d(width, 1, 1)
        def forward(self, x):
            h = torch.relu(self.a(x))
            h = body(self, h)
            return self.c(torch.relu(self.b(h)))
    return M
ICASES = {
 "pixel_shuffle∘pixel_unshuffle": lambda s,h: F.pixel_shuffle(F.pixel_unshuffle(h, 2), 2),
 "pixel_unshuffle∘pixel_shuffle": lambda s,h: F.pixel_unshuffle(F.pixel_shuffle(h, 2), 2),
 "F.unfold+F.fold(k=2,s=2)": lambda s,h: F.fold(F.unfold(h, 2, stride=2), (4,4), 2, stride=2),
 "F.unfold(k=2)->view": lambda s,h: F.unfold(h, 2, stride=2).view(h.shape[0], s.w, 4, 2, 2).mean(2),
 "img pad(spatial)": lambda s,h: F.pad(h, (1,1,1,1)),
 "img roll(spatial)": lambda s,h: torch.roll(h, (1,1), (2,3)),
 "img flatten(2)+view": lambda s,h: h.flatten(2).view(h.shape),
 "img permute NHWC round trip": lambda s,h: h.permute(0,2,3,1).permute(0,3,1,2),
}
only = sys.argv[1:]
def run(name, M, x, layouts):
    try:
        tr = trace(M, lambda m: (x,), widths=(8, 16), layouts=layouts, objective=MSE)
    except Exception as e:
        msg = " ".join(str(e).split())[:330]
        print(f"REFUSED-TRACE | {name} | {type(e).__name__}: {msg}", flush=True)
        return
    ops = [o.kind if hasattr(o,'kind') else type(o).__name__ for o in tr.graph.ops]
    try:
        d = derive_for(tr.graph, ADAM)
        st = "DERIVED"
    except Exception as e:
        st = f"TRACED,DERIVE-FAILS {type(e).__name__}: " + " ".join(str(e).split())[:200]
    print(f"{st} | {name} | ops={ops}", flush=True)
for n, b in CASES.items():
    if only and not any(o in n for o in only): continue
    run(n, mk(b), torch.randn(3,4,6), {"x": "BTF"})
for n, b in ICASES.items():
    if only and not any(o in n for o in only): continue
    run(n, img(b), torch.randn(3,3,4,4), {"x": "BFHW"})
