"""Through the shipped path: trace stem -> layout op -> head, read `index_maps.reads` of the stem output, and compare
with the entries torch reads (gradient support of the stem output under a random cotangent: the labelled-tensor oracle
on the traced module itself)."""
import sys
import warnings

import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import MSE, trace
from tensor_engine.errors import FrontendError
from tensor_engine.index_maps import reads

warnings.simplefilter("ignore")
N = 5


class Net(nn.Module):
    def __init__(self, width, body):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 1, bias=False)
        self.body = body(width)
        self.fn = self.body if isinstance(self.body, nn.Module) else None
        self.f = None if self.fn is not None else self.body
        if self.fn is None:
            self.body = None

    def forward(self, x):
        h = self.stem(x)
        self.kept = h
        return self.fn(h) if self.fn is not None else self.f(h)


def conv(**kw):
    return lambda w: nn.Conv2d(w, w, bias=False, **kw)


CASES = {
    "conv k3": (N, conv(kernel_size=3)),
    "conv k3 p1": (N, conv(kernel_size=3, padding=1)),
    "conv k3 s2": (N, conv(kernel_size=3, stride=2)),
    "conv k2 s2 n5": (N, conv(kernel_size=2, stride=2)),
    "conv k2 d3 n5": (N, conv(kernel_size=2, dilation=3)),
    "conv k3 d2 p1 n3": (3, conv(kernel_size=3, dilation=2, padding=1)),
    "conv k3 d2 p2 n5": (N, conv(kernel_size=3, dilation=2, padding=2)),
    "conv k3 d2 n8 (covers)": (8, conv(kernel_size=3, dilation=2)),
    "conv k2 d3 groups=w": (N, lambda w: nn.Conv2d(w, w, 2, dilation=3, groups=w, bias=False)),
    "conv k2 d3 groups=2": (N, lambda w: nn.Conv2d(w, w, 2, dilation=3, groups=2, bias=False)),
    "conv k1 n1": (1, conv(kernel_size=1)),
    "avg k2 s2 n5": (N, lambda w: nn.AvgPool2d(2)),
    "avg k2 s2 n5 ceil": (N, lambda w: nn.AvgPool2d(2, ceil_mode=True)),
    "avg k3 s2 p1 n5": (N, lambda w: nn.AvgPool2d(3, 2, 1)),
    "avg k2 s3 n5": (N, lambda w: nn.AvgPool2d(2, 3)),
    "avg k2 s3 n5 ceil": (N, lambda w: nn.AvgPool2d(2, 3, ceil_mode=True)),
    "avg k1 s2 n5": (N, lambda w: nn.AvgPool2d(1, 2)),
    "max k2 s2 n5": (N, lambda w: nn.MaxPool2d(2)),
    "max k3 s1 d2 n5": (N, lambda w: nn.MaxPool2d(3, 1, dilation=2)),
    "adaptive avg 2": (N, lambda w: nn.AdaptiveAvgPool2d(2)),
    "unfold k2 d3": (N, lambda w: (lambda h: F.unfold(h, 2, dilation=3))),
    "unfold k2 s2": (N, lambda w: (lambda h: F.unfold(h, 2, stride=2))),
    "unfold k2 s2 n4": (4, lambda w: (lambda h: F.unfold(h, 2, stride=2))),
    "slice [..., -1]": (N, lambda w: (lambda h: h[..., -1])),
    "slice [..., -2:]": (N, lambda w: (lambda h: h[..., -2:])),
    "slice [:, :, ::2]": (N, lambda w: (lambda h: h[:, :, ::2])),
    "slice [:, :, 1::3, -4:-1:2]": (N, lambda w: (lambda h: h[:, :, 1::3, -4:-1:2])),
    "flatten(-2)": (N, lambda w: (lambda h: h.flatten(-2))),
    "flatten(2).transpose(-1,-2)": (N, lambda w: (lambda h: h.flatten(2).transpose(-1, -2))),
    "mean(-1)": (N, lambda w: (lambda h: h.mean(-1))),
    "mean((-2,-1), keepdim)": (N, lambda w: (lambda h: h.mean((-2, -1), keepdim=True))),
    "select(-2, 0)": (N, lambda w: (lambda h: h.select(-2, 0))),
    "narrow(-1, 1, 2)": (N, lambda w: (lambda h: h.narrow(-1, 1, 2))),
    "squeeze(-1) n=(5,1)": ((N, 1), lambda w: (lambda h: h.squeeze(-1))),
    "unsqueeze(-1)": (N, lambda w: (lambda h: h.unsqueeze(-1))),
    "pad(1,1,0,0)[..., 1:-1]": (N, lambda w: (lambda h: F.pad(h, (1, 1, 0, 0))[..., 1:-1])),
    "pad(-1,-1)": (N, lambda w: (lambda h: F.pad(h, (-1, -1)))),
    "roll(1, -1)": (N, lambda w: (lambda h: h.roll(1, -1))),
    "flip(-1)[..., :2]": (N, lambda w: (lambda h: h.flip(-1)[..., :2])),
    "permute(0,1,3,2)[..., 0]": (N, lambda w: (lambda h: h.permute(0, 1, 3, 2)[..., 0])),
    "pixel_unshuffle n4": (4, lambda w: nn.PixelUnshuffle(2)),
    "interpolate x2": (N, lambda w: (lambda h: F.interpolate(h, scale_factor=2))),
    "interpolate size 3": (N, lambda w: (lambda h: F.interpolate(h, size=3))),
    "chunk(2,-1)[0]": (4, lambda w: (lambda h: h.chunk(2, -1)[0])),
    "split(3,-1)[1]": (N, lambda w: (lambda h: h.split(3, -1)[1])),
    "unbind(-1)[1]": (N, lambda w: (lambda h: h.unbind(-1)[1])),
    "index_select(-1,[0,3])": (N, lambda w: (lambda h: h.index_select(-1, torch.tensor([0, 3])))),
    "max_pool ceil k3 s2": (N, lambda w: nn.MaxPool2d(3, 2, ceil_mode=True)),
}


def truth(model, x):
    y = model(x)
    g, = torch.autograd.grad((y * torch.randn_like(y)).sum(), model.kept)
    return g.abs().sum((0, 1)) > 0                     # (H, W) entries read


def resolved(index, length):
    return set(range(length)) if index is None else {i % length for i in index if -length <= i < length}


only = sys.argv[1:]
for name, (size, body) in CASES.items():
    if only and not any(o in name for o in only):
        continue
    hw = size if isinstance(size, tuple) else (size, size)
    torch.manual_seed(0)
    x = torch.randn(2, 3, *hw)
    try:
        traced = trace(lambda width: Net(width, body), lambda m: (x,), widths=(4, 8), layouts={"x": "BCHW"},
                       objective=MSE)
    except (FrontendError, Exception) as error:
        print(f"REFUSED  {name}: {type(error).__name__}: {str(error)[:110]}")
        continue
    graph = traced.graph
    stem = next(op.output for op in graph.ops if op.param is not None)
    found = reads(graph)[0][stem]
    live = truth(Net(4, body), x)
    length = live.numel()
    flat = {i for i in range(length) if live.reshape(-1)[i]}
    rows = {i for i in range(hw[0]) if live.any(1)[i]}
    may = resolved(found.may, length)
    must = (resolved(None, length) - resolved(found.missing, length)) if found.must is None else resolved(found.must, length)
    verdicts = []
    for label, lv, n in (("flatHW", flat, length), ("rowsH", rows, hw[0])):
        mayn = resolved(found.may, n)
        mustn = (set(range(n)) - resolved(found.missing, n)) if found.must is None else resolved(found.must, n)
        verdicts.append(f"{label}: unsound_may={sorted(lv - mayn)} unsound_must={sorted(mustn - lv)}")
    ok = "UNSOUND" if all("=[]" not in v.split(" unsound_must")[1] or "may=[]" not in v for v in verdicts) else "ok     "
    print(f"{ok} {name}: read {len(flat)}/{length} must={None if found.must is None else sorted(found.must)} "
          f"may={None if found.may is None else sorted(found.may)} missing={sorted(found.missing)} some={found.some} "
          f"every={found.every} | " + " ; ".join(verdicts))
