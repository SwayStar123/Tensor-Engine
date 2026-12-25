"""Channel x resolution axes, zero-init variants, conv bias before BN. Usage: python p06_res.py <case>"""
import sys
from harness import *
from models import *
from torchvision.models import resnet

class R(nn.Module):
    def __init__(self, width, res, head="mean", stem="conv"):
        super().__init__()
        self.res, self.head = res, head
        self.stem = nn.Conv2d(3, width, 3, padding=1, bias=False) if stem == "conv" else nn.Conv2d(3, width, 2, stride=2, bias=False)
        self.bn = nn.BatchNorm2d(width)
        self.conv = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.fc = nn.Linear(width, 3)
    def forward(self, x):
        x = torch.relu(self.bn(self.stem(x)))
        x = x + torch.relu(self.conv(x))
        if self.head == "mean": x = x.mean((2, 3))
        elif self.head == "sum": x = x.sum((2, 3))
        elif self.head == "max": x = x.amax((2, 3))
        elif self.head == "pool": x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)

C = sys.argv[1]
ex = lambda m: (torch.randn(4, 3, m.res, m.res),)
if C == "res":
    for head in ("mean", "pool", "sum", "max"):
        r = run(lambda width, res: R(width, res, head), ex, widths=None, axes={"width": (8, 16), "res": (4, 8)})
        report(f"width x res, head={head}", r)
        if r[0] == "answered":
            print(format_stated(r[3].stated)[:1500])
if C == "zero":
    def tv(zero): return lambda w: resnet.ResNet(resnet.BasicBlock, [1, 1], num_classes=3, width_per_group=w, zero_init_residual=zero)
    a, b = run(tv(False), IMG(32)), run(tv(True), IMG(32))
    report("tv basic", a)
    report("tv basic zero_init_residual", b)
    compare("zero_init_residual (init differs; informational)", a, b)
    report("convnext ls=0", run(lambda w: ConvNeXt(w, ls=0.0), IMG(8)))
if C == "bias":
    class B(nn.Module):
        def __init__(self, w, bias):
            super().__init__()
            self.stem = nn.Conv2d(3, w, 3, padding=1, bias=bias)
            self.bn = nn.BatchNorm2d(w)
            self.conv = nn.Conv2d(w, w, 3, padding=1, bias=bias)
            self.bn2 = nn.BatchNorm2d(w)
            self.fc = nn.Linear(w, 3)
        def forward(self, x):
            x = torch.relu(self.bn(self.stem(x)))
            return self.fc(torch.relu(self.bn2(self.conv(x))).mean((2, 3)))
    for mode in ("train", "eval"):
        r = run((lambda w: B(w, True)) if mode == "train" else (lambda w: B(w, True).eval()), IMG(8))
        report(f"conv bias before BN [{mode}]", r)
        if r[0] == "answered":
            from tensor_engine import lint
            try:
                print("lint:", [(f.kind, f.params, f.reason[:100]) for f in lint(r[2], derivation=r[3])])
            except Exception as e:
                print("lint raised", type(e).__name__, str(e)[:200])
