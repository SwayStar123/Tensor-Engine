"""Third batch: frozen BN, stochastic depth, strides/padding, scalar spellings, sharing, depth x layer scale. Usage: python p07_last.py <group>"""
import sys, math
from harness import *
from models import *
from torchvision.ops import StochasticDepth, FrozenBatchNorm2d

G = sys.argv[1]

class Net(nn.Module):
    def __init__(self, w, spell):
        super().__init__()
        self.s = spell
        self.stem = nn.Conv2d(3, w, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(w)
        if spell == "frozen_tv": self.bn = FrozenBatchNorm2d(w)
        if spell == "frozen_eval": self.bn.eval()
        if spell == "noaffine": self.bn = nn.BatchNorm2d(w, affine=False)
        pm = "circular" if spell == "circular" else "zeros"
        pad = 0 if spell in ("zeropad", "fpad") else 1
        stride = 2 if spell == "stride2" else 1
        self.conv = nn.Conv2d(w, w, 3, padding=pad, stride=stride, padding_mode=pm, bias=False)
        self.conv2 = nn.Conv2d(w, w, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(w)
        self.sd = StochasticDepth(0.2 if spell == "sd" else 0.0, "row")
        self.do = nn.Dropout2d(0.2) if spell == "drop2d" else nn.Dropout(0.2) if spell == "drop" else nn.Identity()
        self.fc = nn.Linear(w, 3)
    def train(self, mode=True):
        super().train(mode)
        if self.s == "frozen_eval": self.bn.eval()
        return self
    def forward(self, x):
        s = self.s
        x = torch.relu(self.bn(self.stem(x)))
        if s == "zeropad": y = self.conv(nn.functional.pad(x, (1, 1, 1, 1)))
        elif s == "fpad": y = self.conv(nn.ZeroPad2d(1)(x))
        elif s == "stride_pool": y = F.max_pool2d(self.conv(x), 1, 2)
        else: y = self.conv(x)
        if s in ("stride2", "stride_pool"):
            x = F.avg_pool2d(x, 1, 2)
        y = torch.relu(y)
        f = self.do(self.bn2(self.conv2 if s != "shared" else self.conv)(y)) if False else self.do(self.bn2((self.conv if s == "shared" else self.conv2)(y)))
        if s == "half": x = x + 0.5 * f
        elif s == "half_div": x = x + f / 2
        elif s == "half_mul_r": x = x + f * 0.5
        elif s == "half_param": x = x + f * torch.tensor(0.5)
        elif s == "rsqrt2": x = (x + f) / math.sqrt(2)
        elif s == "rsqrt2_mul": x = (x + f) * (2 ** -0.5)
        elif s == "rsqrt2_dist": x = x / math.sqrt(2) + f / math.sqrt(2)
        else: x = x + self.sd(f)
        return self.fc(x.mean((2, 3)))

PAIRS = {
    "bn": [("plain", "frozen_eval"), ("frozen_eval", "frozen_tv"), ("plain", "noaffine")],
    "pad": [("plain", "zeropad"), ("plain", "fpad"), ("plain", "circular"), ("stride2", "stride_pool")],
    "scalar": [("half", "half_div"), ("half", "half_mul_r"), ("half", "half_param"), ("rsqrt2", "rsqrt2_mul"), ("rsqrt2", "rsqrt2_dist")],
    "reg": [("plain", "sd"), ("plain", "drop2d"), ("plain", "drop"), ("plain", "shared")],
}
if G in PAIRS:
    cache = {}
    def get(s):
        if s not in cache:
            cache[s] = run(lambda w: Net(w, s), IMG(8))
            report(s, cache[s])
        return cache[s]
    for a, b in PAIRS[G]:
        compare(f"{a} vs {b}", get(a), get(b))
if G == "depth":
    class Deep(nn.Module):
        def __init__(self, width, depth, ls):
            super().__init__()
            self.stem = nn.Conv2d(3, width, 2, stride=2)
            self.blocks = nn.Sequential(*[CNBlock(width, ls=ls) for _ in range(depth)])
            self.norm = nn.LayerNorm(width)
            self.fc = nn.Linear(width, 3)
        def forward(self, x):
            return self.fc(self.norm(self.blocks(self.stem(x)).mean((-2, -1))))
    for ls in (None, 1e-6, 1.0):
        r = run(lambda width, depth: Deep(width, depth, ls), IMG(8), widths=None, axes={"width": (8, 16), "depth": (1, 2)})
        report(f"convnext width x depth ls={ls}", r)
        if r[0] == "answered":
            print("factors:", r[3].factors)
