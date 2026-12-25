"""Second batch of respellings on answered paths. Usage: python p04_more.py <group>"""
import sys, math
from harness import *
from models import *

G = sys.argv[1]

class Net(nn.Module):
    """stem conv + BN + relu, one body module, global mean, fc."""
    def __init__(self, width, body, classes=3, res_in=False):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(width)
        self.body = body(width)
        self.fc = nn.Linear(width, classes)
    def forward(self, x):
        return self.fc(self.body(torch.relu(self.bn(self.stem(x)))).mean((2, 3)))

class Act(nn.Module):
    def __init__(self, c, spell):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)
        self.spell = spell
    def forward(self, x):
        y = self.conv(x)
        s = self.spell
        if s == "silu": y = F.silu(y)
        elif s == "silu_mul": y = y * torch.sigmoid(y)
        elif s == "hswish": y = F.hardswish(y)
        elif s == "hswish_mul": y = y * F.relu6(y + 3) / 6
        elif s == "hsig": y = y * F.hardsigmoid(y)
        elif s == "gelu": y = F.gelu(y)
        elif s == "gelu_erf": y = y * 0.5 * (1 + torch.erf(y / math.sqrt(2)))
        elif s == "relu": y = F.relu(y)
        elif s == "relu_clamp": y = y.clamp(min=0)
        elif s == "relu_max": y = torch.maximum(y, torch.zeros_like(y))
        elif s == "relu_abs": y = (y + y.abs()) / 2
        elif s == "relu_mul": y = y * (y > 0)
        elif s == "relu6": y = F.relu6(y)
        elif s == "relu6_clamp": y = y.clamp(0, 6)
        elif s == "relu6_ht": y = F.hardtanh(y, 0, 6)
        elif s == "mish": y = F.mish(y)
        elif s == "mish_mul": y = y * torch.tanh(F.softplus(y))
        return x + self.conv2(y)

class Norm(nn.Module):
    def __init__(self, c, spell):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)
        self.spell = spell
        if spell == "gn_c": self.n = nn.GroupNorm(c, c)
        elif spell == "in": self.n = nn.InstanceNorm2d(c, affine=True)
        elif spell == "gn_1": self.n = nn.GroupNorm(1, c)
        elif spell == "gn_4": self.n = nn.GroupNorm(4, c)
        elif spell == "gn_q": self.n = nn.GroupNorm(c // 4, c)
        elif spell == "bn": self.n = nn.BatchNorm2d(c)
        elif spell == "bn_nostat": self.n = nn.BatchNorm2d(c, track_running_stats=False)
        elif spell == "bn_mom": self.n = nn.BatchNorm2d(c, momentum=None)
        elif spell == "ln2d": self.n = LayerNorm2d(c)
        elif spell == "ln2d_gn_like":
            self.n = nn.GroupNorm(1, c)
    def forward(self, x):
        return x + torch.relu(self.n(self.conv(x)))

class Grouped(nn.Module):
    """Conv2d(groups=2) against two convs on channel halves, concatenated."""
    def __init__(self, c, spell):
        super().__init__()
        self.spell = spell
        if spell == "groups":
            self.conv = nn.Conv2d(c, c, 3, padding=1, groups=2, bias=False)
        else:
            self.a = nn.Conv2d(c // 2, c // 2, 3, padding=1, bias=False)
            self.b = nn.Conv2d(c // 2, c // 2, 3, padding=1, bias=False)
        self.out = nn.Conv2d(c, c, 1, bias=False)
    def forward(self, x):
        if self.spell == "groups":
            y = self.conv(x)
        elif self.spell == "chunk":
            xa, xb = x.chunk(2, 1)
            y = torch.cat((self.a(xa), self.b(xb)), 1)
        elif self.spell == "slice":
            h = x.shape[1] // 2
            y = torch.cat((self.a(x[:, :h]), self.b(x[:, h:])), 1)
        elif self.spell == "split":
            xa, xb = torch.split(x, x.shape[1] // 2, 1)
            y = torch.cat((self.a(xa), self.b(xb)), 1)
        return x + self.out(torch.relu(y))

class Dense(nn.Module):
    """DenseNet-style: conv over cat([x, f(x)]) against the two halves' convs, summed."""
    def __init__(self, c, spell):
        super().__init__()
        self.spell = spell
        self.f = nn.Conv2d(c, c, 3, padding=1, bias=False)
        if spell == "cat":
            self.g = nn.Conv2d(2 * c, c, 1, bias=False)
        else:
            self.ga = nn.Conv2d(c, c, 1, bias=False)
            self.gb = nn.Conv2d(c, c, 1, bias=False)
    def forward(self, x):
        y = torch.relu(self.f(x))
        if self.spell == "cat":
            return self.g(torch.cat((x, y), 1))
        return self.ga(x) + self.gb(y)

class Pool(nn.Module):
    def __init__(self, c, spell):
        super().__init__()
        self.spell = spell
        self.conv = nn.Conv2d(c, c, 3, padding=1)
    def forward(self, x):
        y = torch.relu(self.conv(x))
        s = self.spell
        b, c, h, w = y.shape
        if s == "avg2": return F.avg_pool2d(y, 2)
        if s == "avg2_adaptive": return F.adaptive_avg_pool2d(y, (4, 4))
        if s == "avg2_view": return y.view(b, c, 4, 2, 4, 2).mean((3, 5))
        if s == "avg2_interp": return F.interpolate(y, scale_factor=0.5, mode="area")
        if s == "max2": return F.max_pool2d(y, 2)
        if s == "max2_adaptive": return F.adaptive_max_pool2d(y, (4, 4))
        if s == "max2_view": return y.view(b, c, 4, 2, 4, 2).amax((3, 5))
        if s == "stride": return y[:, :, ::2, ::2]
        if s == "stride_pool1": return F.max_pool2d(y, 1, 2)
        if s == "stride_avg1": return F.avg_pool2d(y, 1, 2)

class Gate(nn.Module):
    """SE variants."""
    def __init__(self, c, spell):
        super().__init__()
        self.spell = spell
        r = 4 if spell == "fixed_rd" else c // 4
        self.fc1, self.fc2 = nn.Conv2d(c, r, 1), nn.Conv2d(r, c, 1)
    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = self.fc2(torch.relu(self.fc1(s)))
        sp = self.spell
        if sp in ("sigmoid", "fixed_rd"): g = torch.sigmoid(s)
        elif sp == "sigmoid_exp": g = 1 / (1 + torch.exp(-s))
        elif sp == "sigmoid_tanh": g = 0.5 * (torch.tanh(s / 2) + 1)
        elif sp == "hsig": g = F.hardsigmoid(s)
        elif sp == "hsig_relu6": g = F.relu6(s + 3) / 6
        elif sp == "softmax2": g = torch.softmax(torch.stack((s, torch.zeros_like(s))), 0)[0]
        return x * g

def net(body, spell, **kw):
    return lambda w: Net(w, lambda c: body(c, spell), **kw)

PAIRS = {
    "act": (Act, [("silu", "silu_mul"), ("hswish", "hswish_mul"), ("hswish", "hsig"), ("gelu", "gelu_erf"), ("relu", "relu_clamp"),
                  ("relu", "relu_max"), ("relu", "relu_abs"), ("relu", "relu_mul"), ("relu6", "relu6_clamp"), ("relu6", "relu6_ht"), ("mish", "mish_mul")]),
    "norm": (Norm, [("gn_c", "in"), ("bn", "bn_nostat"), ("bn", "bn_mom"), ("gn_1", "gn_4"), ("gn_1", "gn_q"), ("gn_1", "ln2d")]),
    "group": (Grouped, [("groups", "chunk"), ("groups", "slice"), ("groups", "split")]),
    "dense": (Dense, [("cat", "sum")]),
    "pool": (Pool, [("avg2", "avg2_adaptive"), ("avg2", "avg2_view"), ("avg2", "avg2_interp"), ("max2", "max2_adaptive"), ("max2", "max2_view"),
                    ("stride", "stride_pool1"), ("stride", "stride_avg1")]),
    "gate": (Gate, [("sigmoid", "sigmoid_exp"), ("sigmoid", "sigmoid_tanh"), ("hsig", "hsig_relu6"), ("sigmoid", "softmax2"), ("sigmoid", "fixed_rd")]),
}
body, pairs = PAIRS[G]
cache = {}
def get(s):
    if s not in cache:
        cache[s] = run(net(body, s), IMG(8))
        report(f"{G}:{s}", cache[s])
    return cache[s]
ren = lambda n: n
if G == "group":
    ren = None
for a, b in pairs:
    ra, rb = get(a), get(b)
    if G in ("group", "dense"):
        print(f"### {a} vs {b}: {ra[0]} vs {rb[0]} (tables printed above; weights are split, compare by eye)")
        continue
    compare(f"{G}: {a} vs {b}", ra, rb)
