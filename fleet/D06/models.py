"""F200-D06 models: parameter sharing and reparametrisation, each beside an untied / explicit spelling."""
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrizations, parametrize

V, IN, OUT = 16, 8, 2
x, y = torch.randn(32, IN), torch.randn(32, OUT)
ids = torch.randint(0, V, (32, 6))
xe = lambda m: (x,)
ide = lambda m: (ids,)


class TiedLM(nn.Module):
    def __init__(self, width, tied=True, explicit=False):
        super().__init__()
        self.emb = nn.Embedding(V, width)
        self.fc = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, V, bias=False)
        self.explicit = explicit
        if tied:
            self.head.weight = self.emb.weight

    def forward(self, i):
        h = torch.tanh(self.fc(self.emb(i)))
        return F.linear(h, self.emb.weight) if self.explicit else self.head(h)


class Transposed(nn.Module):
    """W and W^T: a tied autoencoder (kind 'io'), or a hidden square matrix read both ways (kind 'hidden')."""
    def __init__(self, width, kind="io", tied=True):
        super().__init__()
        self.kind = kind
        self.inp = nn.Linear(IN, width, bias=False)
        self.w = nn.Parameter(torch.randn(width, IN if kind == "io" else width) / width ** 0.5)
        shape = (IN, width) if kind == "io" else (width, width)
        self.w2 = None if tied else nn.Parameter(torch.randn(*shape) / width ** 0.5)
        self.out = nn.Linear(IN if kind == "io" else width, OUT, bias=False)

    def forward(self, x):
        back = self.w.t() if self.w2 is None else self.w2
        if self.kind == "io":
            return self.out(F.linear(torch.tanh(F.linear(x, self.w)), back))
        h = torch.tanh(self.inp(x))
        return self.out(torch.tanh(F.linear(torch.tanh(F.linear(h, self.w)), back)))


class Twice(nn.Module):
    """One module called at two depths, beside two modules."""
    def __init__(self, width, tied=True, explicit=False):
        super().__init__()
        self.inp = nn.Linear(IN, width, bias=False)
        self.fc = nn.Linear(width, width, bias=False)
        self.fc2 = self.fc if tied else nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, OUT, bias=False)
        self.explicit = explicit

    def forward(self, x):
        h = torch.tanh(self.inp(x))
        if self.explicit:
            return self.out(torch.tanh(F.linear(torch.tanh(F.linear(h, self.fc.weight)), self.fc.weight)))
        return self.out(torch.tanh(self.fc2(torch.tanh(self.fc(h)))))


class Reparam(nn.Module):
    """torch.nn.utils parametrizations of the hidden layer, new and legacy APIs, and hand spellings."""
    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        self.inp = nn.Linear(IN, width, bias=False)
        self.fc = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, OUT, bias=False)
        if kind == "weight_norm":
            parametrizations.weight_norm(self.fc)
        elif kind == "orthogonal":
            parametrizations.orthogonal(self.fc)
        elif kind == "spectral_norm":
            parametrizations.spectral_norm(self.fc)
        elif kind == "legacy_weight_norm":
            torch.nn.utils.weight_norm(self.fc)
        elif kind == "legacy_spectral_norm":
            torch.nn.utils.spectral_norm(self.fc)
        elif kind == "custom":
            class Sym(nn.Module):
                def forward(self, w):
                    return (w + w.t()) / 2
            parametrize.register_parametrization(self.fc, "weight", Sym())
        elif kind == "hand_weight_norm":
            self.g = nn.Parameter(torch.ones(width, 1))

    def forward(self, x):
        h = torch.tanh(self.inp(x))
        if self.kind == "hand_weight_norm":
            v = self.fc.weight
            h = F.linear(h, self.g * v / v.norm(dim=1, keepdim=True))
        elif self.kind == "hand_sym":
            h = F.linear(h, (self.fc.weight + self.fc.weight.t()) / 2)
        else:
            h = self.fc(h)
        return self.out(torch.tanh(h))


class LoRA(nn.Module):
    """A frozen base plus B A (B zero) at rank r; 'merged' spells the same function as one weight W + s B A."""
    def __init__(self, width, rank=2, spelling="adapter", frozen=True, alpha=4.0, rank_scales=False):
        super().__init__()
        r = max(width // 2, 1) if rank_scales else rank
        self.spelling, self.s = spelling, alpha / r
        self.inp = nn.Linear(IN, width, bias=False)
        self.base = nn.Linear(width, width, bias=False)
        self.A = nn.Linear(width, r, bias=False)
        self.B = nn.Linear(r, width, bias=False)
        nn.init.zeros_(self.B.weight)
        self.out = nn.Linear(width, OUT, bias=False)
        if frozen:
            self.base.weight.requires_grad_(False)

    def forward(self, x):
        h = torch.tanh(self.inp(x))
        if self.spelling == "adapter":
            h = self.base(h) + self.s * self.B(self.A(h))
        else:
            h = F.linear(h, self.base.weight + self.s * (self.B.weight @ self.A.weight))
        return self.out(torch.tanh(h))


class Frozen(nn.Module):
    """Partially frozen MLP. how: 'flag' (requires_grad False), 'detach', 'no_grad', 'hook' (grad zeroed by a hook),
    'rows' (half the rows' gradient masked by a hook), 'slice' (half the rows read detached), 'none'."""
    def __init__(self, width, how="flag", which="fc"):
        super().__init__()
        self.how, self.which = how, which
        self.inp = nn.Linear(IN, width, bias=False)
        self.fc = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, OUT, bias=False)
        target = getattr(self, which).weight
        if how == "flag":
            target.requires_grad_(False)
        elif how == "hook":
            target.register_hook(torch.zeros_like)
        elif how == "rows":
            mask = torch.zeros_like(target)
            mask[: width // 2] = 1
            target.register_hook(lambda g: g * mask)

    def weight(self, name):
        w = getattr(self, name).weight
        if name != self.which:
            return w
        if self.how == "detach":
            return w.detach()
        if self.how == "slice":
            half = w.shape[0] // 2
            return torch.cat([w[:half], w[half:].detach()])
        return w

    def forward(self, x):
        h = torch.tanh(F.linear(x, self.weight("inp")))
        if self.how == "no_grad" and self.which == "fc":
            with torch.no_grad():
                z = F.linear(h, self.fc.weight)
        else:
            z = F.linear(h, self.weight("fc"))
        return F.linear(torch.tanh(z), self.weight("out"))


def case(label, build, example=xe, layouts=None, **kw):
    return dict(label=label, build=build, example=example, layouts=layouts or {"x": "BF"}, **kw)


from tensor_engine import CROSS_ENTROPY
lm = dict(example=ide, layouts={"i": "BT"}, objective=None)
P = lambda cls, **k: (lambda width: cls(width, **k))
CASES = [
    case("tied_lm", P(TiedLM), **lm), case("tied_lm_explicit", P(TiedLM, explicit=True), **lm),
    case("untied_lm", P(TiedLM, tied=False), **lm),
    case("wwt_io", P(Transposed)), case("wwt_io_untied", P(Transposed, tied=False)),
    case("wwt_hidden", P(Transposed, kind="hidden")), case("wwt_hidden_untied", P(Transposed, kind="hidden", tied=False)),
    case("twice", P(Twice)), case("twice_explicit", P(Twice, explicit=True)), case("twice_untied", P(Twice, tied=False)),
    *[case(f"reparam_{k}", P(Reparam, kind=k)) for k in ("weight_norm", "orthogonal", "spectral_norm",
      "legacy_weight_norm", "legacy_spectral_norm", "custom", "hand_weight_norm", "hand_sym", "plain")],
    case("lora", P(LoRA)), case("lora_merged", P(LoRA, spelling="merged")),
    case("lora_unfrozen", P(LoRA, frozen=False)), case("lora_rankscales", P(LoRA, rank_scales=True)),
    case("lora_rankscales_merged", P(LoRA, rank_scales=True, spelling="merged")),
    *[case(f"frozen_{h}_{w}", P(Frozen, how=h, which=w)) for h, w in (("none", "fc"), ("flag", "fc"), ("detach", "fc"),
      ("no_grad", "fc"), ("hook", "fc"), ("rows", "fc"), ("slice", "fc"), ("flag", "inp"), ("flag", "out"),
      ("detach", "out"))],
]
for c in CASES:
    if c.get("objective", 0) is None:
        c["objective"] = CROSS_ENTROPY


class SharedDepth(nn.Module):
    """ALBERT-style: one residual block applied `depth` times ('loop'), or a ModuleList repeating it ('list')."""
    def __init__(self, width, depth=1, how="loop"):
        super().__init__()
        self.inp = nn.Linear(IN, width, bias=False)
        block = nn.Linear(width, width, bias=False)
        self.depth = depth
        self.blocks = nn.ModuleList([block] * depth) if how == "list" else nn.ModuleList([block])
        self.out = nn.Linear(width, OUT, bias=False)

    def forward(self, x):
        h = self.inp(x)
        for k in range(self.depth):
            h = h + torch.tanh(self.blocks[k % len(self.blocks)](h))
        return self.out(h)


class ScaledTied(TiedLM):
    """Tied embedding read through sqrt(width) (the transformer convention)."""
    def forward(self, i):
        h = torch.tanh(self.fc(self.emb(i) * self.fc.in_features ** 0.5))
        return self.head(h)


class DirectTied(nn.Module):
    """logits = E^T E[ids]: the tied weight meets itself with no layer between (diagonal LLN, off-diagonal CLT)."""
    def __init__(self, width, tied=True):
        super().__init__()
        self.emb = nn.Embedding(V, width)
        self.head = nn.Linear(width, V, bias=False)
        if tied:
            self.head.weight = self.emb.weight

    def forward(self, i):
        return self.head(self.emb(i))


depth = dict(widths=None, conf=False)
CASES2 = [
    dict(label="shared_depth_loop", build=lambda width=4, depth=1: SharedDepth(width, depth), example=xe,
         layouts={"x": "BF"}, axes={"width": (4, 8), "depth": (1, 2)}, **depth),
    dict(label="shared_depth_list", build=lambda width=4, depth=1: SharedDepth(width, depth, "list"), example=xe,
         layouts={"x": "BF"}, axes={"width": (4, 8), "depth": (1, 2)}, **depth),
    case("shared_fixed3", lambda width: SharedDepth(width, 3)),
    case("scaled_tied", P(ScaledTied), **lm), case("direct_tied", P(DirectTied), **lm),
    case("direct_untied", P(DirectTied, tied=False), **lm),
    case("tied_lm_sgd", P(TiedLM), opt="sgd", **lm), case("untied_lm_sgd", P(TiedLM, tied=False), opt="sgd", **lm),
]
for c in CASES2:
    if c.get("objective", 0) is None:
        c["objective"] = CROSS_ENTROPY
