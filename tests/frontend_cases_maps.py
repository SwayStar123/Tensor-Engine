"""Value-changing elementwise maps from wave 7's Mamba2, VAE and DiT cases, each with an equivalent form the frontend
already traced where one exists."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

AXES = {"width": (32, 64)}
FEATURES, POSITIONS, DT_MIN, DT_MAX = 3, 4, 1e-3, 1e-1


def tokens_example(model):
    return (torch.randn(2, POSITIONS, FEATURES),)


def cancelling_example(model):
    """Tokens whose second half has features (a, -a, 0), which `TiedGated`'s gate maps to exactly 0."""
    x = torch.randn(2, POSITIONS, FEATURES)
    x[:, POSITIONS // 2:, 1] = -x[:, POSITIONS // 2:, 0]
    x[:, POSITIONS // 2:, 2] = 0.0
    return (x,)


# ----- Mamba's decay exp(dt A), dt = softplus(W h + dt_bias), A = -exp(A_log), h an RMSNorm output ------------------

DECAYS = {
    "exp_softplus": lambda s, b, a: torch.exp(-F.softplus(s)),       # A = -1 without its parameter
    "sigmoid": lambda s, b, a: torch.sigmoid(-s),                    # the same function
    "logsigmoid": lambda s, b, a: torch.exp(F.logsigmoid(-s)),       # the same function
    "faithful": lambda s, b, a: torch.exp(F.softplus(s + b) * -torch.exp(a)),
}


def inverse_softplus_dt(n):
    """Mamba's dt_bias: softplus^-1 of dt log-uniform in [DT_MIN, DT_MAX] (a spread init, added: no map of it)."""
    dt = torch.exp(torch.rand(n) * (math.log(DT_MAX) - math.log(DT_MIN)) + math.log(DT_MIN))
    return dt + torch.log(-torch.expm1(-dt))


class Decay(nn.Module):
    """A per-channel decay gating an RMSNorm output; ``a_log`` builds A_log (a constant: a spread is refused)."""

    def __init__(self, width, form, a_log=lambda n: torch.full((n,), math.log(4.0))):
        super().__init__()
        self.form = form
        self.inp = nn.Linear(FEATURES, width, bias=False)
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.dt_proj = nn.Linear(width, width, bias=False)
        self.dt_bias = nn.Parameter(inverse_softplus_dt(width))
        self.A_log = nn.Parameter(a_log(width))
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = self.norm(self.inp(x))
        return self.out(h * DECAYS[self.form](self.dt_proj(h), self.dt_bias, self.A_log))


# ----- SSD's segment decay: exp of a prefix sum of bounded logs over a fixed number of positions ----------------------

class PrefixDecay(nn.Module):
    """``exp(cumsum(-sigmoid(a u)))``, or its equal ``cumprod(exp(-sigmoid(a u)))``."""

    def __init__(self, width, product=False):
        super().__init__()
        self.product = product
        self.a = nn.Linear(FEATURES, 1, bias=False)
        self.x = nn.Linear(FEATURES, width, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        log_decay = -torch.sigmoid(self.a(u))
        decay = torch.cumprod(torch.exp(log_decay), dim=1) if self.product else torch.exp(torch.cumsum(log_decay, 1))
        return self.out(self.x(u) * decay)


def growing_positions_example(model):
    return (torch.randn(2, model.x.out_features // 8, FEATURES),)


# ----- VAE: exp of a log-variance head reading a LayerNorm output ----------------------------------------------------

class LogVariance(nn.Module):
    """``random_gain``: the norm's gain redrawn at random, so its output's mean square is not bounded."""

    def __init__(self, width, random_gain=False):
        super().__init__()
        self.a = nn.Linear(FEATURES, width)
        self.norm = nn.LayerNorm(width)
        if random_gain:
            nn.init.normal_(self.norm.weight)
        self.b = nn.Linear(width, 4)
        self.c = nn.Linear(4, FEATURES)

    def forward(self, x):
        return self.c(torch.exp(self.b(self.norm(self.a(x)))))


class Stacked(nn.Module):
    """``exp(W2 W1 x)``: no norm between the maps, so no law bounds the exponent."""

    def __init__(self, width):
        super().__init__()
        self.a = nn.Linear(FEATURES, width)
        self.b = nn.Linear(width, width)
        self.c = nn.Linear(width, FEATURES)

    def forward(self, x):
        return self.c(torch.exp(self.b(self.a(x))))


NORMALISED_MISUSES = {
    "join": lambda m, h, x: m.norm(h) + m.other(x),
    "product": lambda m, h, x: m.norm(h) * m.other(x),
    "slice": lambda m, h, x: m.norm(h)[..., :h.shape[-1] // 2],
    "positions": lambda m, h, x: m.norm(h).sum(1),
    "group_norm": lambda m, h, x: m.norm(h.transpose(1, 2)).transpose(1, 2),
    "batch_norm": lambda m, h, x: m.norm(h.transpose(1, 2)).transpose(1, 2),
    "tied": lambda m, h, x: m.norm(m.b(m.norm(h))),
}


class Normalised(nn.Module):
    """``exp(b(s))``, s built from an RMSNorm output (a GroupNorm's or BatchNorm's) without the mean-square bound the
    norm gives: ``form`` names how (`NORMALISED_MISUSES`)."""

    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.a = nn.Linear(FEATURES, width)
        self.other = nn.Linear(FEATURES, width)
        self.norm = {"group_norm": nn.GroupNorm(4, width), "batch_norm": nn.BatchNorm1d(width)}.get(form,
                                                                                                    nn.RMSNorm(width))
        self.b = nn.Linear(width // 2 if form == "slice" else width, width if form == "tied" else 4)
        self.c = nn.Linear(width if form == "tied" else 4, FEATURES)

    def forward(self, x):
        return self.c(torch.exp(self.b(NORMALISED_MISUSES[self.form](self, self.a(x), x))))


# ----- DiT's adaLN modulate, spelled with expand_as, expand to runtime sizes and addcmul -----------------------------

MODULATES = {
    "unsqueeze": lambda x, shift, scale: x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1),
    "expand_as": lambda x, shift, scale: (x * (1 + scale.unsqueeze(1)).expand_as(x)
                                          + shift.unsqueeze(1).expand_as(x)),
    "expand": lambda x, shift, scale: (x * (1 + scale.unsqueeze(1)).expand(-1, x.shape[1], -1)
                                       + shift.unsqueeze(1).expand(x.shape[0], x.shape[1], x.shape[2])),
    "addcmul": lambda x, shift, scale: torch.addcmul(shift.unsqueeze(1), x, 1 + scale.unsqueeze(1)),
    "expand_as_read": lambda x, shift, scale: shift.unsqueeze(1).expand_as(x).sum(1, keepdim=True) + x,
}


class Modulate(nn.Module):
    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.inp = nn.Linear(FEATURES, width)
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.cond = nn.Linear(8, 2 * width)
        self.out = nn.Linear(width, 2)

    def forward(self, x, c):
        shift, scale = self.cond(c).chunk(2, dim=1)
        return self.out(MODULATES[self.form](self.norm(self.inp(x)), shift, scale))


def modulate_example(model):
    return torch.randn(2, POSITIONS, FEATURES), torch.randn(2, 8)


# ----- clamps with constant bounds, and log_sigmoid ------------------------------------------------------------------

GATES = {
    "clamp": lambda g: torch.clamp(g, -2.0, 3.0),
    "clip_method": lambda g: g.clip(min=-2.0, max=3.0),
    "hardtanh": lambda g: F.hardtanh(g, -2.0, 3.0),
    "clamp_min": lambda g: g.clamp_min(0.0),
    "relu": lambda g: F.relu(g),
    "clamp_max": lambda g: torch.clamp(g, max=0.0),
    "relu_reflected": lambda g: -F.relu(-g),
    "clamp_min_inf": lambda g: torch.clamp(g, 0.0, float("inf")),   # an infinite bound on its open side is none
    "clamp_min_to_inf": lambda g: g.clamp_min(float("inf")),        # every entry inf
    "clamp_max_to_minus_inf": lambda g: g.clamp_max(-float("inf")),
    "clamp_min_nan": lambda g: g.clamp_min(float("nan")),
    "logsigmoid": lambda g: F.logsigmoid(g),
    "neg_softplus": lambda g: -F.softplus(-g),
    "clamp_tensor": lambda g: torch.clamp(g, min=torch.zeros_like(g)),
    "clamp_min_positive": lambda g: g.clamp_min(0.5),              # rounds x + lo - lo; a constant floor
    "clamp_min_tiny": lambda g: g.clamp_min(2.0 ** -25),           # 0 in float16
    "clamp_max_negative": lambda g: g.clamp_max(-0.5),
    "clamp_min_below_zero": lambda g: g.clamp_min(-0.5),           # the identity on a vanishing input
    "clamp_max_above_zero": lambda g: g.clamp_max(0.5),
    "clamp_unit": lambda g: torch.clamp(g, 0.0, 1.0),
    "hardtanh_default": lambda g: F.hardtanh(g),
    "hardtanh_inplace": lambda g: F.hardtanh(g, -1.0, 1.0, True),
    "hardtanh_module": nn.Hardtanh(inplace=True),
    "clamp_": lambda g: g.clamp_(-1.0, 1.0),
    "clip_": lambda g: g.clip_(min=0.0),
    "clamp_min_": lambda g: g.clamp_min_(0.0),
    "clamp_max_": lambda g: g.clamp_max_(0.0),
    "clamp_read": lambda g: g.clamp_(-1.0, 1.0) + g,           # the write seen by another reader of g
    "hardtanh_read": lambda g: F.hardtanh(g, -1.0, 1.0, True) + g,
}


class Gated(nn.Module):
    def __init__(self, width, form):
        super().__init__()
        self.map = GATES[form]
        self.inp = nn.Linear(FEATURES, width, bias=False)
        self.gate = nn.Linear(FEATURES, width, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.out(self.inp(x) * self.map(self.gate(x)))


class VanishingGate(nn.Module):
    """A gate clamp(z / width, 0, 1): below its cap it keeps z / width's width^-1 scale."""
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.inp = nn.Linear(FEATURES, width, bias=False)
        self.gate = nn.Linear(FEATURES, width, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.out(self.inp(x) * torch.clamp(self.gate(x) / self.width, 0.0, 1.0))


class TiedGated(Gated):
    """`Gated` whose gate reads its first two features with equal weights."""
    def __init__(self, width, form):
        super().__init__(width, form)
        with torch.no_grad():
            self.gate.weight[:, 1] = self.gate.weight[:, 0]


# ----- a clamp of token ids: a fixed relabel of ids, the identity on ids inside the vocabulary ----------------------

VOCAB = 16
ID_CLAMPS = {
    "clamp": lambda t: t.clamp(0, VOCAB - 1),
    "clamp_keywords": lambda t: t.clamp(min=0).clamp(max=VOCAB - 1),
    "clip_functional": lambda t: torch.clamp_max(torch.clip(t, min=0), VOCAB - 1),
    "plain": lambda t: t,
}


def out_of_range_ids_example(model):
    return (torch.randint(-4, VOCAB + 4, (2, POSITIONS)),)


def ids_example(model):
    return (torch.randint(0, VOCAB, (2, POSITIONS)),)


class ClampedIds(nn.Module):
    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.emb = nn.Embedding(VOCAB, width)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, t):
        return self.out(self.emb(ID_CLAMPS[self.form](t)))
