import math

import torch
from torch import nn
import torch.nn.functional as F

FEATURES = 3
TARGETS = 2
SEQ = 8
BATCH = 2
D_STATE = 8
HEADDIM = 16
EXPAND = 2
D_CONV = 4
DT_MIN = 1e-3
DT_MAX = 1e-1
A_INIT = 4.0
NORM_EPS = 1e-5


def normal_(weight, fan_in):
    nn.init.normal_(weight, mean=0.0, std=fan_in ** -0.5)


def causal_conv(channels):
    conv = nn.Conv1d(channels, channels, D_CONV, groups=channels, padding=D_CONV - 1, bias=True)
    normal_(conv.weight, D_CONV)
    nn.init.zeros_(conv.bias)
    return conv


class GatedRMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, y, z):
        return F.rms_norm(y * F.silu(z), (y.shape[-1],), self.weight, NORM_EPS)


class Mixer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inner = EXPAND * width
        self.heads = self.inner // HEADDIM
        self.z_proj = nn.Linear(width, self.inner, bias=False)
        self.x_proj = nn.Linear(width, self.inner, bias=False)
        self.B_proj = nn.Linear(width, D_STATE, bias=False)
        self.C_proj = nn.Linear(width, D_STATE, bias=False)
        self.dt_proj = nn.Linear(width, self.heads, bias=False)
        self.conv_x = causal_conv(self.inner)
        self.conv_B = causal_conv(D_STATE)
        self.conv_C = causal_conv(D_STATE)
        self.dt_bias = nn.Parameter(torch.empty(self.heads))
        self.A_log = nn.Parameter(torch.empty(self.heads))
        self.D = nn.Parameter(torch.empty(self.heads))
        self.norm = GatedRMSNorm(self.inner)
        self.out_proj = nn.Linear(self.inner, width, bias=False)

        for proj in (self.z_proj, self.x_proj, self.B_proj, self.C_proj, self.dt_proj):
            normal_(proj.weight, width)
        with torch.no_grad():
            dt = torch.exp(torch.rand(self.heads) * (math.log(DT_MAX) - math.log(DT_MIN)) + math.log(DT_MIN))
            self.dt_bias.copy_(torch.log(dt) - torch.log1p(-dt))
            self.A_log.fill_(math.log(A_INIT))
            self.D.fill_(1.0)
        normal_(self.out_proj.weight, self.inner)

    def ssd(self, x, dt, A, B, C):
        dA = torch.exp(dt * A)
        state = (dt[:, 0].unsqueeze(-1) * x[:, 0]).unsqueeze(-1) * B[:, 0].unsqueeze(1).unsqueeze(1)
        ys = [(state * C[:, 0].unsqueeze(1).unsqueeze(1)).sum(-1)]
        for i in range(1, SEQ):
            write = (dt[:, i].unsqueeze(-1) * x[:, i]).unsqueeze(-1) * B[:, i].unsqueeze(1).unsqueeze(1)
            state = dA[:, i].unsqueeze(-1).unsqueeze(-1) * state + write
            ys.append((state * C[:, i].unsqueeze(1).unsqueeze(1)).sum(-1))
        return torch.stack(ys, dim=1)

    def forward(self, u):
        seqlen = u.shape[1]
        z = self.z_proj(u)
        x = F.silu(self.conv_x(self.x_proj(u).transpose(1, 2))[:, :, :seqlen].transpose(1, 2))
        B = F.silu(self.conv_B(self.B_proj(u).transpose(1, 2))[:, :, :seqlen].transpose(1, 2))
        C = F.silu(self.conv_C(self.C_proj(u).transpose(1, 2))[:, :, :seqlen].transpose(1, 2))
        dt = torch.sigmoid(self.dt_proj(u) + self.dt_bias)
        A = -torch.exp(self.A_log)
        x = x.reshape(x.shape[0], seqlen, self.heads, HEADDIM)
        y = self.ssd(x, dt, A, B, C) + x * self.D.unsqueeze(-1)
        y = self.norm(y.reshape(y.shape[0], seqlen, self.inner), z)
        return self.out_proj(y)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=NORM_EPS)
        self.mixer = Mixer(width)

    def forward(self, h):
        return h + self.mixer(self.norm(h))


class Model(nn.Module):
    def __init__(self, width=64, depth=2):
        super().__init__()
        self.encoder = nn.Linear(FEATURES, width, bias=True)
        self.blocks = nn.ModuleList([Block(width) for _ in range(depth)])
        self.norm_f = nn.RMSNorm(width, eps=NORM_EPS)
        self.head = nn.Linear(width, TARGETS, bias=True)
        normal_(self.encoder.weight, FEATURES)
        nn.init.zeros_(self.encoder.bias)
        normal_(self.head.weight, width)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = self.encoder(x)
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm_f(h))


def ssd_quadratic(x, dt, A, B, C):
    """Reference: the same scan as one masked quadratic form (Mamba-2's SSD dual), for the smoke test."""
    cs = torch.cumsum(dt * A, dim=1).transpose(1, 2)
    seg = cs.unsqueeze(-1) - cs.unsqueeze(-2)
    mask = torch.tril(torch.ones(SEQ, SEQ, dtype=torch.bool))
    L = torch.exp(seg.masked_fill(~mask, -torch.inf))
    return torch.einsum("bln,bsn,bhls,bsh,bshp->blhp", C, B, L, dt, x)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=64, depth=2)
    x = torch.randn(BATCH, SEQ, FEATURES)
    target = torch.randn(BATCH, SEQ, TARGETS)
    loss = F.mse_loss(model(x), target)
    loss.backward()
    mixer = model.blocks[0].mixer
    with torch.no_grad():
        u = torch.randn(BATCH, SEQ, mixer.inner // EXPAND)
        conv = lambda mod, v: F.silu(mod(v.transpose(1, 2))[:, :, :SEQ].transpose(1, 2))
        xs = conv(mixer.conv_x, mixer.x_proj(u)).reshape(BATCH, SEQ, mixer.heads, HEADDIM)
        B, C = conv(mixer.conv_B, mixer.B_proj(u)), conv(mixer.conv_C, mixer.C_proj(u))
        dt = torch.sigmoid(mixer.dt_proj(u) + mixer.dt_bias)
        A = -torch.exp(mixer.A_log)
        assert torch.allclose(mixer.ssd(xs, dt, A, B, C), ssd_quadratic(xs, dt, A, B, C), atol=1e-5)
    print("loss", loss.item(), "params", sum(p.numel() for p in model.parameters()))
