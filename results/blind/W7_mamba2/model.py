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


class CausalConv(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, D_CONV))
        self.bias = nn.Parameter(torch.zeros(channels))
        normal_(self.weight, D_CONV)

    def forward(self, x):
        windows = F.pad(x, (0, 0, D_CONV - 1, 0)).unfold(1, D_CONV, 1)
        return (windows * self.weight).sum(-1) + self.bias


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
        self.conv_x = CausalConv(self.inner)
        self.conv_B = CausalConv(D_STATE)
        self.conv_C = CausalConv(D_STATE)
        self.dt_bias = nn.Parameter(torch.empty(self.heads))
        self.A_log = nn.Parameter(torch.empty(self.heads))
        self.D = nn.Parameter(torch.empty(self.inner))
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
        decay = torch.exp(dt * A).repeat_interleave(HEADDIM, dim=-1).unsqueeze(-1).expand(-1, -1, -1, D_STATE)
        write = (dt.repeat_interleave(HEADDIM, dim=-1) * x).unsqueeze(-1)
        write = write * B.unsqueeze(2).expand(-1, -1, self.inner, -1)
        state = write[:, 0]
        states = state.unsqueeze(1)
        for i in range(1, SEQ):
            state = decay[:, i] * state + write[:, i]
            states = torch.cat([states, state.unsqueeze(1)], dim=1)
        return (states * C.unsqueeze(2)).sum(-1)

    def forward(self, u):
        z = self.z_proj(u)
        x = F.silu(self.conv_x(self.x_proj(u)))
        B = F.silu(self.conv_B(self.B_proj(u)))
        C = F.silu(self.conv_C(self.C_proj(u)))
        dt = torch.sigmoid(self.dt_proj(u) + self.dt_bias)
        A = -torch.exp(self.A_log)
        y = self.ssd(x, dt, A, B, C) + x * self.D
        return self.out_proj(self.norm(y, z))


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
        def conv(mod, v):
            out = F.conv1d(v.transpose(1, 2), mod.weight.unsqueeze(1), mod.bias, padding=D_CONV - 1, groups=v.shape[-1])
            return F.silu(out[:, :, :SEQ].transpose(1, 2))

        xs = conv(mixer.conv_x, mixer.x_proj(u))
        assert torch.allclose(xs, F.silu(mixer.conv_x(mixer.x_proj(u))), atol=1e-6)
        B, C = conv(mixer.conv_B, mixer.B_proj(u)), conv(mixer.conv_C, mixer.C_proj(u))
        dt = torch.sigmoid(mixer.dt_proj(u) + mixer.dt_bias)
        A = -torch.exp(mixer.A_log)
        ref = ssd_quadratic(xs.reshape(BATCH, SEQ, mixer.heads, HEADDIM), dt, A, B, C).flatten(2)
        assert torch.allclose(mixer.ssd(xs, dt, A, B, C), ref, atol=1e-5)
    print("loss", loss.item(), "params", sum(p.numel() for p in model.parameters()))
