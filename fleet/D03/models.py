"""F200-D03 tiny diffusion architectures in plain PyTorch."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoid(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)


class TimeMLP32(nn.Module):
    """Finding 1 repro: the usual float32-pinned sinusoid (as diffusers' get_timestep_embedding)."""
    def __init__(self, width, freq=16):
        super().__init__()
        self.freq = freq
        self.fc1 = nn.Linear(freq, width)
        self.fc2 = nn.Linear(width, width)

    def forward(self, t):
        return self.fc2(F.silu(self.fc1(sinusoid(t, self.freq).to(self.fc1.weight.dtype))))


class TimeMLP(nn.Module):
    """Frequencies as a buffer, so the sinusoid follows the module's dtype."""
    def __init__(self, width, freq=16):
        super().__init__()
        half = freq // 2
        self.register_buffer("freqs", torch.exp(-math.log(10000.0) * torch.arange(half) / half))
        self.fc1 = nn.Linear(freq, width)
        self.fc2 = nn.Linear(width, width)

    def forward(self, t):
        args = t[:, None] * self.freqs[None]
        return self.fc2(F.silu(self.fc1(torch.cat([args.sin(), args.cos()], dim=-1))))


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim, groups=4):
        super().__init__()
        self.n1 = nn.GroupNorm(groups, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(groups, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(temb)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return self.skip(x) + h


class UNet(nn.Module):
    """Two-level UNet: GroupNorm res blocks, concat skips, timestep added per block."""
    def __init__(self, width):
        super().__init__()
        w = width
        self.time = TimeMLP(w)
        self.stem = nn.Conv2d(3, w, 3, padding=1)
        self.d1 = ResBlock(w, w, w)
        self.down = nn.Conv2d(w, 2 * w, 3, stride=2, padding=1)
        self.mid = ResBlock(2 * w, 2 * w, w)
        self.up = nn.ConvTranspose2d(2 * w, w, 2, stride=2)
        self.u1 = ResBlock(2 * w, w, w)
        self.no = nn.GroupNorm(4, w)
        self.out = nn.Conv2d(w, 3, 3, padding=1)

    def forward(self, x, t):
        temb = self.time(t)
        h0 = self.stem(x)
        h1 = self.d1(h0, temb)
        m = self.mid(self.down(h1), temb)
        u = self.u1(torch.cat([self.up(m), h1], dim=1), temb)
        return self.out(F.silu(self.no(u)))


class UNetAddSkip(UNet):
    """Skip by addition, upsample by interpolate + conv."""
    def __init__(self, width):
        super().__init__(width)
        w = width
        self.up = nn.Conv2d(2 * w, w, 3, padding=1)
        self.u1 = ResBlock(w, w, w)

    def forward(self, x, t):
        temb = self.time(t)
        h0 = self.stem(x)
        h1 = self.d1(h0, temb)
        m = self.mid(self.down(h1), temb)
        u = self.u1(self.up(F.interpolate(m, scale_factor=2.0, mode="nearest")) + h1, temb)
        return self.out(F.silu(self.no(u)))


class Attn(nn.Module):
    def __init__(self, w, heads=2):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(w, 3 * w)
        self.proj = nn.Linear(w, w)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class DiTBlock(nn.Module):
    """adaLN: LayerNorm without affine, scale/shift from the conditioning."""
    def __init__(self, w):
        super().__init__()
        self.n1 = nn.LayerNorm(w, elementwise_affine=False)
        self.attn = Attn(w)
        self.n2 = nn.LayerNorm(w, elementwise_affine=False)
        self.mlp1 = nn.Linear(w, 4 * w)
        self.mlp2 = nn.Linear(4 * w, w)
        self.ada = nn.Linear(w, 4 * w)

    def forward(self, x, c):
        s1, b1, s2, b2 = self.ada(F.silu(c)).chunk(4, dim=-1)
        x = x + self.attn(self.n1(x) * (1 + s1[:, None]) + b1[:, None])
        return x + self.mlp2(F.gelu(self.mlp1(self.n2(x) * (1 + s2[:, None]) + b2[:, None])))


class DiT(nn.Module):
    def __init__(self, width, depth=2, patch=2, classes=5):
        super().__init__()
        w = width
        self.patch = patch
        self.embed = nn.Conv2d(3, w, patch, stride=patch)
        self.pos = nn.Parameter(torch.randn(1, 16, w) * 0.02)
        self.time = TimeMLP(w)
        self.label = nn.Embedding(classes, w)
        self.blocks = nn.ModuleList([DiTBlock(w) for _ in range(depth)])
        self.nf = nn.LayerNorm(w, elementwise_affine=False)
        self.adaf = nn.Linear(w, 2 * w)
        self.head = nn.Linear(w, patch * patch * 3)

    def forward(self, x, t, y):
        h = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        c = self.time(t) + self.label(y)
        for block in self.blocks:
            h = block(h, c)
        s, b = self.adaf(F.silu(c)).chunk(2, dim=-1)
        return self.head(self.nf(h) * (1 + s[:, None]) + b[:, None])


class FiLMNet(nn.Module):
    """Conv net with FiLM (gamma * h + beta) from the timestep embedding."""
    def __init__(self, width):
        super().__init__()
        w = width
        self.time = TimeMLP(w)
        self.stem = nn.Conv2d(3, w, 3, padding=1)
        self.n = nn.GroupNorm(4, w)
        self.film = nn.Linear(w, 2 * w)
        self.c = nn.Conv2d(w, w, 3, padding=1)
        self.out = nn.Conv2d(w, 3, 1)

    def forward(self, x, t):
        h = self.stem(x)
        g, b = self.film(self.time(t)).chunk(2, dim=1)
        h = self.n(h) * g[:, :, None, None] + b[:, :, None, None]
        return self.out(F.silu(self.c(F.silu(h))))


class TBlock(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.n1 = nn.LayerNorm(w)
        self.attn = Attn(w)
        self.n2 = nn.LayerNorm(w)
        self.mlp1 = nn.Linear(w, 2 * w)
        self.mlp2 = nn.Linear(2 * w, w)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp2(F.gelu(self.mlp1(self.n2(x))))


class Hourglass(nn.Module):
    """Hourglass transformer: tokens merged 2x2 -> wider inner level -> split back, with a learned-lerp skip."""
    def __init__(self, width):
        super().__init__()
        w = width
        self.embed = nn.Linear(3, w)
        self.time = TimeMLP(w)
        self.outer1 = TBlock(w)
        self.merge = nn.Linear(4 * w, 2 * w)
        self.inner = TBlock(2 * w)
        self.split = nn.Linear(2 * w, 4 * w)
        self.mix = nn.Parameter(torch.tensor(0.5))
        self.outer2 = TBlock(w)
        self.nf = nn.LayerNorm(w)
        self.head = nn.Linear(w, 3)

    def forward(self, x, t):
        B = x.shape[0]
        h = self.embed(x.flatten(2).transpose(1, 2)) + self.time(t)[:, None]     # B, 16, w
        h = self.outer1(h)
        skip = h
        w = h.shape[-1]
        H, W = x.shape[-2], x.shape[-1]
        m = h.reshape(B, H // 2, 2, W // 2, 2, w).permute(0, 1, 3, 2, 4, 5).reshape(B, (H // 2) * (W // 2), 4 * w)
        m = self.inner(self.merge(m))
        u = self.split(m).reshape(B, H // 2, W // 2, 2, 2, w).permute(0, 1, 3, 2, 4, 5).reshape(B, H * W, w)
        h = torch.lerp(skip, u, self.mix)
        return self.head(self.nf(self.outer2(h)))


X = lambda _m: (torch.randn(4, 3, 4, 4),)
XT = lambda _m: (torch.randn(4, 3, 8, 8), torch.tensor([1, 250, 500, 999]))
XT4 = lambda _m: (torch.randn(4, 3, 4, 4), torch.tensor([1, 250, 500, 999]))
XTY = lambda _m: (torch.randn(4, 3, 8, 8), torch.tensor([1, 250, 500, 999]), torch.tensor([0, 1, 2, 3]))

CASES = {
    "unet": (UNet, XT, {"x": "BCHW", "t": "B"}),
    "unet_addskip": (UNetAddSkip, XT, {"x": "BCHW", "t": "B"}),
    "dit": (DiT, XTY, {"x": "BCHW", "t": "B", "y": "B"}),
    "film": (FiLMNet, XT, {"x": "BCHW", "t": "B"}),
    "hourglass": (Hourglass, XT4, {"x": "BCHW", "t": "B"}),
}


class Time32Net(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.time = TimeMLP32(width)
        self.stem = nn.Conv2d(3, width, 1)
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x, t):
        return self.out(F.silu(self.stem(x) + self.time(t)[:, :, None, None]))


class Time64Net(Time32Net):
    def __init__(self, width):
        super().__init__(width)
        self.time = TimeMLP(width)


CASES["time32"] = (Time32Net, XT4, {"x": "BCHW", "t": "B"})
CASES["time64"] = (Time64Net, XT4, {"x": "BCHW", "t": "B"})


class ReshapedConv(nn.Module):
    """Finding 2 repro (diffusers_unet): a biased conv after a tokens -> image reshape, as after an attention block."""
    def __init__(self, width, bias=True, literal=False):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 1)
        self.lin = nn.Linear(width, width)
        self.conv = nn.Conv2d(width, width, 3, padding=1, bias=bias)
        self.out = nn.Conv2d(width, 3, 1, bias=False)

    def forward(self, x):
        h = self.stem(x)
        B, C, H, W = h.shape
        h = self.lin(h.view(B, C, H * W).transpose(1, 2)).transpose(-1, -2).reshape(B, C, H, W)
        return self.out(F.silu(self.conv(h)))


class ReshapedConvNoBias(ReshapedConv):
    def __init__(self, width):
        super().__init__(width, bias=False)


CASES["reshaped_conv"] = (ReshapedConv, X, {"x": "BCHW"})
CASES["reshaped_conv_nobias"] = (ReshapedConvNoBias, X, {"x": "BCHW"})
