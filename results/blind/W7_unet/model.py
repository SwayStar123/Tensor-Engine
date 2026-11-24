import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE = 8              # image side (pixels)
CHANNELS = 3
BATCH = 4
STEPS = 1000           # diffusion timesteps: t in [0, STEPS)
CHANNEL_MULT = (1, 2)  # channels per resolution level, in units of width; attention at the last (lowest) level
GROUPS = 8             # GroupNorm groups (fixed)
HEADS = 2              # attention heads (fixed); head channels = channels // HEADS
TIME_MULT = 4          # time-embedding size = TIME_MULT * width
MAX_PERIOD = 10000.0
GN_EPS = 1e-5


def _normal(weight, std):
    with torch.no_grad():
        weight.normal_(0.0, std)


def group_norm(channels):
    return nn.GroupNorm(GROUPS, channels, eps=GN_EPS)


def timestep_features(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(MAX_PERIOD) * torch.arange(half, dtype=torch.float32) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, channels, out_channels, emb_channels):
        super().__init__()
        self.norm1 = group_norm(channels)
        self.conv1 = nn.Conv2d(channels, out_channels, 3, padding=1)
        self.emb = nn.Linear(emb_channels, 2 * out_channels)
        self.norm2 = group_norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = None if channels == out_channels else nn.Conv2d(channels, out_channels, 1)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(F.silu(emb)).chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale)[:, :, None, None] + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return (x if self.skip is None else self.skip(x)) + h


class AttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = group_norm(channels)
        self.q = nn.Linear(channels, channels)
        self.k = nn.Linear(channels, channels)
        self.v = nn.Linear(channels, channels)
        self.proj_out = nn.Linear(channels, channels)

    def forward(self, x):
        b, c, height, width = x.shape
        tokens = self.norm(x).reshape(b, c, height * width).transpose(1, 2)        # (batch, pixels, channels)
        q, k, v = (f(tokens).view(b, height * width, HEADS, c // HEADS).transpose(1, 2)
                   for f in (self.q, self.k, self.v))
        a = F.scaled_dot_product_attention(q, k, v)                                 # softmax(q k^T / sqrt(head_dim)) v
        a = self.proj_out(a.transpose(1, 2).reshape(b, height * width, c))
        return x + a.transpose(1, 2).reshape(b, c, height, width)


class Downsample(nn.Module):
    def __init__(self, channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, out_channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, out_channels, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class AttnResBlock(nn.Module):
    def __init__(self, channels, emb_channels):
        super().__init__()
        self.res = ResBlock(channels, channels, emb_channels)
        self.attn = AttentionBlock(channels)

    def forward(self, x, emb):
        return self.attn(self.res(x, emb))


def level_block(channels, emb_channels, attention):
    return AttnResBlock(channels, emb_channels) if attention else ResBlock(channels, channels, emb_channels)


class DownLevel(nn.Module):
    def __init__(self, channels, out_channels, emb_channels, depth, attention):
        super().__init__()
        self.blocks = nn.ModuleList(level_block(channels, emb_channels, attention) for _ in range(depth))
        self.downsample = Downsample(channels, out_channels) if out_channels else None

    def forward(self, x, emb):
        for block in self.blocks:
            x = block(x, emb)
        return x, (x if self.downsample is None else self.downsample(x))


class UpLevel(nn.Module):
    def __init__(self, channels, skip_channels, out_channels, emb_channels, depth, attention):
        super().__init__()
        self.merge = ResBlock(channels + skip_channels, channels, emb_channels)
        self.blocks = nn.ModuleList(level_block(channels, emb_channels, attention) for _ in range(depth))
        self.upsample = Upsample(channels, out_channels) if out_channels else None

    def forward(self, x, skip, emb):
        x = self.merge(torch.cat([x, skip], dim=1), emb)
        for block in self.blocks:
            x = block(x, emb)
        return x if self.upsample is None else self.upsample(x)


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.width = width
        emb_channels = TIME_MULT * width
        channels = [mult * width for mult in CHANNEL_MULT]
        last = len(channels) - 1
        self.time_in = nn.Linear(width, emb_channels)
        self.time_out = nn.Linear(emb_channels, emb_channels)
        self.conv_in = nn.Conv2d(CHANNELS, width, 3, padding=1)
        self.down = nn.ModuleList(
            DownLevel(ch, channels[level + 1] if level < last else None, emb_channels, depth, level == last)
            for level, ch in enumerate(channels))
        self.mid_res1 = ResBlock(channels[last], channels[last], emb_channels)
        self.mid_attn = AttentionBlock(channels[last])
        self.mid_res2 = ResBlock(channels[last], channels[last], emb_channels)
        self.up = nn.ModuleList(
            UpLevel(ch, ch, channels[level - 1] if level else None, emb_channels, depth, level == last)
            for level, ch in reversed(list(enumerate(channels))))
        self.out_norm = group_norm(width)
        self.out = nn.Conv2d(width, CHANNELS, 3, padding=1)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):            # std 1/sqrt(fan_in), zero bias
                _normal(module.weight, 1.0 / math.sqrt(module.weight[0].numel()))
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.GroupNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for module in self.modules():                                            # zero-initialised output layers
            if isinstance(module, ResBlock):
                nn.init.zeros_(module.conv2.weight)
            elif isinstance(module, AttentionBlock):
                nn.init.zeros_(module.proj_out.weight)
        nn.init.zeros_(self.out.weight)

    def forward(self, x, timesteps):
        emb = self.time_out(F.silu(self.time_in(timestep_features(timesteps, self.width))))
        h, skips = self.conv_in(x), []
        for level in self.down:
            skip, h = level(h, emb)
            skips.append(skip)
        h = self.mid_res2(self.mid_attn(self.mid_res1(h, emb)), emb)
        for level in self.up:
            h = level(h, skips.pop(), emb)
        return self.out(F.silu(self.out_norm(h)))


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=32, depth=2)
    x0 = torch.randn(BATCH, CHANNELS, IMAGE, IMAGE)
    t = torch.randint(0, STEPS, (BATCH,))
    noise = torch.randn_like(x0)
    alpha_bar = torch.cos(t.float() / STEPS * math.pi / 2)[:, None, None, None] ** 2
    xt = alpha_bar.sqrt() * x0 + (1 - alpha_bar).sqrt() * noise
    pred = model(xt, t)
    assert pred.shape == x0.shape
    F.mse_loss(pred, noise).backward()
    for name, p in model.named_parameters():
        print(f"{name:40s} {tuple(p.shape)!s:18s} std={p.detach().std().item():.4f} grad={p.grad.norm().item():.2e}")
