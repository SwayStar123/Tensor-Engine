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
        self.skip = nn.Identity() if channels == out_channels else nn.Conv2d(channels, out_channels, 1)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(F.silu(h))
        return self.skip(x) + h


class AttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = group_norm(channels)
        self.qkv = nn.Conv1d(channels, 3 * channels, 1)
        self.proj_out = nn.Conv1d(channels, channels, 1)

    def forward(self, x):
        b, c, height, width = x.shape
        flat = x.reshape(b, c, height * width)
        qkv = self.qkv(self.norm(flat)).reshape(b * HEADS, 3 * c // HEADS, height * width)
        q, k, v = qkv.split(c // HEADS, dim=1)
        scale = 1.0 / math.sqrt(math.sqrt(c // HEADS))
        weight = torch.softmax(torch.einsum("bct,bcs->bts", q * scale, k * scale), dim=-1)
        a = torch.einsum("bts,bcs->bct", weight, v).reshape(b, c, height * width)
        return (flat + self.proj_out(a)).reshape(b, c, height, width)


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class EmbedSequential(nn.ModuleList):
    def forward(self, x, emb):
        for layer in self:
            x = layer(x, emb) if isinstance(layer, ResBlock) else layer(x)
        return x


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.width = width
        emb_channels = TIME_MULT * width
        self.time_in = nn.Linear(width, emb_channels)
        self.time_out = nn.Linear(emb_channels, emb_channels)
        last = len(CHANNEL_MULT) - 1
        self.input_blocks = nn.ModuleList([EmbedSequential([nn.Conv2d(CHANNELS, width, 3, padding=1)])])
        skips, ch = [width], width
        for level, mult in enumerate(CHANNEL_MULT):
            for _ in range(depth):
                layers = [ResBlock(ch, mult * width, emb_channels)]
                ch = mult * width
                if level == last:
                    layers.append(AttentionBlock(ch))
                self.input_blocks.append(EmbedSequential(layers))
                skips.append(ch)
            if level != last:
                self.input_blocks.append(EmbedSequential([Downsample(ch)]))
                skips.append(ch)
        self.middle_block = EmbedSequential([ResBlock(ch, ch, emb_channels), AttentionBlock(ch),
                                             ResBlock(ch, ch, emb_channels)])
        self.output_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(CHANNEL_MULT))):
            for i in range(depth + 1):
                layers = [ResBlock(ch + skips.pop(), mult * width, emb_channels)]
                ch = mult * width
                if level == last:
                    layers.append(AttentionBlock(ch))
                if level and i == depth:
                    layers.append(Upsample(ch))
                self.output_blocks.append(EmbedSequential(layers))
        self.out_norm = group_norm(ch)
        self.out = nn.Conv2d(ch, CHANNELS, 3, padding=1)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):            # std 1/sqrt(fan_in), zero bias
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
        h, skips = x, []
        for block in self.input_blocks:
            h = block(h, emb)
            skips.append(h)
        h = self.middle_block(h, emb)
        for block in self.output_blocks:
            h = block(torch.cat([h, skips.pop()], dim=1), emb)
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
