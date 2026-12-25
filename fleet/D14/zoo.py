"""F200-D14 residual-topology zoo (torch modules, traced over width x depth)."""
import torch
from torch import nn
import torch.nn.functional as F


class Base(nn.Module):
    d_in, d_out = 8, 4

    def __init__(self, width, depth):
        super().__init__()
        self.embed = nn.Linear(self.d_in, width, bias=False)
        self.blocks = nn.ModuleList([self.Block(width) for _ in range(depth)])
        self.ln_f = nn.LayerNorm(width)
        self.head = nn.Linear(width, self.d_out, bias=False)

    def forward(self, x):
        h = self.embed(x)
        for b in self.blocks:
            h = b(h)
        return self.head(self.ln_f(h))


def mlp(w, mult=2):
    return nn.Sequential(nn.Linear(w, mult * w, bias=False), nn.ReLU(), nn.Linear(mult * w, w, bias=False))


class PreNorm(Base):
    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln, self.f = nn.LayerNorm(w), mlp(w)

        def forward(self, h):
            return h + self.f(self.ln(h))


class PostNorm(Base):
    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln, self.f = nn.LayerNorm(w), mlp(w)

        def forward(self, h):
            return self.ln(h + self.f(h))


class NoNorm(Base):
    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.f = mlp(w)

        def forward(self, h):
            return h + self.f(h)


class ReZero(Base):
    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.f = mlp(w)
            self.alpha = nn.Parameter(torch.zeros(()))

        def forward(self, h):
            return h + self.alpha * self.f(h)


class ReZeroNorm(Base):
    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln, self.f = nn.LayerNorm(w), mlp(w)
            self.alpha = nn.Parameter(torch.zeros(()))

        def forward(self, h):
            return h + self.alpha * self.f(self.ln(h))


class LayerScale(Base):
    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln, self.f = nn.LayerNorm(w), mlp(w)
            self.gamma = nn.Parameter(1e-2 * torch.ones(w))

        def forward(self, h):
            return h + self.gamma * self.f(self.ln(h))


class TwoBranchSeq(Base):
    """Two sequential sublayers per block (attention-like + MLP)."""
    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln1, self.f1, self.ln2, self.f2 = nn.LayerNorm(w), mlp(w, 1), nn.LayerNorm(w), mlp(w)

        def forward(self, h):
            h = h + self.f1(self.ln1(h))
            return h + self.f2(self.ln2(h))


class Parallel(Base):
    """Parallel branches: both read the same normed stream, both added."""
    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln, self.f1, self.f2 = nn.LayerNorm(w), mlp(w, 1), mlp(w)

        def forward(self, h):
            x = self.ln(h)
            return h + self.f1(x) + self.f2(x)


class ParallelSum(Base):
    """Parallel branches summed first, then one residual add."""
    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln, self.f1, self.f2, self.f3 = nn.LayerNorm(w), mlp(w, 1), mlp(w), mlp(w, 1)

        def forward(self, h):
            x = self.ln(h)
            return h + (self.f1(x) + self.f2(x) + self.f3(x))


class Reversible(Base):
    """RevNet coupling on two halves: y1 = x1 + F(x2), y2 = x2 + G(y1)."""
    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln1, self.f, self.ln2, self.g = nn.LayerNorm(w // 2), mlp(w // 2), nn.LayerNorm(w // 2), mlp(w // 2)

        def forward(self, h):
            x1, x2 = h.chunk(2, dim=-1)
            y1 = x1 + self.f(self.ln1(x2))
            y2 = x2 + self.g(self.ln2(y1))
            return torch.cat([y1, y2], dim=-1)


class Dense(nn.Module):
    """DenseNet: each block reads the concatenation of all earlier features (growth = width)."""
    def __init__(self, width, depth):
        super().__init__()
        self.embed = nn.Linear(8, width, bias=False)
        self.blocks = nn.ModuleList([nn.Linear(width * (i + 1), width, bias=False) for i in range(depth)])
        self.head = nn.Linear(width * (depth + 1), 4, bias=False)

    def forward(self, x):
        feats = [self.embed(x)]
        for b in self.blocks:
            feats.append(F.relu(b(torch.cat(feats, dim=-1))))
        return self.head(torch.cat(feats, dim=-1))


class UNet(nn.Module):
    """U-Net long skips: `depth` down blocks, `depth` up blocks, skip i added to up block depth-1-i."""
    def __init__(self, width, depth, cat=False):
        super().__init__()
        self.cat = cat
        self.embed = nn.Linear(8, width, bias=False)
        self.down = nn.ModuleList([PreNorm.Block(width) for _ in range(depth)])
        self.up = nn.ModuleList([PreNorm.Block(width) for _ in range(depth)])
        self.merge = nn.ModuleList([nn.Linear(2 * width, width, bias=False) for _ in range(depth)]) if cat else None
        self.ln_f = nn.LayerNorm(width)
        self.head = nn.Linear(width, 4, bias=False)

    def forward(self, x):
        h = self.embed(x)
        skips = []
        for b in self.down:
            h = b(h)
            skips.append(h)
        for i, b in enumerate(self.up):
            s = skips.pop()
            h = self.merge[i](torch.cat([h, s], dim=-1)) if self.cat else h + s
            h = b(h)
        return self.head(self.ln_f(h))


class UNetCat(UNet):
    def __init__(self, width, depth):
        super().__init__(width, depth, cat=True)


class DepthScaled(Base):
    """Hand depth-dependent residual multiplier: h + f(h) / sqrt(L) (alpha = 1/2 imposed by the user)."""
    def __init__(self, width, depth):
        super().__init__(width, depth)
        for b in self.blocks:
            b.scale = depth ** -0.5

    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln, self.f, self.scale = nn.LayerNorm(w), mlp(w), 1.0

        def forward(self, h):
            return h + self.scale * self.f(self.ln(h))


class DepthScaledOne(DepthScaled):
    """h + f(h) / L (alpha = 1 imposed by the user)."""
    def __init__(self, width, depth):
        Base.__init__(self, width, depth)
        for b in self.blocks:
            b.scale = 1.0 / depth


class BlockIndexScaled(Base):
    """Per-block multiplier depending on the block index: h + f(h) / (i + 1) (SkipInit / stochastic-depth-like)."""
    def __init__(self, width, depth):
        super().__init__(width, depth)
        for i, b in enumerate(self.blocks):
            b.scale = 1.0 / (i + 1)
    Block = DepthScaled.Block


class Unequal(nn.Module):
    """Unequal branch counts per block: even blocks have one branch, odd blocks two."""
    def __init__(self, width, depth):
        super().__init__()
        self.embed = nn.Linear(8, width, bias=False)
        self.blocks = nn.ModuleList([(TwoBranchSeq.Block if i % 2 else PreNorm.Block)(width) for i in range(depth)])
        self.ln_f = nn.LayerNorm(width)
        self.head = nn.Linear(width, 4, bias=False)

    forward = Base.forward


ZOO = {c.__name__: c for c in (PreNorm, PostNorm, NoNorm, ReZero, ReZeroNorm, LayerScale, TwoBranchSeq, Parallel,
                               ParallelSum, Reversible, Dense, UNet, UNetCat, DepthScaled, DepthScaledOne,
                               BlockIndexScaled, Unequal)}
