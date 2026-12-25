"""Alternative spellings of the refused topologies."""
import torch
from torch import nn
from zoo import Base, mlp, PreNorm, ZOO


class ReZeroEps(Base):
    """ReZero with a small nonzero scalar gate (the zero-init one is refused)."""
    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln, self.f = nn.LayerNorm(w), mlp(w)
            self.alpha = nn.Parameter(torch.full((), 1e-2))

        def forward(self, h):
            return h + self.alpha * self.f(self.ln(h))


class ReZeroVec1(Base):
    """ReZero, gate of shape (1,), zero init."""
    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln, self.f = nn.LayerNorm(w), mlp(w)
            self.alpha = nn.Parameter(torch.zeros(1))

        def forward(self, h):
            return h + self.alpha * self.f(self.ln(h))


class ZeroWriter(Base):
    """Zero-init last linear of each branch (Fixup / GPT-style zero residual writer)."""
    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln, self.f = nn.LayerNorm(w), mlp(w)
            nn.init.zeros_(self.f[2].weight)

        def forward(self, h):
            return h + self.f(self.ln(h))


class DepthFwd(Base):
    """h + f(h) / sqrt(L), L computed in the forward."""
    def forward(self, x):
        h = self.embed(x)
        for b in self.blocks:
            h = h + b.f(b.ln(h)) * len(self.blocks) ** -0.5
        return self.head(self.ln_f(h))

    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln, self.f = nn.LayerNorm(w), mlp(w)


class DepthFwdOne(DepthFwd):
    def forward(self, x):
        h = self.embed(x)
        for b in self.blocks:
            h = h + b.f(b.ln(h)) / len(self.blocks)
        return self.head(self.ln_f(h))


class DepthFwdNeg(DepthFwd):
    """alpha = 0 imposed with an explicit constant 1.0 * f (unstable beyond [1/2, 1]?)."""
    def forward(self, x):
        h = self.embed(x)
        for b in self.blocks:
            h = h + b.f(b.ln(h)) * len(self.blocks) ** -0.25
        return self.head(self.ln_f(h))


class DepthFwdTwo(DepthFwd):
    """alpha = 2 imposed."""
    def forward(self, x):
        h = self.embed(x)
        for b in self.blocks:
            h = h + b.f(b.ln(h)) * len(self.blocks) ** -2.0
        return self.head(self.ln_f(h))


class PostNormNoGain(Base):
    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln, self.f = nn.LayerNorm(w, elementwise_affine=False), mlp(w)

        def forward(self, h):
            return self.ln(h + self.f(h))


class RevTwoStream(nn.Module):
    """Reversible coupling on two explicit streams."""
    def __init__(self, width, depth):
        super().__init__()
        self.e1, self.e2 = nn.Linear(8, width, bias=False), nn.Linear(8, width, bias=False)
        self.blocks = nn.ModuleList([self.Block(width) for _ in range(depth)])
        self.ln_f = nn.LayerNorm(width)
        self.head = nn.Linear(width, 4, bias=False)

    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln1, self.f, self.ln2, self.g = nn.LayerNorm(w), mlp(w), nn.LayerNorm(w), mlp(w)

        def forward(self, x1, x2):
            y1 = x1 + self.f(self.ln1(x2))
            return y1, x2 + self.g(self.ln2(y1))

    def forward(self, x):
        a, b = self.e1(x), self.e2(x)
        for blk in self.blocks:
            a, b = blk(a, b)
        return self.head(self.ln_f(a + b))


class UNetOne(nn.Module):
    """One long skip around a residual stack (stream start re-added after the stack)."""
    def __init__(self, width, depth):
        super().__init__()
        self.embed = nn.Linear(8, width, bias=False)
        self.blocks = nn.ModuleList([PreNorm.Block(width) for _ in range(depth)])
        self.ln_f = nn.LayerNorm(width)
        self.head = nn.Linear(width, 4, bias=False)

    def forward(self, x):
        e = self.embed(x)
        h = e
        for b in self.blocks:
            h = b(h)
        return self.head(self.ln_f(h + e))


class DenseFixedIn(Base):
    """Dense-like: every block reads the embedding as well as the stream (concat, then project)."""
    def forward(self, x):
        e = self.embed(x)
        h = e
        for b in self.blocks:
            h = h + b.f(b.ln(torch.cat([h, e], dim=-1)))
        return self.head(self.ln_f(h))

    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln = nn.LayerNorm(2 * w)
            self.f = nn.Sequential(nn.Linear(2 * w, 2 * w, bias=False), nn.ReLU(), nn.Linear(2 * w, w, bias=False))


for c in (ReZeroEps, ReZeroVec1, ZeroWriter, DepthFwd, DepthFwdOne, DepthFwdNeg, DepthFwdTwo, PostNormNoGain,
          RevTwoStream, UNetOne, DenseFixedIn):
    ZOO[c.__name__] = c


class DepthAttr(Base):
    """h + scale * f(h), scale = (2 L)^-1/2 held in a float attribute of each block (never 1.0 at the base build)."""
    def __init__(self, width, depth):
        super().__init__(width, depth)
        for b in self.blocks:
            b.scale = (2 * depth) ** -0.5

    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln, self.f, self.scale = nn.LayerNorm(w), mlp(w), 1.0

        def forward(self, h):
            return h + self.scale * self.f(self.ln(h))


class DepthAttrOne(DepthAttr):
    def __init__(self, width, depth):
        Base.__init__(self, width, depth)
        for b in self.blocks:
            b.scale = 0.5 / depth


class DepthAttrTwo(DepthAttr):
    """alpha = 2: outside [1/2, 1]."""
    def __init__(self, width, depth):
        Base.__init__(self, width, depth)
        for b in self.blocks:
            b.scale = 0.5 / depth ** 2


class DepthAttrZero(DepthAttr):
    """alpha = 0 with an explicit constant: stream grows with depth."""
    def __init__(self, width, depth):
        Base.__init__(self, width, depth)
        for b in self.blocks:
            b.scale = 0.5


for c in (DepthAttr, DepthAttrOne, DepthAttrTwo, DepthAttrZero):
    ZOO[c.__name__] = c
