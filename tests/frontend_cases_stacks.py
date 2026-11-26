"""Depth stacks as blind wave 7's models wrote them (ResNet stage, U-Net lists and skips, Mamba blocks), each beside the
form the engine already traced."""
import torch
import torch.nn as nn
import torch.nn.functional as F

AXES = {"width": (8, 16), "depth": (1, 2)}
SEQ = 4
MASK = torch.tril(torch.ones(SEQ, SEQ))


def images(model):
    return (torch.randn(2, 3, 4, 4),)


def tokens(model):
    return (torch.randn(2, SEQ, 3),)


# ----- ResNet: a stage whose first block is its transition -----------------------------------------------------------

class StageBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.shortcut = None if cin == cout and stride == 1 else nn.Conv2d(cin, cout, 1, stride=stride, bias=False)

    def forward(self, x):       # pre-activation: a rectified stream is no stream map (`roles.maps_stream`)
        return self.conv(F.relu(x)) + (x if self.shortcut is None else self.shortcut(x))


class Stage(nn.Module):
    """``depth`` blocks, the first a stride-2 transition: in the stage's container (`_make_layer`), or in front."""

    def __init__(self, width, depth, inside=True):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 3, padding=1, bias=False)
        made = [StageBlock(width if i == 0 else 2 * width, 2 * width, 2 if i == 0 else 1) for i in range(depth)]
        self.transition = None if inside else made.pop(0)
        self.stage = nn.Sequential(*made)
        self.fc = nn.Linear(2 * width, 10)

    def forward(self, x):
        x = self.stem(x)
        if self.transition is not None:
            x = self.transition(x)
        return self.fc(self.stage(x).mean((2, 3)))


# ----- U-Net: flat lists and a skip per block ------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """``skip``: how the block reads the stream it adds its branch to; ``checked``: it asserts its input's width."""

    def __init__(self, width, skip="plain", checked=False):
        super().__init__()
        self.conv = nn.Conv2d(width, width, 3, padding=1)
        self.skip = {"plain": None, "identity": nn.Identity(), "dropout": nn.Dropout(0.0),
                     "sequential": nn.Sequential(), "clone": None}[skip]
        self.clone = skip == "clone"
        self.checked = checked

    def forward(self, x):
        if self.checked:
            torch._assert(x.shape[1] == self.conv.in_channels, f"expected the block's width, got {x.shape}")
        stream = x.clone() if self.clone else x if self.skip is None else self.skip(x)
        return stream + self.conv(F.silu(x))


class Residual(nn.Module):
    """``enter``: a module returning its input between the stem and the stack (timm's ``norm_pre``)."""

    def __init__(self, width=8, depth=1, skip="plain", enter=None, checked=False):
        super().__init__()
        self.conv_in = nn.Conv2d(3, width, 3, padding=1)
        self.enter = enter
        self.blocks = nn.ModuleList(ConvBlock(width, skip, checked) for _ in range(depth))
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x):
        h = self.conv_in(x)
        if self.enter is not None:
            h = self.enter(h)
        for block in self.blocks:
            h = block(h)
        return self.out(h)


class FlatList(nn.Module):
    """improved-DDPM's `input_blocks`: every level's blocks (and, ``levels`` 2, the downsampler between) in one list."""

    def __init__(self, width=8, depth=1, levels=2):
        super().__init__()
        self.input_blocks = nn.ModuleList([nn.Conv2d(3, width, 3, padding=1)])
        for level in range(levels):
            self.input_blocks.extend(ConvBlock(width) for _ in range(depth))
            if level < levels - 1:
                self.input_blocks.append(nn.Conv2d(width, width, 3, stride=2, padding=1))
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x):
        for block in self.input_blocks:
            x = block(x)
        return self.out(x)


class Skips(nn.Module):
    """Every encoder block's output is a skip: read by its own decoder block (DDPM), or (``decoder`` False) all by
    one merge."""

    def __init__(self, width=8, depth=1, decoder=True):
        super().__init__()
        self.conv_in = nn.Conv2d(3, width, 3, padding=1)
        self.encoder = nn.ModuleList(ConvBlock(width) for _ in range(depth))
        self.decoder = nn.ModuleList(nn.Conv2d(2 * width, width, 1) for _ in range(depth)) if decoder else None
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x):
        h = self.conv_in(x)
        skips = []
        for block in self.encoder:
            h = block(h)
            skips.append(h)
        if self.decoder is None:
            return self.out(sum(skips))
        for merge in self.decoder:
            h = merge(torch.cat([h, skips.pop()], dim=1))
        return self.out(h)


# ----- Mamba: blocks reading their input's shape or a constant -------------------------------------------------------

class ScanBlock(nn.Module):
    """A recurrent scan over the positions: their number read from the input, or the constant ``SEQ``."""

    def __init__(self, width, runtime):
        super().__init__()
        self.runtime = runtime
        self.lin = nn.Linear(width, width, bias=False)

    def forward(self, h):
        y = self.lin(h)
        outs = [y[:, 0]]
        for i in range(1, h.shape[1] if self.runtime else SEQ):
            outs.append(0.5 * outs[-1] + y[:, i])
        return h + torch.stack(outs, dim=1)


class MaskBlock(nn.Module):
    """Mamba-2's ssd_minimal mask, built from the input's length."""

    def __init__(self, width):
        super().__init__()
        self.lin = nn.Linear(width, width, bias=False)

    def forward(self, h):
        t = h.shape[1]
        return h + torch.tril(torch.ones(t, t)) @ self.lin(h)


class ConstantBlock(nn.Module):
    """Scores times a causal mask: a module-level tensor, one made in each call, or (``mask`` "buffer") a buffer."""

    def __init__(self, width, mask):
        super().__init__()
        self.mask = mask
        self.a, self.b = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
        if mask == "buffer":
            self.register_buffer("causal", MASK.clone())

    def forward(self, h):
        mask = {"global": MASK, "buffer": getattr(self, "causal", None)}.get(self.mask)
        if mask is None:
            mask = torch.tril(torch.ones(SEQ, SEQ))
        scores = torch.einsum("bld,bsd->bls", self.a(h), self.b(h)) * mask
        return h + torch.einsum("bls,bsd->bld", scores, h)


class Tokens(nn.Module):
    def __init__(self, width, depth, block):
        super().__init__()
        self.inp = nn.Linear(3, width, bias=False)
        self.blocks = nn.ModuleList([block(width) for _ in range(depth)])
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        return self.out(h)


# ----- blocks that all read one tensor from outside the stack (a cross-attention memory) ----------------------------

class MemoryBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.read = nn.Linear(width, width, bias=False)

    def forward(self, h, memory):
        return h + torch.relu(self.read(memory))


class Memory(nn.Module):
    """Every block reads ``memory``; the stream enters as a map of it ("distinct"), as it ("same") or as its copy
    ("clone")."""

    def __init__(self, width, depth, entry="distinct"):
        super().__init__()
        self.entry = entry
        self.inp = nn.Linear(3, width, bias=False)
        self.start = nn.Linear(width, width, bias=False)
        self.blocks = nn.ModuleList([MemoryBlock(width) for _ in range(depth)])
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        memory = self.inp(x)
        h = {"distinct": lambda: self.start(memory), "same": lambda: memory, "clone": memory.clone}[self.entry]()
        for block in self.blocks:
            h = block(h, memory)
        return self.out(h)
