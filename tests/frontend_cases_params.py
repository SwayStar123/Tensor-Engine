"""Constructs from real models on parameters and contractions (a GNN pair layer, Mamba-2's skip, SSD and in_proj, an
MLP-Mixer token map), each with the form its author conceded to."""
import torch
import torch.nn as nn
import torch.nn.functional as F

AXES = {"width": (32, 64)}
HEADDIM, STATE, SEQ = 8, 4, 6


def tokens_example(_model):
    return (torch.randn(2, SEQ, 3),)


# ----- GNN: a Linear on [h, relu(h)] written blockwise, its weight split along its input features --------------------

def _halves(weight, h, spelling):
    n = h.shape[-1]
    if spelling == "split":
        return weight.split(n, dim=1)
    if spelling == "torch.split":
        return torch.split(weight, [n, n], 1)
    if spelling == "chunk":
        return weight.chunk(2, dim=-1)
    if spelling == "empty_start":          # unread empty pieces at the start, middle and end
        _, a, b = weight.tensor_split([0, n], dim=1)
    elif spelling == "empty_middle":
        a, _, b = weight.tensor_split([n, n], dim=1)
    elif spelling == "empty_end":
        a, b, _ = weight.tensor_split([n, 2 * n], dim=1)
    elif spelling == "empty_split_size":
        a, _, b = weight.split([n, 0, n], dim=1)
    else:
        return weight.tensor_split(2, dim=1)
    return a, b


class Pair(nn.Module):
    """``spelling``: "cat" (the concession, the Linear on the concatenation) or how the weight is split."""

    def __init__(self, width, spelling="cat"):
        super().__init__()
        self.spelling = spelling
        self.enc = nn.Linear(3, width)
        self.pair = nn.Linear(2 * width, width)
        self.head = nn.Linear(width, 1)

    def forward(self, u):
        h = self.enc(u)
        if self.spelling == "cat":
            return self.head(self.pair(torch.cat([h, torch.relu(h)], -1)))
        if self.spelling == "empty_read":     # the empty piece of columns [0, 0) read against no features of h
            empty, w_a, w_b = self.pair.weight.tensor_split([0, h.shape[-1]], dim=1)
            return self.head(F.linear(h, w_a, self.pair.bias) + F.linear(torch.relu(h), w_b)
                             + F.linear(h[..., :0], empty))
        if self.spelling == "uneven":         # three chunks of 2n columns: their extents are no power law of n
            ws = self.pair.weight.chunk(3, dim=1)
            xs = torch.cat([h, torch.relu(h)], -1).chunk(3, -1)
            return self.head(sum(F.linear(x, w) for x, w in zip(xs, ws)) + self.pair.bias)
        w_a, w_b = _halves(self.pair.weight, h, self.spelling)
        return self.head(F.linear(h, w_a, self.pair.bias) + F.linear(torch.relu(h), w_b))


# ----- Mamba-2: the per-head skip D, one entry per head over its HEADDIM channels -------------------------------------

class HeadSkip(nn.Module):
    """``spelling``: "broadcast" (the head view times D[:, None]) or "repeat_interleave" (D copied to each channel),
    "linear" (the copies read by F.linear: refused)."""

    def __init__(self, width, spelling="broadcast"):
        super().__init__()
        self.spelling = spelling
        self.inp = nn.Linear(3, width, bias=False)
        self.D = nn.Parameter(torch.ones(width // HEADDIM))
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        h = self.inp(u)
        if self.spelling == "broadcast":
            B, T, C = h.shape
            return self.out((h.view(B, T, -1, HEADDIM) * self.D[:, None]).view(B, T, C))
        if self.spelling == "repeat_interleave":
            return self.out(self.D.repeat_interleave(HEADDIM) * h)
        return self.out(F.linear(h, torch.diag(self.D.repeat_interleave(HEADDIM))))


# ----- Mamba-2: ssd_minimal's contraction of C, B and x in one einsum ------------------------------------------------

class Contraction(nn.Module):
    """``pairwise``: the concession, C B^T then times x, two einsums."""

    def __init__(self, width, pairwise=False):
        super().__init__()
        self.pairwise = pairwise
        self.c, self.b = nn.Linear(3, STATE, bias=False), nn.Linear(3, STATE, bias=False)
        self.x = nn.Linear(3, width, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        c, b, x = self.c(u), self.b(u), self.x(u)
        if self.pairwise:
            return self.out(torch.einsum("bls,bsp->blp", torch.einsum("bln,bsn->bls", c, b), x))
        return self.out(torch.einsum("bln,bsn,bsp->blp", c, b, x))


class Quadratic(Contraction):
    """A four-operand einsum whose last step contracts with no free label left of either operand."""

    def forward(self, u):
        x = self.x(u)
        return self.out(torch.einsum("bln,bsn,blp,bsp->bp", self.c(u), self.b(u), x, x))


class TokenMixing(nn.Module):
    """An MLP-Mixer token map as an einsum over the positions."""

    def __init__(self, width):
        super().__init__()
        self.inp = nn.Linear(3, width)
        self.w = nn.Parameter(torch.randn(SEQ, SEQ) / SEQ ** 0.5)
        self.out = nn.Linear(width, 2)

    def forward(self, u):
        x = self.inp(u)
        return self.out(x + torch.einsum("qp,bpc->bqc", self.w, x))


# ----- Mamba-2: the scan's states collected by one stack --------------------------------------------------------------

class States(nn.Module):
    """``stacked``: one torch.stack of the SEQ states (the reference); else pairwise torch.cat (the concession). A norm
    reads them, so their scale must rest on attained terms."""

    def __init__(self, width, stacked=True):
        super().__init__()
        self.stacked = stacked
        self.inp = nn.Linear(3, width, bias=False)
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        write = self.inp(u)
        state = write[:, 0]
        states = [state]
        for i in range(1, SEQ):
            state = 0.5 * state + write[:, i]
            states.append(state)
        if self.stacked:
            return self.out(self.norm(torch.stack(states, dim=1)))
        joined = states[0].unsqueeze(1)
        for state in states[1:]:
            joined = torch.cat([joined, state.unsqueeze(1)], dim=1)
        return self.out(self.norm(joined))


# ----- Mamba-2: RMSNorm before a reshape FX cannot trace (torch.export's graph) --------------------------------------

class NormReshape(nn.Module):
    """``starred``: ``reshape(*h.shape[:2], -1)``, which FX cannot trace symbolically (export records torch.rms_norm);
    else the reshape by named extents, which FX traces."""

    def __init__(self, width, starred=True):
        super().__init__()
        self.starred = starred
        self.inp = nn.Linear(3, width, bias=False)
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        h = self.norm(self.inp(u))
        return self.out(h.reshape(*h.shape[:2], -1) if self.starred else h.reshape(h.shape[0], h.shape[1], -1))


# ----- Mamba-2: in_proj fused over (z, x, B), split by sizes ----------------------------------------------------------

class FusedProjection(nn.Module):
    """One Linear to (z, x, b) of sizes (width, width + ``offset``, STATE) (offset 0: Mamba-2's in_proj), split;
    ``split``: whether the output is read through the split."""

    def __init__(self, width, offset=0, split=True):
        super().__init__()
        self.width, self.blocks, self.split = width, (width, width + offset, STATE), split
        self.inp = nn.Linear(3, width, bias=False)
        self.in_proj = nn.Linear(width, sum(self.blocks), bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        y = self.in_proj(self.inp(u))
        if not self.split:
            return self.out(y[..., :self.width])
        z, x, b = torch.split(y, list(self.blocks), dim=-1)
        return self.out(z * x[..., :self.width] + b.sum(-1, keepdim=True))
