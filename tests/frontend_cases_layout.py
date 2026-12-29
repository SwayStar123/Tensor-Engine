"""Constructs from real models on a recorded physical layout (conv, keepdim, unsqueezed) or with a runtime-shape
argument, each in the faithful form a case model wrote and the conceded equivalent form the frontend already traced."""
import torch
import torch.nn as nn
import torch.nn.functional as F

AXES = {"width": (16, 32)}


# ----- U-Net FiLM: a per-sample (scale, shift) from the time embedding on a conv feature map --------------------------

class FiLM(nn.Module):
    """``chunk_after_unsqueeze``: improved-DDPM's chunk of the (B, 2C, 1, 1) embedding; ``scalar_add``: ``1 + scale``
    on the unsqueezed scale; ``conceded``: chunk and ``1 +`` on (B, 2C), unsqueezed after."""

    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.conv = nn.Conv2d(3, width, 3, padding=1)
        self.emb = nn.Linear(4, 2 * width)
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x, cond):
        h, emb = self.conv(x), self.emb(cond)
        if self.form == "chunk_after_unsqueeze":
            scale, shift = emb[:, :, None, None].chunk(2, dim=1)
            return self.out(h * (1 + scale) + shift)
        scale, shift = emb.chunk(2, dim=1)
        if self.form == "scalar_add":
            return self.out(h * (1 + scale[:, :, None, None]) + shift[:, :, None, None])
        return self.out(h * (1 + scale)[:, :, None, None] + shift[:, :, None, None])


class ConvGLU(nn.Module):
    """A GLU over the channels of a conv map: a feature chunk of a tensor with two position axes."""

    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(3, 2 * width, 3, padding=1)
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x):
        a, b = self.conv(x).chunk(2, dim=1)
        return self.out(a * torch.sigmoid(b))


def film_example(_model):
    return torch.randn(2, 3, 4, 4), torch.randn(2, 4)


FILM_LAYOUTS = {"x": "BCHW", "cond": "BF"}


# ----- ConvNeXt: a norm over the channels of an NCHW map ------------------------------------------------------------

class ChannelsFirstNorm(nn.Module):
    """ConvNeXt's channels-first LayerNorm written out (``mean`` / ``var``: its variance spelling) or an RMS norm
    (``rms``), against timm's ``permute`` to NHWC, ``F.layer_norm`` (``F.rms_norm``), permute back."""

    def __init__(self, width, form, kind="layer"):
        super().__init__()
        self.form, self.kind = form, kind
        self.stem = nn.Conv2d(3, width, 2, stride=2)
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))
        self.head = nn.Linear(width, 10)

    def forward(self, x):
        x = self.stem(x)
        if self.form == "permute":
            x = x.permute(0, 2, 3, 1)
            x = (F.layer_norm(x, (x.shape[-1],), eps=1e-6) if self.kind == "layer"
                 else F.rms_norm(x, (x.shape[-1],), eps=1e-6))
            x = x.permute(0, 3, 1, 2)
        elif self.kind == "rms":
            x = x * torch.rsqrt(x.pow(2).mean(1, keepdim=True) + 1e-6)
        else:
            u = x.mean(1, keepdim=True)
            s = x.var(1, keepdim=True, unbiased=False) if self.form == "var" else (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + 1e-6)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return self.head(x.mean([-2, -1]))


def image_example(_model):
    return (torch.randn(4, 3, 8, 8),)


# ----- GNN: message passing over a fixed edge list -----------------------------------------------------------------

EDGES = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 2, 4, 1], [1, 2, 3, 4, 5, 0, 3, 5, 1, 4]])


class MessagePassing(nn.Module):
    """Neighbours gathered with ``index_select`` (as PyG's MessagePassing) or by indexing (``getitem``)."""

    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.register_buffer("edges", EDGES)
        self.enc = nn.Linear(4, width)
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        h = self.enc(x)
        sent = h.index_select(0, self.edges[0]) if self.form == "index_select" else h[self.edges[0]]
        return self.head(h + torch.zeros_like(h).index_add_(0, self.edges[1], sent))


def nodes_example(_model):
    return (torch.randn(6, 4),)


# ----- DDPM attention: 1x1 Conv1d projections on the (B, C, T) map, einsum scores --------------------------------

class PixelAttention(nn.Module):
    """DDPM's single-head AttnBlock (``conv1d``: 1x1 Conv1d q / k / v / proj_out on (B, C, T), einsum scores and
    output) against the same attention on (B, T, C) tokens with Linear projections (``tokens``)."""

    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.conv_in = nn.Conv2d(3, width, 3, padding=1)
        self.norm = nn.GroupNorm(4, width)
        project = (lambda: nn.Conv1d(width, width, 1)) if form == "conv1d" else (lambda: nn.Linear(width, width))
        self.q, self.k, self.v, self.proj_out = (project() for _ in range(4))
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x):
        x = self.conv_in(x)
        b, c, height, width = x.shape
        h = self.norm(x).reshape(b, c, height * width)
        if self.form == "conv1d":
            q, k, v = self.q(h), self.k(h), self.v(h)
            weight = torch.softmax(torch.einsum("bct,bcs->bts", q, k) * c ** -0.5, dim=-1)
            a = self.proj_out(torch.einsum("bts,bcs->bct", weight, v))
        else:
            tokens = h.transpose(1, 2)
            q, k, v = self.q(tokens), self.k(tokens), self.v(tokens)
            weight = torch.softmax(q @ k.transpose(1, 2) * c ** -0.5, dim=-1)
            a = self.proj_out(weight @ v).transpose(1, 2)
        return self.out(x + a.reshape(b, c, height, width))


# ----- Fused qkv heads split on a (B, 3C, T) conv layout ------------------------------------------------------------

class FusedHeads(nn.Module):
    """A 1x1 Conv1d's fused q / k / v split into 2 heads by ``unflatten`` or by ``reshape``, attended per head."""

    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.qkv = nn.Conv1d(3, 3 * width, 1)
        self.out = nn.Conv1d(width, 3, 1)

    def forward(self, x):
        h = self.qkv(x)
        b, fused, t = h.shape
        split = (h.unflatten(1, (3, 2, fused // 6)) if self.form == "unflatten"
                 else h.reshape(b, 3, 2, fused // 6, t))
        q, k, v = split.unbind(1)
        weight = torch.softmax(torch.einsum("bhct,bhcs->bhts", q, k), dim=-1)
        return self.out(torch.einsum("bhts,bhcs->bhct", weight, v).reshape(b, fused // 3, t))


def signal_example(_model):
    return (torch.randn(2, 3, 5),)


# ----- DiT: a functional norm whose normalized_shape is read from the input ---------------------------------------

class ShapeReadNorm(nn.Module):
    """``F.layer_norm(h, h.shape[-1:])`` (``F.rms_norm``) against ``nn.LayerNorm`` (``nn.RMSNorm``) without affine."""

    def __init__(self, width, form, kind="layer"):
        super().__init__()
        self.form, self.kind = form, kind
        self.inp = nn.Linear(16, width)
        self.norm = (nn.LayerNorm if kind == "layer" else nn.RMSNorm)(width, eps=1e-6, elementwise_affine=False)
        self.q = nn.Linear(width, width)

    def forward(self, x):
        h = self.inp(x)
        if self.form == "module":
            return self.q(self.norm(h))
        norm = F.layer_norm if self.kind == "layer" else F.rms_norm
        return self.q(norm(h, h.shape[-1:], eps=1e-6))


def tokens_example(_model):
    return (torch.randn(2, 4, 16),)


# ----- Attention under a fixed mask filled into hand-written scores -----------------------------------------------

LENGTH = 4
CAUSAL = torch.ones(LENGTH, LENGTH, dtype=torch.bool).tril()
VISIBLE = {"causal": CAUSAL, "window": CAUSAL & ~torch.ones(LENGTH, LENGTH, dtype=torch.bool).tril(-2),
           "first_row_masked": CAUSAL & (torch.arange(LENGTH) > 0)[:, None]}
LOWEST = torch.finfo(torch.float32).min
FILLS = {"masked_fill": lambda s, visible: s.masked_fill(~visible, float("-inf")),
         "where": lambda s, visible: torch.where(visible, s, float("-inf")),
         "lowest": lambda s, visible: s.masked_fill(~visible, LOWEST),
         "lowest_where": lambda s, visible: torch.where(visible, s, LOWEST),
         "finfo_min": lambda s, visible: s.masked_fill(visible == 0, torch.finfo(s.dtype).min),    # Hugging Face's
         "large_negative": lambda s, visible: s.masked_fill(~visible, -1e9),
         "masked_fill_": lambda s, visible: s.masked_fill_(~visible, float("-inf"))}


class MaskedAttention(nn.Module):
    """Two-head attention under a fixed mask (``causal``, a ``window`` of 2 keys, or causal with no key for the first
    query): SDPA's ``attn_mask`` or the scores filled as `FILLS` spells it."""

    def __init__(self, width, form, kind="causal"):
        super().__init__()
        self.form = form
        self.register_buffer("visible", VISIBLE[kind])
        self.q, self.k, self.v, self.o = (nn.Linear(width, width, bias=False) for _ in range(4))

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = (f(x).view(batch, length, 2, width // 2).transpose(1, 2) for f in (self.q, self.k, self.v))
        if self.form == "sdpa":
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=self.visible)
        elif self.form == "is_causal":
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            scores = FILLS[self.form](q @ k.transpose(-1, -2) * (width // 2) ** -0.5, self.visible)
            out = scores.softmax(-1) @ v
        return self.o(out.transpose(1, 2).reshape(batch, length, width))


def attention_example(model):
    return (torch.randn(2, LENGTH, model.q.in_features),)


class FixedScores(nn.Module):
    """Two-head causal attention whose scores are the input's own (query = its first 4 features, key = its last 4),
    the hidden keys filled with the dtype's lowest value."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("visible", CAUSAL)
        self.v, self.o = nn.Linear(8, width, bias=False), nn.Linear(width, width, bias=False)

    def forward(self, x):
        batch, length, width = x.shape
        q, k = (f.reshape(batch, length, 2, 2).transpose(1, 2) for f in (x[..., :4], x[..., 4:]))
        v = self.v(x).view(batch, length, 2, -1).transpose(1, 2)
        out = (q @ k.transpose(-1, -2)).masked_fill(~self.visible, LOWEST).softmax(-1) @ v
        return self.o(out.transpose(1, 2).reshape(batch, length, -1))


def tied_scores_example(_model):
    """Query 0's one visible key scores exactly the lowest value in both heads."""
    x = torch.zeros(2, LENGTH, 8)
    x[:, 0, (0, 2)] = 2.0 ** 63
    x[:, 0, (4, 6)] = -(2 - 2.0 ** -23) * 2.0 ** 64
    return (x,)


# ----- Mamba2: ssd_minimal's segment-sum mask, filled with -inf and read by exp -----------------------------------

SEQ = 4
LOWER = torch.tril(torch.ones(SEQ, SEQ, dtype=torch.bool))


class SegmentSum(nn.Module):
    def __init__(self, width, fill=-torch.inf, by_batch=False):
        super().__init__()
        self.fill, self.by_batch = fill, by_batch
        if by_batch:
            self.register_buffer("cutoffs", (~LOWER).long() * 3)
        self.a = nn.Linear(3, 2, bias=False)
        self.x = nn.Linear(3, width, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def hidden(self, u):
        return u.size(0) < self.cutoffs if self.by_batch else ~LOWER

    def forward(self, u):
        cs = torch.cumsum(torch.sigmoid(self.a(u)), dim=1).transpose(1, 2)
        gap = cs.unsqueeze(-1) - cs.unsqueeze(-2)
        decay = torch.exp(gap.masked_fill(self.hidden(u), self.fill))
        return self.out(torch.einsum("bls,bsp->blp", decay.mean(1), self.x(u)))


def sequence_example(_model):
    return (torch.randn(2, SEQ, 3),)
