"""Equivalent spellings of broadcasts over inserted size-1 axes (wave 7: Mamba-2's state write, DiT's tokens-first
modulate, a GNN's pairwise message input, a U-Net's single-head attention), each with the form the frontend already
traced."""
import torch
import torch.nn as nn
import torch.nn.functional as F

STATES, OTHER, HEADDIM, SEQ, NODES = 4, 3, 8, 6, 6


def tokens_example(model):
    return (torch.randn(2, SEQ, model.features),)


# ----- outer products and sums of operands broadcast along different axes (Mamba-2's state write) -------------------

OUTER = {
    "mul": lambda x, b, c: x.unsqueeze(-1) * b.unsqueeze(2),
    "mul_reversed": lambda x, b, c: b.unsqueeze(2) * x.unsqueeze(-1),
    "mul_none": lambda x, b, c: x[..., None] * b[:, :, None, :],
    "mul_expand": lambda x, b, c: x.unsqueeze(-1).expand(-1, -1, -1, STATES) * b.unsqueeze(2).expand(
        -1, -1, x.shape[-1], -1),
    "add": lambda x, b, c: x.unsqueeze(-1) + b.unsqueeze(2),
    "add_reversed": lambda x, b, c: b.unsqueeze(2) + x.unsqueeze(-1),
    "add_expand": lambda x, b, c: x.unsqueeze(-1).expand(-1, -1, -1, STATES) + b.unsqueeze(2).expand(
        -1, -1, x.shape[-1], -1),
    "three": lambda x, b, c: (x[..., None, None] * b[:, :, None, :, None] * c[:, :, None, None, :]).sum(-1),
    "three_reversed": lambda x, b, c: (c[:, :, None, None, :] * (b[:, :, None, :, None] * x[..., None, None])).sum(-1),
    "three_expand": lambda x, b, c: (x[..., None, None].expand(-1, -1, -1, STATES, OTHER)
                                     * b[:, :, None, :, None].expand(-1, -1, x.shape[-1], -1, OTHER)
                                     * c[:, :, None, None, :].expand(-1, -1, x.shape[-1], STATES, -1)).sum(-1),
}


class Outer(nn.Module):
    features = 3

    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.x = nn.Linear(self.features, width, bias=False)
        self.B = nn.Linear(self.features, STATES, bias=False)
        self.C = nn.Linear(self.features, OTHER, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        return self.out(OUTER[self.form](self.x(u), self.B(u), self.C(u)).sum(-1))


class HeadWrite(nn.Module):
    """`W7_mamba2/repro_double_unsqueeze.py`: x (b, T, heads, headdim) outer B (b, T, state), B broadcast over two
    inserted axes ("broadcast") or expanded ("expand"); the heads merged before the read over the state."""
    features = 3

    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.x = nn.Linear(self.features, width, bias=False)
        self.B = nn.Linear(self.features, STATES, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        x = self.x(u)
        x = x.reshape(x.shape[0], x.shape[1], -1, HEADDIM)
        B = self.B(u).unsqueeze(2).unsqueeze(2)
        if self.form == "expand":
            B = B.expand(-1, -1, x.shape[2], HEADDIM, -1)
        state = x.unsqueeze(-1) * B if self.form != "reversed" else B * x.unsqueeze(-1)
        return self.out(state.flatten(2, 3).sum(-1))


class SelectWrite(nn.Module):
    """`W7_mamba2/repro_select_unsqueeze.py`: a per-head scalar times the head's channels at one position, selected
    before the broadcast ("select", "reversed") or after it ("precomputed", the concession)."""
    features = 3

    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.x = nn.Linear(self.features, width, bias=False)
        self.dt = nn.Linear(self.features, width // HEADDIM, bias=False)
        self.out = nn.Linear(width // HEADDIM, 2, bias=False)

    def forward(self, u):
        x = self.x(u)
        x = x.reshape(x.shape[0], x.shape[1], -1, HEADDIM)
        dt = torch.sigmoid(self.dt(u))
        if self.form == "select":
            y = dt[:, 0].unsqueeze(-1) * x[:, 0]
        elif self.form == "reversed":
            y = x[:, 0] * dt[:, 0].unsqueeze(-1)
        else:
            y = (dt.unsqueeze(-1) * x)[:, 0]
        return self.out(y.sum(-1))


class SSD(nn.Module):
    """`W7_mamba2/model.py`'s SSD scan (x from a Linear, not the unfold conv): heads of HEADDIM channels share a decay
    exp(dt A) and a dt; B, C shared over heads. ``form``: "conceded" (model.py's), "broadcast" (the write as an outer
    product of two broadcast operands), "stepwise" (Mamba-2's recurrence, each step's write selected then broadcast)
    or "per_head" (x per head, (b, T, heads, headdim), the heads merged before the read)."""
    features = 16

    def __init__(self, width, form):
        super().__init__()
        self.form, self.inner = form, 2 * width
        self.heads = self.inner // HEADDIM
        self.x_proj = nn.Linear(width, self.inner, bias=False)
        self.B_proj = nn.Linear(width, STATES, bias=False)
        self.C_proj = nn.Linear(width, STATES, bias=False)
        self.dt_proj = nn.Linear(width, self.heads, bias=False)
        self.out_proj = nn.Linear(self.inner, width, bias=False)
        self.encoder = nn.Linear(self.features, width, bias=False)

    def forward(self, u):
        h = self.encoder(u)
        x = F.silu(self.x_proj(h))
        B, C = F.silu(self.B_proj(h)), F.silu(self.C_proj(h))
        dt = torch.sigmoid(self.dt_proj(h))
        return self.out_proj(getattr(self, self.form)(x, dt, -0.5, B, C))

    def conceded(self, x, dt, A, B, C):
        decay = torch.exp(dt * A).repeat_interleave(HEADDIM, dim=-1).unsqueeze(-1).expand(-1, -1, -1, STATES)
        write = (dt.repeat_interleave(HEADDIM, dim=-1) * x).unsqueeze(-1)
        write = write * B.unsqueeze(2).expand(-1, -1, self.inner, -1)
        return (self.scan(decay, write) * C.unsqueeze(2)).sum(-1)

    def broadcast(self, x, dt, A, B, C):
        decay = torch.exp(dt * A).repeat_interleave(HEADDIM, dim=-1).unsqueeze(-1)
        write = (dt.repeat_interleave(HEADDIM, dim=-1) * x).unsqueeze(-1) * B.unsqueeze(2)
        return (self.scan(decay, write) * C.unsqueeze(2)).sum(-1)

    def stepwise(self, x, dt, A, B, C):
        decay = torch.exp(dt * A).repeat_interleave(HEADDIM, dim=-1)
        dt = dt.repeat_interleave(HEADDIM, dim=-1)
        state = (dt[:, 0] * x[:, 0]).unsqueeze(-1) * B[:, 0].unsqueeze(1)
        states = state.unsqueeze(1)
        for i in range(1, SEQ):
            state = decay[:, i].unsqueeze(-1) * state + (dt[:, i] * x[:, i]).unsqueeze(-1) * B[:, i].unsqueeze(1)
            states = torch.cat([states, state.unsqueeze(1)], dim=1)
        return (states * C.unsqueeze(2)).sum(-1)

    def per_head(self, x, dt, A, B, C):
        x = x.reshape(x.shape[0], x.shape[1], self.heads, HEADDIM)
        write = (dt.unsqueeze(-1) * x).unsqueeze(-1) * B.unsqueeze(2).unsqueeze(2)
        return (self.scan(torch.exp(dt * A)[..., None, None], write).flatten(2, 3) * C.unsqueeze(2)).sum(-1)

    @staticmethod
    def scan(decay, write):
        state = write[:, 0]
        states = state.unsqueeze(1)
        for i in range(1, SEQ):
            state = decay[:, i] * state + write[:, i]
            states = torch.cat([states, state.unsqueeze(1)], dim=1)
        return states


# ----- DiT: adaLN modulate on tokens-first activations --------------------------------------------------------------

MODULATE = {
    "batch_first": lambda x, s, b: x * (1 + s.unsqueeze(1)) + b.unsqueeze(1),
    "tokens_first": lambda x, s, b: (x.transpose(0, 1) * (1 + s) + b).transpose(0, 1),
    "tokens_first_reversed": lambda x, s, b: ((1 + s) * x.transpose(0, 1) + b).transpose(0, 1),
    "tokens_first_unsqueezed": lambda x, s, b: (x.transpose(0, 1) * (1 + s).unsqueeze(0)
                                                + b.unsqueeze(0)).transpose(0, 1),
}


class Modulate(nn.Module):
    """`W7_dit/probe_modulate_forms.py`: patch tokens modulated by a conditioning vector, then attention."""

    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.patch = nn.Conv2d(4, width, 2, stride=2)
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.cond = nn.Linear(8, 3 * width)
        self.attn = nn.MultiheadAttention(width, 2, batch_first=True)

    def tokens(self, x):
        return self.patch(x).flatten(2).transpose(1, 2)

    def forward(self, x, c):
        h = self.tokens(x)
        shift, scale, gate = self.cond(c).chunk(3, dim=1)
        m = MODULATE[self.form](self.norm(h), shift, scale)
        return h + gate.unsqueeze(1) * self.attn(m, m, m, need_weights=False)[0]


def modulate_example(_model):
    return torch.randn(2, 4, 8, 8), torch.randn(2, 8)


class TokenModulate(Modulate):
    """`Modulate` of linearly embedded tokens, whose number ``positions`` may grow with a scaling axis."""

    def __init__(self, width, form, positions):
        super().__init__(width, form)
        self.patch, self.positions = nn.Linear(4, width), int(positions)

    def tokens(self, x):
        return self.patch(x)


def token_modulate_example(model):
    return torch.randn(2, model.positions, 4), torch.randn(2, 8)


# ----- GNN: a node's features copied onto the pairwise (receiver, sender) grid --------------------------------------

def pairwise_parts(h, e, form):
    """[h_i, h_j, e_ij] on the (i, j) grid."""
    if form == "repeat":
        r, s = h.unsqueeze(2).repeat(1, 1, NODES, 1), h.unsqueeze(1).repeat(1, NODES, 1, 1)
    elif form == "extent":
        r, s = h.unsqueeze(2).expand(-1, -1, h.shape[1], -1), h.unsqueeze(1).expand(-1, h.shape[1], -1, -1)
    else:
        r, s = h.unsqueeze(2).expand(-1, -1, NODES, -1), h.unsqueeze(1).expand(-1, NODES, -1, -1)
    return [e, s, r] if form == "reversed" else [r, s, e]


class Pairwise(nn.Module):
    """`W7_gnn/probe_variants.py`: one message layer on [h_i, h_j, e_ij], masked by the adjacency and summed over
    senders. ``form``: the concatenation with "expand", "repeat", "extent" (expand to the node count read from the
    input) or "reversed" (expand, parts in reverse order), or "blocks" (the concession: the message Linear as the sum
    of its three column blocks, broadcast implicitly)."""

    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.enc = nn.Linear(4, width)
        self.edge = nn.Linear(3, width)
        if form == "blocks":
            self.receiver, self.sender, self.pair = (nn.Linear(width, width, bias=bias) for bias in (True, False, False))
        else:
            self.message = nn.Linear(3 * width, width)
        self.head = nn.Linear(width, 1)

    def forward(self, nodes, edges, adj):
        h = self.enc(nodes)
        e = self.edge(edges)
        if self.form == "blocks":
            m = self.receiver(h).unsqueeze(2) + self.sender(h).unsqueeze(1) + self.pair(e)
        else:
            m = self.message(torch.cat(pairwise_parts(h, e, self.form), -1))
        return self.head((h + (torch.relu(m) * adj.unsqueeze(-1)).sum(2)).mean(1))


def pairwise_example(_model):
    return torch.randn(4, NODES, 4), torch.randn(4, NODES, NODES, 3), (torch.rand(4, NODES, NODES) < 0.5).float()


class ActivatedCopies(Pairwise):
    """The receiver's copies activated before the concatenation reads them."""

    def __init__(self, width):
        super().__init__(width, "expand")

    def forward(self, nodes, edges, adj):
        h = self.enc(nodes)
        r, s, e = pairwise_parts(h, self.edge(edges), "expand")
        return self.head(self.message(torch.cat([torch.relu(r), s, e], -1)).sum(2).mean(1))


# ----- U-Net: attention over image tokens with heads = 1 ------------------------------------------------------------

class TokenAttention(nn.Module):
    """`W7_unet/repro_single_head_sdpa.py`. ``heads``: 1 or 2 heads split from the channels (b, heads, T, c / heads),
    or None: SDPA on (b, T, c) with no head axis."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.conv_in = nn.Conv2d(3, width, 3, padding=1)
        self.q, self.k, self.v, self.proj = (nn.Linear(width, width) for _ in range(4))
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x):
        x = self.conv_in(x)
        b, c, height, width = x.shape
        tokens = x.reshape(b, c, height * width).transpose(1, 2)
        if self.heads is None:
            a = F.scaled_dot_product_attention(*(f(tokens) for f in (self.q, self.k, self.v)))
        else:
            q, k, v = (f(tokens).view(b, height * width, self.heads, c // self.heads).transpose(1, 2)
                       for f in (self.q, self.k, self.v))
            a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, height * width, c)
        return self.out(x + self.proj(a).transpose(1, 2).reshape(b, c, height, width))


def image_example(_model):
    return (torch.randn(2, 3, 4, 4),)


# ----- kept refusals ------------------------------------------------------------------------------------------------

class ReducedAgainstHeads(nn.Module):
    """A position mean kept as a size-1 axis, broadcast against one position's heads: a reduced axis, not an inserted
    one, so not read as copies of features."""
    features = 3

    def __init__(self, width):
        super().__init__()
        self.x = nn.Linear(self.features, width, bias=False)
        self.g = nn.Linear(self.features, HEADDIM, bias=False)
        self.out = nn.Linear(width // HEADDIM, 2, bias=False)

    def forward(self, u):
        x = self.x(u)
        heads = x.reshape(x.shape[0], x.shape[1], -1, HEADDIM)[:, 0]
        return self.out((self.g(u).mean(1, keepdim=True) * heads).sum(-1))
