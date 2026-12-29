"""Constructs from real models (`tests/test_frontend_cases_misc.py`): a VAE's reparameterisation noise and loss
reduction and a DiT-style label drop, each with the form the frontend already traced; edge-list message passing,
MLP-Mixer token mixing and expert-choice routing in each spelling the cases wrote."""
import torch
import torch.nn as nn
import torch.nn.functional as F

AXES = {"width": (32, 64), "depth": (1, 2)}
DATA, LATENT, BATCH, CLASSES, DROP = 16, 4, 8, 10, 0.1


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, 2 * width)
        self.fc2 = nn.Linear(2 * width, width)

    def forward(self, h):
        return h + self.fc2(torch.relu(self.fc1(self.norm(h))))


class VAE(nn.Module):
    """The concession: reparameterisation noise as an input. ``loss``: the per-example loss, its batch "mean" or
    "sum", the batch-"centred" loss, or the "tuple" (reconstruction, kl)."""
    def __init__(self, width, depth, loss="example"):
        super().__init__()
        self.loss = loss
        self.inp = nn.Linear(DATA, width)
        self.encoder = nn.ModuleList(Block(width) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.mu = nn.Linear(width, LATENT)
        self.logvar = nn.Linear(width, LATENT)
        self.latent = nn.Linear(LATENT, width)
        self.decoder = nn.ModuleList(Block(width) for _ in range(depth))
        self.out = nn.Linear(width, DATA)

    def encode(self, x):
        h = self.inp(x)
        for block in self.encoder:
            h = block(h)
        h = self.norm(h)
        return self.mu(h), 5.0 * torch.tanh(self.logvar(h) / 5.0)

    def forward(self, x, noise):
        return self.step(x, *self.encode(x), noise)

    def step(self, x, mu, logvar, noise):
        h = self.latent(mu + torch.exp(0.5 * logvar) * noise)
        for block in self.decoder:
            h = block(h)
        reconstruction = ((self.out(h) - x) ** 2).mean(-1)
        kl = -0.5 * (1 + logvar - mu ** 2 - torch.exp(logvar)).sum(-1)
        if self.loss == "tuple":
            return reconstruction, kl
        example = reconstruction + kl
        if self.loss == "example":
            return example
        if self.loss == "mean":
            return example.mean()
        if self.loss == "sum":
            return example.sum()
        return example - example.mean()      # "centred": a batch statistic


class DrawnVAE(VAE):
    """The noise drawn in the forward: "randn_like", "randn" (of ``mu.shape``) or "normal_" (of a fresh
    ``zeros_like``)."""
    def __init__(self, width, depth, draw="randn_like", loss="example"):
        super().__init__(width, depth, loss)
        self.draw = draw

    def forward(self, x):
        mu, logvar = self.encode(x)
        if self.draw == "randn_like":
            noise = torch.randn_like(mu)
        elif self.draw == "randn":
            noise = torch.randn(mu.shape)
        else:
            noise = torch.zeros_like(mu).normal_()
        return self.step(x, mu, logvar, noise)


def vae_example(model):
    x = torch.randn(BATCH, DATA)
    return (x,) if isinstance(model, DrawnVAE) else (x, torch.randn(BATCH, LATENT))


class LabelDrop(nn.Module):
    """Classifier-free guidance's label drop: each label replaced by the null class with probability ``DROP``, drawn
    in the forward ("rand", "rand_like", "masked_fill") or already applied to the input labels ("input")."""
    def __init__(self, width, form="rand"):
        super().__init__()
        self.form = form
        self.table = nn.Embedding(CLASSES + 1, width)
        self.inp = nn.Linear(DATA, width)
        self.out = nn.Linear(width, DATA)

    def forward(self, x, y):
        if self.form == "rand":
            y = torch.where(torch.rand(y.shape[0]) < DROP, CLASSES, y)
        elif self.form == "rand_like":
            y = torch.where(torch.rand_like(y, dtype=torch.float) < DROP, CLASSES, y)
        elif self.form == "masked_fill":
            y = y.masked_fill(torch.rand(y.shape) < DROP, CLASSES)
        return self.out(torch.relu(self.inp(x) + self.table(y)))


def label_example(model):
    return torch.randn(BATCH, DATA), torch.randint(0, CLASSES + (model.form == "input"), (BATCH,))


class SoapSpreadMLP(nn.Module):
    """`W7_vit_ls_soap/repro_soap_spread_auto.py`: a minimal MLP the case trained with SOAP at a declared spread."""
    def __init__(self, width=32):
        super().__init__()
        self.inp = nn.Linear(8, width)
        self.hidden = nn.Linear(width, width)
        self.out = nn.Linear(width, 4)

    def forward(self, x):
        return self.out(torch.relu(self.hidden(torch.relu(self.inp(x)))))


class SquaredError(nn.Module):
    """`W7_vae/repro_batch_mean_loss.py`: the squared error's mean over the batch and features ("mean"), or per
    example ("example")."""
    def __init__(self, width, loss="mean"):
        super().__init__()
        self.loss = loss
        self.a = nn.Linear(DATA, width)
        self.b = nn.Linear(width, DATA)

    def forward(self, x):
        error = (self.b(torch.relu(self.a(x))) - x) ** 2
        return error.mean() if self.loss == "mean" else error.mean(-1)


class EdgeList(nn.Module):
    """`W7_gnn/repro_edge_index_input.py`: messages gathered at an input edge list's senders ("getitem",
    "index_select", "gather"), summed at its receivers."""
    def __init__(self, width, form="getitem"):
        super().__init__()
        self.form = form
        self.enc = nn.Linear(4, width)
        self.head = nn.Linear(width, 1)

    def forward(self, x, src, dst):
        h = self.enc(x)
        if self.form == "getitem":
            messages = h[src]
        elif self.form == "index_select":
            messages = h.index_select(0, src)
        else:
            messages = torch.gather(h, 0, src[:, None].expand(-1, h.shape[1]))
        return self.head(h + torch.zeros_like(h).index_add_(0, dst, messages))


def edge_example(_model, nodes=6, edges=10):
    src, dst = torch.randint(0, nodes, (2, edges))
    return torch.randn(nodes, 4), src, dst


class TokenMixing(nn.Module):
    """`W7_mixer/repro_token_mixing.py` and `probe_forms.py`: a learned map over the 16 patches, as an nn.Linear,
    F.linear, a 1x1 Conv1d or ``w @ x``."""
    def __init__(self, width, form="linear"):
        super().__init__()
        self.form = form
        self.stem = nn.Conv2d(3, width, 2, stride=2)
        self.mix = nn.Conv1d(16, 16, 1) if form == "conv1d" else nn.Linear(16, 16)
        self.head = nn.Linear(width, 10)

    def forward(self, image):
        x = self.stem(image).flatten(2).transpose(1, 2)            # (batch, 16 patches, width)
        if self.form == "linear":
            mixed = self.mix(x.transpose(1, 2)).transpose(1, 2)
        elif self.form == "functional":
            mixed = F.linear(x.transpose(1, 2), self.mix.weight).transpose(1, 2)
        elif self.form == "conv1d":
            mixed = self.mix(x)
        else:
            mixed = self.mix.weight @ x
        return self.head((x + mixed).mean(dim=1))


class ExpertChoice(nn.Module):
    """`W7_moe_ec/repro_ec_*.py`: expert-choice routing (each expert takes its ``capacity`` tokens of highest
    affinity), dispatched by a gather ("gather"), a top-k over the tokens' axis 0 ("dim0"), a one-hot matrix
    ("onehot"), a dense mask ("mask"), or a dense threshold from an argsort ("argsort") or a sort ("threshold")."""
    def __init__(self, width, form="gather", experts=4, k=2):
        super().__init__()
        self.form, self.experts, self.k = form, experts, k
        self.embed = nn.Embedding(32, width)
        self.router = nn.Linear(width, experts, bias=False)
        self.up = nn.Parameter(torch.randn(experts, 2 * width, width) / width ** 0.5)
        self.down = nn.Parameter(torch.randn(experts, width, 2 * width) / (2 * width) ** 0.5)
        self.head = nn.Linear(width, 32, bias=False)

    def forward(self, tokens):
        h = self.embed(tokens)
        rows = h.reshape(-1, h.shape[-1])
        capacity = rows.shape[0] * self.k // self.experts
        probs = torch.softmax(self.router(rows), dim=-1)
        if self.form in ("gather", "dim0"):
            gates, index = torch.topk(probs.t(), capacity, dim=-1) if self.form == "gather" else (
                t.t() for t in torch.topk(probs, capacity, dim=0))
            y = torch.bmm(F.gelu(torch.bmm(rows[index], self.up.transpose(1, 2))), self.down.transpose(1, 2))
            out = torch.zeros_like(rows).index_add_(0, index.reshape(-1),
                                                    (y * gates.unsqueeze(-1)).reshape(-1, rows.shape[-1]))
        elif self.form == "onehot":
            gates, index = torch.topk(probs.t(), capacity, dim=-1)
            dispatch = F.one_hot(index, rows.shape[0]).to(rows.dtype)
            y = F.gelu(dispatch @ rows @ self.up.transpose(1, 2)) @ self.down.transpose(1, 2)
            out = (dispatch * gates.unsqueeze(-1)).reshape(-1, rows.shape[0]).t() @ y.reshape(-1, rows.shape[-1])
        else:
            if self.form == "mask":
                index = torch.topk(probs.t(), capacity, dim=-1).indices
                mask = torch.zeros_like(probs.t()).scatter(-1, index, 1.0).t()
            elif self.form == "argsort":
                order = probs.t().argsort(dim=-1, descending=True)
                mask = (probs.t() >= probs.t().gather(-1, order[:, capacity - 1:capacity])).t()
            else:
                ranked = torch.sort(probs.t(), dim=-1, descending=True).values
                mask = (probs.t() >= ranked[:, capacity - 1:capacity]).t()
            y = F.gelu(rows @ self.up.transpose(1, 2)) @ self.down.transpose(1, 2)
            out = ((probs * mask).t().unsqueeze(-1) * y).sum(0)
        return self.head(h + out.reshape(h.shape))


class KMaxPooling(nn.Module):
    """A selection over a linear map's output that routes nothing: the 2 largest of each feature over the tokens,
    pooled ("topk", "sort"), the pool gating a token mean ("gated"), or each token's heads in order ("heads")."""
    def __init__(self, width, form="topk"):
        super().__init__()
        self.form = form
        self.embed = nn.Embedding(32, width)
        self.proj = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 32, bias=False)

    def forward(self, tokens):
        h = self.embed(tokens)
        z = self.proj(h)
        if self.form == "heads":
            pooled = torch.topk(z.unflatten(-1, (4, -1)), 4, dim=2).values.flatten(2).mean(1)
        elif self.form == "sort":
            pooled = torch.sort(z, dim=1).values[:, -2:].mean(1)
        else:
            pooled = torch.topk(z, 2, dim=1).values.mean(1)
        return self.head(pooled * h.mean(1) if self.form == "gated" else pooled)


class TokenSelection(nn.Module):
    """A top-k over the tokens: a one-output scorer's, keeping the selected tokens of the scorer's input by indexing
    ("prune_index") or a gather ("prune_gather"), or a router's, its first member's selection gathering a projection's
    tokens ("gather") or its values gating the projection through exp ("exp") or a softmax ("softmax"); a router's
    selection over the batch axis ("batch") gating the projection through exp."""
    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.embed = nn.Embedding(32, width)
        self.router = nn.Linear(width, 1 if form.startswith("prune") else 4, bias=False)
        self.up = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 32, bias=False)

    def forward(self, tokens):
        h = self.embed(tokens)
        values, index = torch.topk(self.router(h), 2, dim=0 if self.form == "batch" else 1)
        if self.form == "batch":
            kept = self.up(h)[:2] * values[..., :1].exp()
        elif self.form == "prune_index":
            kept = h[torch.arange(h.shape[0])[:, None], index[..., 0]]
        elif self.form == "prune_gather":
            kept = torch.gather(h, 1, index[..., :1].expand(-1, -1, h.shape[-1]))
        elif self.form == "gather":
            kept = torch.gather(self.up(h), 1, index[..., :1].expand(-1, -1, h.shape[-1]))
        else:
            gate = values[..., :1].exp() if self.form == "exp" else F.softmax(values[..., :1], 1)
            kept = self.up(h)[:, :2] * gate
        return self.head(kept.mean(1))
