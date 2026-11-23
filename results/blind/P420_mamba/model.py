import math

import torch
from torch import nn
import torch.nn.functional as F

VOCAB = 16
SEQ = 6
BATCH = 2
D_STATE = 4
EXPAND = 2
D_CONV = 4
DT_DIV = 16
DT_MIN = 1e-3
DT_MAX = 1e-1
NORM_EPS = 1e-5


def normal_(weight, fan_in):
    nn.init.normal_(weight, mean=0.0, std=fan_in ** -0.5)


def states(v):
    return v.unsqueeze(-1).expand(-1, -1, -1, D_STATE)


class Mixer(nn.Module):
    def __init__(self, width):
        super().__init__()
        inner = EXPAND * width
        dt_rank = width // DT_DIV
        self.in_proj = nn.Linear(width, 2 * inner, bias=False)
        self.conv_weight = nn.Parameter(torch.empty(inner, D_CONV))
        self.conv_bias = nn.Parameter(torch.empty(inner))
        self.dt_in = nn.Linear(inner, dt_rank, bias=False)
        self.B_proj = nn.Linear(inner, D_STATE, bias=False)
        self.C_proj = nn.Linear(inner, D_STATE, bias=False)
        self.dt_proj = nn.Linear(dt_rank, inner, bias=True)
        self.D = nn.Parameter(torch.empty(inner))
        self.out_proj = nn.Linear(inner, width, bias=False)

        normal_(self.in_proj.weight, width)
        normal_(self.conv_weight, D_CONV)
        nn.init.zeros_(self.conv_bias)
        for proj in (self.dt_in, self.B_proj, self.C_proj):
            normal_(proj.weight, inner)
        normal_(self.dt_proj.weight, dt_rank)
        with torch.no_grad():
            dt = torch.exp(torch.rand(inner) * (math.log(DT_MAX) - math.log(DT_MIN)) + math.log(DT_MIN))
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            self.D.fill_(1.0)
        normal_(self.out_proj.weight, inner)

    def causal_conv(self, x):
        windows = F.pad(x, (0, 0, D_CONV - 1, 0)).unfold(1, D_CONV, 1)
        return (windows * self.conv_weight).sum(-1) + self.conv_bias

    def scan(self, decay, drive):
        h = drive[:, 0]
        hs = [h.unsqueeze(1)]
        for t in range(1, SEQ):
            h = decay[:, t] * h + drive[:, t]
            hs.append(h.unsqueeze(1))
        return torch.cat(hs, dim=1)

    def forward(self, u):
        x, z = self.in_proj(u).chunk(2, dim=-1)
        x = F.silu(self.causal_conv(x))
        s = self.dt_proj(self.dt_in(x))
        delta = F.softplus(s)
        decay = states(torch.sigmoid(-s))
        drive = states(delta * x) * self.B_proj(x).unsqueeze(2)
        h = self.scan(decay, drive)
        y = (h * self.C_proj(x).unsqueeze(2)).sum(-1) + x * self.D
        return self.out_proj(y * F.silu(z))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=NORM_EPS)
        self.mixer = Mixer(width)

    def forward(self, h):
        return h + self.mixer(self.norm(h))


class Model(nn.Module):
    def __init__(self, width=64, depth=2):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList([Block(width) for _ in range(depth)])
        self.norm_f = nn.RMSNorm(width, eps=NORM_EPS)
        self.head = nn.Linear(width, VOCAB, bias=False)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=1.0)
        normal_(self.head.weight, width)

    def forward(self, tokens):
        h = self.embedding(tokens)
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm_f(h))


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=64, depth=2)
    tokens = torch.randint(0, VOCAB, (BATCH, SEQ))
    logits = model(tokens)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), tokens.roll(-1, 1).reshape(-1))
    loss.backward()
    mixer = model.blocks[0].mixer
    with torch.no_grad():
        x, _ = mixer.in_proj(model.blocks[0].norm(model.embedding(tokens))).chunk(2, dim=-1)
        conv = F.conv1d(x.transpose(1, 2), mixer.conv_weight.unsqueeze(1), mixer.conv_bias, padding=D_CONV - 1,
                        groups=x.shape[-1])[:, :, :SEQ].transpose(1, 2)
        assert torch.allclose(conv, mixer.causal_conv(x), atol=1e-6)
        x = F.silu(conv)
        delta = F.softplus(mixer.dt_proj(mixer.dt_in(x)))
        B = mixer.B_proj(x)
        A = -torch.ones(x.shape[-1], D_STATE)
        h, ref = torch.zeros(BATCH, x.shape[-1], D_STATE), []
        for t in range(SEQ):
            h = torch.exp(delta[:, t].unsqueeze(-1) * A) * h + (delta[:, t] * x[:, t]).unsqueeze(-1) * B[:, t].unsqueeze(1)
            ref.append(h)
        s = mixer.dt_proj(mixer.dt_in(x))
        got = mixer.scan(states(torch.sigmoid(-s)), states(delta * x) * B.unsqueeze(2))
        assert torch.allclose(got, torch.stack(ref, 1), atol=1e-6)
    print("loss", loss.item(), "params", sum(p.numel() for p in model.parameters()))
