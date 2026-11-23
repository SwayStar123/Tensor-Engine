import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 64
SEQ = 8
BATCH = 4
HEADS = 2
FF_MULT = 4
ROPE_BASE = 10000.0
NORM_EPS = 1e-6
ATTN_SOFTCAP = 50.0
FINAL_SOFTCAP = 30.0
INIT_STD = 0.02


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.eps = NORM_EPS
        self.weight = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * (1.0 + self.weight)


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.head_dim = width // HEADS
        self.scaling = self.head_dim ** -0.5
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)
        self.register_buffer("inv_freq", 1.0 / (ROPE_BASE ** (torch.arange(0, self.head_dim, 2).float()
                                                                / self.head_dim)))

    def rope(self, x):
        positions = torch.arange(x.shape[-2])
        freqs = positions[:, None].float() * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        return x * emb.cos()[None, None] + rotate_half(x) * emb.sin()[None, None]

    def forward(self, x):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, HEADS, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, HEADS, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, HEADS, self.head_dim).transpose(1, 2)
        q, k = self.rope(q), self.rope(k)
        scores = (q @ k.transpose(-1, -2)) * self.scaling
        scores = ATTN_SOFTCAP * torch.tanh(scores / ATTN_SOFTCAP)
        probs = scores.softmax(-1)
        return self.o_proj((probs @ v).transpose(1, 2).reshape(b, t, -1))


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate_proj = nn.Linear(width, FF_MULT * width, bias=False)
        self.up_proj = nn.Linear(width, FF_MULT * width, bias=False)
        self.down_proj = nn.Linear(FF_MULT * width, width, bias=False)

    def forward(self, x):
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.input_layernorm = RMSNorm(width)
        self.attn = Attention(width)
        self.pre_feedforward_layernorm = RMSNorm(width)
        self.mlp = MLP(width)

    def forward(self, x):
        x = x + self.attn(self.input_layernorm(x))
        return x + self.mlp(self.pre_feedforward_layernorm(x))


class Model(nn.Module):
    def __init__(self, width=64, depth=2):
        super().__init__()
        self.embed_scale = math.sqrt(width)
        self.head_multiplier = 1.0
        self.embed = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.norm = RMSNorm(width)
        self.lm_head = nn.Linear(width, VOCAB, bias=False)
        self.lm_head.weight = self.embed.weight
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=INIT_STD)

    def forward(self, tokens):
        x = self.embed(tokens) * self.embed_scale
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.norm(x)) * self.head_multiplier
        return FINAL_SOFTCAP * torch.tanh(logits / FINAL_SOFTCAP)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=64, depth=2)
    tokens = torch.randint(0, VOCAB, (BATCH, SEQ))
    logits = model(tokens)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), tokens.roll(-1, 1).reshape(-1))
    loss.backward()
    print(tuple(logits.shape), loss.item())
    print(sorted(name for name, _ in model.named_parameters()))
