import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 64
SEQ_LEN = 16
N_HEADS = 4
ROTARY_PCT = 0.25
ROTARY_BASE = 10000.0
MLP_RATIO = 4
LN_EPS = 1e-5
INIT_STD = 0.02


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.head_dim = width // N_HEADS
        self.rotary_ndims = int(self.head_dim * ROTARY_PCT)
        self.norm_factor = math.sqrt(self.head_dim)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.dense = nn.Linear(width, width)
        inv_freq = 1.0 / (ROTARY_BASE ** (torch.arange(0, self.rotary_ndims, 2).float() / self.rotary_ndims))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def rope(self, x, cos, sin):
        x_rot, x_pass = x[..., :self.rotary_ndims], x[..., self.rotary_ndims:]
        x_rot = x_rot * cos + rotate_half(x_rot) * sin
        return torch.cat((x_rot, x_pass), dim=-1)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (proj(x).view(B, T, N_HEADS, self.head_dim).transpose(1, 2)
                   for proj in (self.query, self.key, self.value))
        positions = torch.arange(SEQ_LEN, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(positions, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos(), emb.sin()
        q, k = self.rope(q, cos, sin), self.rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0 / self.norm_factor)
        return self.dense(y.transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.dense_h_to_4h = nn.Linear(width, MLP_RATIO * width)
        self.dense_4h_to_h = nn.Linear(MLP_RATIO * width, width)

    def forward(self, x):
        return self.dense_4h_to_h(F.gelu(self.dense_h_to_4h(x)))


class Layer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(width, eps=LN_EPS)
        self.post_attention_layernorm = nn.LayerNorm(width, eps=LN_EPS)
        self.attention = Attention(width)
        self.mlp = MLP(width)

    def forward(self, x):
        return x + self.attention(self.input_layernorm(x)) + self.mlp(self.post_attention_layernorm(x))


class Model(nn.Module):
    def __init__(self, width=64, depth=2):
        super().__init__()
        self.embed_in = nn.Embedding(VOCAB, width)
        self.layers = nn.ModuleList([Layer(width) for _ in range(depth)])
        self.final_layer_norm = nn.LayerNorm(width, eps=LN_EPS)
        self.embed_out = nn.Linear(width, VOCAB, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=INIT_STD)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, idx):
        x = self.embed_in(idx)
        for layer in self.layers:
            x = layer(x)
        return self.embed_out(self.final_layer_norm(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=64, depth=2)
    idx = torch.randint(0, VOCAB, (2, SEQ_LEN))
    logits = model(idx)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), idx.roll(-1, dims=1).reshape(-1))
    loss.backward()
    print(tuple(logits.shape), loss.item())
    for name, p in model.named_parameters():
        print(name, tuple(p.shape))
