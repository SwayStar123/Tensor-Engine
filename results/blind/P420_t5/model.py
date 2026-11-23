import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 32
HEADS = 2
FF_MULT = 4
NUM_BUCKETS = 8
MAX_DISTANCE = 16
NORM_EPS = 1e-6
BATCH = 2
SRC_LEN = 4
TGT_LEN = 3


def relative_position_bucket(relative_position, bidirectional, num_buckets, max_distance):
    buckets = torch.zeros_like(relative_position)
    if bidirectional:
        num_buckets //= 2
        buckets = buckets + (relative_position > 0).to(torch.long) * num_buckets
        relative_position = torch.abs(relative_position)
    else:
        relative_position = -torch.min(relative_position, torch.zeros_like(relative_position))
    max_exact = num_buckets // 2
    is_small = relative_position < max_exact
    if_large = max_exact + (torch.log(relative_position.float() / max_exact) / math.log(max_distance / max_exact)
                            * (num_buckets - max_exact)).to(torch.long)
    if_large = torch.min(if_large, torch.full_like(if_large, num_buckets - 1))
    return buckets + torch.where(is_small, relative_position, if_large)


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        return self.weight * (x * torch.rsqrt(variance + NORM_EPS))


class Attention(nn.Module):
    def __init__(self, width, causal):
        super().__init__()
        self.register_buffer("visible", torch.ones(TGT_LEN, TGT_LEN, dtype=torch.bool).tril() if causal else None)
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.o = nn.Linear(width, width, bias=False)

    def forward(self, x, memory, position_bias=None):
        batch, queries, width = x.shape
        keys = memory.shape[1]
        q = self.q(x).view(batch, queries, HEADS, width // HEADS).transpose(1, 2)
        k = self.k(memory).view(batch, keys, HEADS, width // HEADS).transpose(1, 2)
        v = self.v(memory).view(batch, keys, HEADS, width // HEADS).transpose(1, 2)
        bias = None
        if position_bias is not None:
            bias = position_bias.permute(2, 0, 1).unsqueeze(0)
            if self.visible is not None:
                bias = bias.masked_fill(~self.visible, float("-inf"))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=1.0)
        return self.o(out.transpose(1, 2).reshape(batch, queries, width))


class FeedForward(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.wi = nn.Linear(width, FF_MULT * width, bias=False)
        self.wo = nn.Linear(FF_MULT * width, width, bias=False)

    def forward(self, x):
        return self.wo(F.relu(self.wi(x)))


class EncoderBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attn_norm = RMSNorm(width)
        self.attn = Attention(width, causal=False)
        self.ff_norm = RMSNorm(width)
        self.ff = FeedForward(width)

    def forward(self, x, position_bias):
        h = self.attn_norm(x)
        x = x + self.attn(h, h, position_bias)
        return x + self.ff(self.ff_norm(x))


class DecoderBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.self_attn_norm = RMSNorm(width)
        self.self_attn = Attention(width, causal=True)
        self.cross_attn_norm = RMSNorm(width)
        self.cross_attn = Attention(width, causal=False)
        self.ff_norm = RMSNorm(width)
        self.ff = FeedForward(width)

    def forward(self, x, memory, position_bias):
        h = self.self_attn_norm(x)
        x = x + self.self_attn(h, h, position_bias)
        x = x + self.cross_attn(self.cross_attn_norm(x), memory)
        return x + self.ff(self.ff_norm(x))


class Stack(nn.Module):
    def __init__(self, width, depth, decoder):
        super().__init__()
        self.decoder = decoder
        self.relative_attention_bias = nn.Embedding(NUM_BUCKETS, HEADS)
        self.blocks = nn.ModuleList([(DecoderBlock if decoder else EncoderBlock)(width) for _ in range(depth)])
        self.final_norm = RMSNorm(width)

    def position_bias(self, queries, keys, device):
        context = torch.arange(queries, dtype=torch.long, device=device)[:, None]
        memory = torch.arange(keys, dtype=torch.long, device=device)[None, :]
        buckets = relative_position_bucket(memory - context, not self.decoder, NUM_BUCKETS, MAX_DISTANCE)
        return self.relative_attention_bias(buckets)

    def forward(self, x, memory=None):
        bias = self.position_bias(x.shape[1], x.shape[1], x.device)
        for block in self.blocks:
            x = block(x, memory, bias) if self.decoder else block(x, bias)
        return self.final_norm(x)


class Model(nn.Module):
    def __init__(self, width=64, depth=2):
        super().__init__()
        self.width = width
        self.shared = nn.Embedding(VOCAB, width)
        self.encoder = Stack(width, depth, decoder=False)
        self.decoder = Stack(width, depth, decoder=True)
        self.lm_head = nn.Linear(width, VOCAB, bias=False)
        self.lm_head.weight = self.shared.weight
        self.head_scale = width ** -0.5
        self.reset_parameters()

    def reset_parameters(self):
        d_model, d_kv, d_ff = self.width, self.width // HEADS, FF_MULT * self.width
        nn.init.normal_(self.shared.weight, std=1.0)
        for module in self.modules():
            if isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)
            elif isinstance(module, Attention):
                nn.init.normal_(module.q.weight, std=(d_model * d_kv) ** -0.5)
                nn.init.normal_(module.k.weight, std=d_model ** -0.5)
                nn.init.normal_(module.v.weight, std=d_model ** -0.5)
                nn.init.normal_(module.o.weight, std=(HEADS * d_kv) ** -0.5)
            elif isinstance(module, FeedForward):
                nn.init.normal_(module.wi.weight, std=d_model ** -0.5)
                nn.init.normal_(module.wo.weight, std=d_ff ** -0.5)
            elif isinstance(module, Stack):
                nn.init.normal_(module.relative_attention_bias.weight, std=d_model ** -0.5)

    def forward(self, tokens, decoder_tokens):
        memory = self.encoder(self.shared(tokens))
        hidden = self.decoder(self.shared(decoder_tokens), memory)
        return self.lm_head(hidden * self.head_scale)


if __name__ == "__main__":
    model = Model(width=64, depth=2)
    tokens = torch.randint(0, VOCAB, (BATCH, SRC_LEN))
    decoder_tokens = torch.randint(0, VOCAB, (BATCH, TGT_LEN))
    targets = torch.randint(0, VOCAB, (BATCH, TGT_LEN))
    logits = model(tokens, decoder_tokens)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), targets.reshape(-1))
    loss.backward()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    optimizer.step()
    print(tuple(logits.shape), loss.item(), sum(p.numel() for p in model.parameters()))
