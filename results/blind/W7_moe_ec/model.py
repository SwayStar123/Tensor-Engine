import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE = 8          # image side (pixels)
PATCH = 4          # patch side: (IMAGE // PATCH) ** 2 = 4 patches, plus one class token = 5 tokens per image
CHANNELS = 3
CLASSES = 10
BATCH = 4          # images per training step
HEADS = 2          # attention heads (fixed); head dim = width // HEADS
TOP_K = 2          # average experts per token: each expert takes capacity = tokens * TOP_K // experts tokens
EXPERT_RATIO = 2   # each expert's hidden size = EXPERT_RATIO * width
LN_EPS = 1e-5


def _normal(weight, std):
    with torch.no_grad():
        weight.normal_(0.0, std)


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (f(x).view(b, t, HEADS, d // HEADS).transpose(1, 2) for f in (self.q, self.k, self.v))
        y = F.scaled_dot_product_attention(q, k, v)          # softmax(q k^T / sqrt(head_dim)) v
        return self.proj(y.transpose(1, 2).reshape(b, t, d))


class ExpertChoiceMoE(nn.Module):
    """Expert-choice routing (Zhou et al. 2022): a softmax over the experts gives every token's affinity to every
    expert; each expert takes the `capacity` tokens of the whole batch with the highest affinity to it, runs them
    through its bias-free GELU MLP, scales each output by that token's affinity, and adds it back at the token.
    A token can be taken by 0, 1 or several experts."""

    def __init__(self, width, experts):
        super().__init__()
        hidden = EXPERT_RATIO * width
        self.experts = experts
        self.router = nn.Linear(width, experts, bias=False)
        self.up = nn.Parameter(torch.empty(experts, hidden, width))      # expert e: hidden x width
        self.down = nn.Parameter(torch.empty(experts, width, hidden))    # expert e: width x hidden

    def forward(self, x):
        b, t, d = x.shape
        rows = x.reshape(-1, d)                                          # (tokens, width), tokens = b * t
        capacity = rows.shape[0] * TOP_K // self.experts
        probs = torch.softmax(self.router(rows), dim=-1)                 # (tokens, experts)
        gates, index = torch.topk(probs.t(), capacity, dim=-1)           # (experts, capacity): each expert's tokens
        chosen = rows[index]                                             # (experts, capacity, width)
        h = F.gelu(torch.bmm(chosen, self.up.transpose(1, 2)))           # (experts, capacity, hidden)
        y = torch.bmm(h, self.down.transpose(1, 2)) * gates.unsqueeze(-1)
        out = torch.zeros_like(rows).index_add_(0, index.reshape(-1), y.reshape(-1, d))
        return out.reshape(b, t, d)


class Block(nn.Module):
    def __init__(self, width, experts):
        super().__init__()
        self.ln1 = nn.LayerNorm(width, eps=LN_EPS)
        self.attn = Attention(width)
        self.ln2 = nn.LayerNorm(width, eps=LN_EPS)
        self.moe = ExpertChoiceMoE(width, experts)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.moe(self.ln2(x))


class Model(nn.Module):
    def __init__(self, width=32, depth=1, experts=4):
        super().__init__()
        patches = (IMAGE // PATCH) ** 2
        self.patch = nn.Conv2d(CHANNELS, width, PATCH, stride=PATCH)
        self.cls_token = nn.Parameter(torch.empty(1, 1, width))
        self.pos_embed = nn.Parameter(torch.empty(1, patches + 1, width))
        self.blocks = nn.ModuleList(Block(width, experts) for _ in range(depth))
        self.ln_f = nn.LayerNorm(width, eps=LN_EPS)
        self.head = nn.Linear(width, CLASSES)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):               # std 1/sqrt(fan_in), zero bias
                _normal(module.weight, 1.0 / math.sqrt(module.weight[0].numel()))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, ExpertChoiceMoE):                    # std 1/sqrt(fan_in) per expert matrix
                _normal(module.up, 1.0 / math.sqrt(module.up.shape[2]))
                _normal(module.down, 1.0 / math.sqrt(module.down.shape[2]))
        _normal(self.cls_token, 0.02)
        _normal(self.pos_embed, 0.02)

    def forward(self, image):
        x = self.patch(image).flatten(2).transpose(1, 2)                  # (batch, patches, width)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x)[:, 0])


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=32, depth=2, experts=4)
    image = torch.randn(BATCH, CHANNELS, IMAGE, IMAGE)
    logits = model(image)
    assert logits.shape == (BATCH, CLASSES)
    F.cross_entropy(logits, torch.arange(BATCH) % CLASSES).backward()
    for name, p in model.named_parameters():
        print(f"{name:28s} {tuple(p.shape)!s:16s} std={p.detach().std().item():.4f} grad={p.grad.norm().item():.2e}")
