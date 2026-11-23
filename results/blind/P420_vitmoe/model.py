import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE = 8          # image side (pixels)
PATCH = 4          # patch side: (IMAGE // PATCH) ** 2 = 4 patches, plus one class token
CHANNELS = 3
CLASSES = 10
HEADS = 2          # attention heads (fixed); head dim = width // HEADS
TOP_K = 2          # experts selected per token (fixed)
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


class MoE(nn.Module):
    """Softmax router over the experts, top-k selection, gate weights renormalised over the selected experts
    (= a softmax over the selected experts' logits); each expert a bias-free GELU MLP."""

    def __init__(self, width, experts):
        super().__init__()
        hidden = EXPERT_RATIO * width
        self.router = nn.Linear(width, experts, bias=False)
        self.up = nn.Parameter(torch.empty(experts, hidden, width))      # expert e: hidden x width
        self.down = nn.Parameter(torch.empty(experts, width, hidden))    # expert e: width x hidden

    def forward(self, x):
        b, t, d = x.shape
        rows = x.reshape(-1, d)
        probs = torch.softmax(self.router(rows), dim=-1)
        weights, members = torch.topk(probs, TOP_K, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        ids = members.reshape(-1)
        slots = rows.repeat_interleave(TOP_K, dim=0)                     # each token once per selected expert
        h = F.gelu(torch.bmm(self.up[ids], slots.unsqueeze(-1)).squeeze(-1))
        y = torch.bmm(self.down[ids], h.unsqueeze(-1)).squeeze(-1) * weights.reshape(-1).unsqueeze(-1)
        return y.view(-1, TOP_K, d).sum(1).reshape(b, t, d)


class Block(nn.Module):
    def __init__(self, width, experts):
        super().__init__()
        self.ln1 = nn.LayerNorm(width, eps=LN_EPS)
        self.attn = Attention(width)
        self.ln2 = nn.LayerNorm(width, eps=LN_EPS)
        self.moe = MoE(width, experts)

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
            elif isinstance(module, MoE):                                # std 1/sqrt(fan_in) per expert matrix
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
    image = torch.randn(2, CHANNELS, IMAGE, IMAGE)
    logits = model(image)
    assert logits.shape == (2, CLASSES)
    F.cross_entropy(logits, torch.tensor([1, 2])).backward()
    for name, p in model.named_parameters():
        print(f"{name:28s} {tuple(p.shape)!s:16s} std={p.detach().std().item():.4f} grad={p.grad.norm().item():.2e}")
