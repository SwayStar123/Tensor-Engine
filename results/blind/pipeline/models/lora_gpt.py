"""LoRA adapters (Hu et al. 2021) on a small nanoGPT-style model (pre-LayerNorm, multi-head causal attention, GELU MLP,
learned positions, untied head). Every block's c_attn, c_proj, c_fc and c_out is wrapped: y = base(x) + B(A(x)), with
A: d_in -> r and B: r -> d_out, A Kaiming-uniform and B zero, so the adapted model starts as the base model. The usual
alpha / r factor is 1 here (alpha = r). Every base weight is frozen; only the A and B matrices train."""
import torch
import torch.nn as nn
import torch.nn.functional as F

TARGETS = ("c_attn", "c_proj", "c_fc", "c_out")


class Block(nn.Module):
    def __init__(self, width: int, head_dim: int):
        super().__init__()
        self.n_head = width // head_dim
        self.ln_1 = nn.LayerNorm(width)
        self.c_attn = nn.Linear(width, 3 * width)
        self.c_proj = nn.Linear(width, width)
        self.ln_2 = nn.LayerNorm(width)
        self.c_fc = nn.Linear(width, 4 * width)
        self.c_out = nn.Linear(4 * width, width)
        self.width, self.head_dim = width, head_dim

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(self.ln_1(x)).split(self.width, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.c_proj(y)
        return x + self.c_out(F.gelu(self.c_fc(self.ln_2(x))))


class GPT(nn.Module):
    def __init__(self, width: int, n_layer: int, vocab: int, block_size: int, head_dim: int):
        super().__init__()
        self.wte = nn.Embedding(vocab, width)
        self.wpe = nn.Embedding(block_size, width)
        self.h = nn.ModuleList([Block(width, head_dim) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        pos = torch.arange(0, idx.shape[1], device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.h:
            x = block(x)
        return self.lm_head(self.ln_f(x))


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        self.A = nn.Linear(base.in_features, rank, bias=False)
        self.B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + self.B(self.A(x))


def add_lora(model: nn.Module, rank: int) -> nn.Module:
    """Wrap every nn.Linear named in TARGETS in a LoRALinear; freeze everything but the adapters."""
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if name in TARGETS and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, rank))
    for name, p in model.named_parameters():
        p.requires_grad_(".A." in name or ".B." in name)
    return model


def lora_gpt(width: int, rank: int = 8, n_layer: int = 1, vocab: int = 256, block_size: int = 32,
             head_dim: int = 16) -> nn.Module:
    return add_lora(GPT(width, n_layer, vocab, block_size, head_dim), rank)
