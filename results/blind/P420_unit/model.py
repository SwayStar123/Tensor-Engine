import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 64
SEQ = 16
HEAD_DIM = 16
MLP_RATIO = 4
NORM_EPS = 1e-6
ATTN_SCALE = 1.0 / math.sqrt(HEAD_DIM)

# Base values (at width=32, depth=1) of the fixed forward multipliers; each multiplies one weight use.
M_WTE = 1.0
M_WPE = 1.0
M_LN_1 = 1.0
M_Q = 0.17677669529663687
M_K = 0.17677669529663687
M_V = 0.17677669529663687
M_O = 0.3148161675526152
M_LN_2 = 1.0
M_FC1 = 0.17677669529663687
M_FC2 = 0.1355462476112425
M_LN_F = 1.0
M_HEAD = 0.17677669529663687


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.n_heads = width // HEAD_DIM
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.m_q, self.m_k, self.m_v, self.m_o = M_Q, M_K, M_V, M_O

    def forward(self, x):
        B, T, C = x.shape
        q = (self.m_q * self.q(x)).view(B, T, self.n_heads, HEAD_DIM).transpose(1, 2)
        k = (self.m_k * self.k(x)).view(B, T, self.n_heads, HEAD_DIM).transpose(1, 2)
        v = (self.m_v * self.v(x)).view(B, T, self.n_heads, HEAD_DIM).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=ATTN_SCALE)
        return self.m_o * self.o(y.transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, MLP_RATIO * width, bias=False)
        self.fc2 = nn.Linear(MLP_RATIO * width, width, bias=False)
        self.m_fc1, self.m_fc2 = M_FC1, M_FC2

    def forward(self, x):
        return self.m_fc2 * self.fc2(F.gelu(self.m_fc1 * self.fc1(x)))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.ln_1 = nn.RMSNorm(width, eps=NORM_EPS)
        self.attn = Attention(width)
        self.ln_2 = nn.RMSNorm(width, eps=NORM_EPS)
        self.mlp = MLP(width)
        self.m_ln_1, self.m_ln_2 = M_LN_1, M_LN_2

    def forward(self, x):
        x = x + self.attn(self.m_ln_1 * self.ln_1(x))
        return x + self.mlp(self.m_ln_2 * self.ln_2(x))


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.wte = nn.Embedding(VOCAB, width)
        self.wpe = nn.Embedding(SEQ, width)
        self.blocks = nn.ModuleList([Block(width) for _ in range(depth)])
        self.ln_f = nn.RMSNorm(width, eps=NORM_EPS)
        self.head = nn.Linear(width, VOCAB, bias=False)
        self.m_wte, self.m_wpe, self.m_ln_f, self.m_head = M_WTE, M_WPE, M_LN_F, M_HEAD
        for name, p in self.named_parameters():
            if name.endswith("ln_1.weight") or name.endswith("ln_2.weight") or name == "ln_f.weight":
                nn.init.ones_(p)
            else:
                nn.init.normal_(p, mean=0.0, std=1.0)

    def forward(self, idx):
        pos = torch.arange(0, idx.shape[1], device=idx.device)
        x = self.m_wte * self.wte(idx) + self.m_wpe * self.wpe(pos)
        for block in self.blocks:
            x = block(x)
        return self.m_head * self.head(self.m_ln_f * self.ln_f(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    for width, depth in ((32, 1), (64, 2)):
        model = Model(width=width, depth=depth)
        idx = torch.randint(0, VOCAB, (2, SEQ))
        logits = model(idx)
        F.cross_entropy(logits.reshape(-1, VOCAB), idx.reshape(-1)).backward()
        print(width, depth, tuple(logits.shape), float(logits.detach().std()),
              sum(p.numel() for p in model.parameters()))
