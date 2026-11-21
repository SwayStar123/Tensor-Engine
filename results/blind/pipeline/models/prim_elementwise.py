"""Four small next-token models isolating an elementwise operation. Each embeds 256 token ids into width n (`tok`),
applies hidden width-n layers, the operation under study, and an untied output layer `out` to 256 logits. ProbeAct: four
parallel branches b_f(f(a_f x)), one per activation f in (SiLU, GELU, ReLU, tanh), summed. ProbeMul: the product of two
hidden layers a(x) * c(x) (a gated unit). ProbeAdd: the sum a(x) + c(x). ProbeLerp: a(x) + w * (c(x) - a(x)) with a
learned scalar weight w (init 1/2)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 256


def hidden(width: int) -> nn.Linear:
    return nn.Linear(width, width, bias=False)


class ProbeAct(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a_silu, self.a_gelu, self.a_relu, self.a_tanh = (hidden(width) for _ in range(4))
        self.b_silu, self.b_gelu, self.b_relu, self.b_tanh = (hidden(width) for _ in range(4))
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        y_silu = F.silu(self.a_silu(x))                     # [t1]
        y_gelu = F.gelu(self.a_gelu(x))                     # [t2]
        y_relu = F.relu(self.a_relu(x))                     # [t3]
        y_tanh = torch.tanh(self.a_tanh(x))                 # [t4]
        y = self.b_silu(y_silu) + self.b_gelu(y_gelu) + self.b_relu(y_relu) + self.b_tanh(y_tanh)   # [t5]
        return self.out(y)


class ProbeMul(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a, self.c, self.b = hidden(width), hidden(width), hidden(width)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        g = self.a(x)                                       # [t1]
        u = self.c(x)                                       # [t2]
        p = g * u                                           # [t3]
        return self.out(self.b(p))


class ProbeAdd(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a, self.c, self.b = hidden(width), hidden(width), hidden(width)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        s = self.a(x) + self.c(x)                           # [t1]
        return self.out(self.b(s))


class ProbeLerp(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.a, self.c, self.b = hidden(width), hidden(width), hidden(width)
        self.w = nn.Parameter(torch.tensor(0.5))
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        u, v = self.a(x), self.c(x)                         # [t1] (a's output), [t2] (c's output)
        m = torch.lerp(u, v, self.w)                        # [t3]
        return self.out(self.b(m))
