import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 32
TYPE_VOCAB = 2
MAX_POSITIONS = 8
HEADS = 2
FFN_RATIO = 4
LN_EPS = 1e-12
INIT_STD = 0.02
BATCH = 4
SEQ = 8


class SelfAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.head_dim = width // HEADS
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.o = nn.Linear(width, width)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q(x).view(B, T, HEADS, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, HEADS, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, HEADS, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        y = torch.softmax(scores, dim=-1) @ v
        return self.o(y.transpose(1, 2).reshape(B, T, C))


class FeedForward(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, FFN_RATIO * width)
        self.fc2 = nn.Linear(FFN_RATIO * width, width)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attn = SelfAttention(width)
        self.attn_norm = nn.LayerNorm(width, eps=LN_EPS)
        self.ffn = FeedForward(width)
        self.ffn_norm = nn.LayerNorm(width, eps=LN_EPS)

    def forward(self, x):
        x = self.attn_norm(x + self.attn(x))
        return self.ffn_norm(x + self.ffn(x))


class MLMHead(nn.Module):
    def __init__(self, width, token_embedding):
        super().__init__()
        self.dense = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width, eps=LN_EPS)
        self.decoder = nn.Linear(width, VOCAB)
        self.decoder.weight = token_embedding.weight

    def forward(self, x):
        return self.decoder(self.norm(F.gelu(self.dense(x))))


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB, width)
        self.pos_emb = nn.Embedding(MAX_POSITIONS, width)
        self.type_emb = nn.Embedding(TYPE_VOCAB, width)
        self.emb_norm = nn.LayerNorm(width, eps=LN_EPS)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.head = MLMHead(width, self.tok_emb)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=INIT_STD)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
            if isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, tokens, token_types):
        positions = torch.arange(0, tokens.shape[1], device=tokens.device)
        x = self.tok_emb(tokens) + self.pos_emb(positions) + self.type_emb(token_types)
        x = self.emb_norm(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=32, depth=2)
    tokens = torch.randint(0, VOCAB, (BATCH, SEQ))
    token_types = torch.randint(0, TYPE_VOCAB, (BATCH, SEQ))
    logits = model(tokens, token_types)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), torch.randint(0, VOCAB, (BATCH * SEQ,)))
    loss.backward()
    assert model.head.decoder.weight is model.tok_emb.weight
    print(tuple(logits.shape), loss.item(), sum(p.numel() for p in model.parameters()))
