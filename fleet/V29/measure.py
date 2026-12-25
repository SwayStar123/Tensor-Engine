"""F200-V29: per-entry sqrt(v_hat) of Adam on a small transformer over a (B, D) grid. See PREREG.md."""
import argparse
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB, WIDTH, BLOCKS, HEADS, CONTEXT = 32, 32, 2, 2, 8
LR0, C1, C2, EPS = 0.1, 8.0, 4.0, 1e-12
CELLS = {"NOISE": ([1, 2, 4, 8], [2 ** k for k in range(11, 15)]),
         "MEAN": ([256, 512, 1024, 2048], [2 ** k for k in range(16, 20)])}
FRACTIONS = (0.25, 0.5, 1.0)
DIAG_BATCHES = 16


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.attn = nn.MultiheadAttention(WIDTH, HEADS, batch_first=True)
        self.fc1, self.fc2 = nn.Linear(WIDTH, 4 * WIDTH), nn.Linear(4 * WIDTH, WIDTH)

    def forward(self, x, mask):
        h = self.n1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(VOCAB, WIDTH), nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(BLOCKS))
        self.norm, self.head = nn.LayerNorm(WIDTH), nn.Linear(WIDTH, VOCAB)
        self.register_buffer("mask", torch.triu(torch.ones(CONTEXT, CONTEXT, dtype=torch.bool), 1))

    def forward(self, tokens):
        x = self.tok(tokens) + self.pos.weight
        for block in self.blocks:
            x = block(x, self.mask)
        return self.head(self.norm(x))


def chain():
    g = torch.Generator().manual_seed(0)
    return torch.softmax(2 * torch.randn(VOCAB, VOCAB, generator=g), dim=1)


def sample(trans, batch, g):
    seq = torch.empty(batch, CONTEXT + 1, dtype=torch.long)
    seq[:, 0] = torch.randint(VOCAB, (batch,), generator=g)
    for t in range(CONTEXT):
        seq[:, t + 1] = torch.multinomial(trans[seq[:, t]], 1, generator=g).squeeze(1)
    return seq


def loss_of(model, seq):
    return F.cross_entropy(model(seq[:, :-1]).reshape(-1, VOCAB), seq[:, 1:].reshape(-1))


def mean_share(model, trans, batch, g):
    """max(0, |gbar|^2 - tr(Var)/M) / mean|g|^2 over all entries, from M fresh batches at the current state."""
    grads = []
    for _ in range(DIAG_BATCHES):
        model.zero_grad()
        loss_of(model, sample(trans, batch, g)).backward()
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
    grads = torch.stack(grads).double()
    mean_sq = grads.mean(0).pow(2).sum()
    var = grads.var(0).sum()
    return max(0.0, (mean_sq - var / DIAG_BATCHES).item()) / grads.pow(2).sum(1).mean().item()


def run(seed, batch, tokens, trans):
    torch.manual_seed(seed)
    model = LM()
    g = torch.Generator().manual_seed(1000 + seed)
    steps = tokens // batch
    beta1, beta2 = 1 - C1 / steps, 1 - C2 / steps
    opt = torch.optim.Adam(model.parameters(), lr=LR0 / math.sqrt(steps), betas=(beta1, beta2), eps=EPS)
    marks = {round(f * steps): f for f in FRACTIONS}
    out = {"seed": seed, "B": batch, "D": tokens, "steps": steps, "log2_sqrt_v": {}, "loss": {}}
    for k in range(1, steps + 1):
        opt.zero_grad()
        loss = loss_of(model, sample(trans, batch, g))
        loss.backward()
        opt.step()
        if k in marks:
            correction = 1 - beta2 ** k
            out["log2_sqrt_v"][marks[k]] = {
                name: (0.5 * torch.log2(opt.state[p]["exp_avg_sq"].double() / correction)).median().item()
                for name, p in model.named_parameters()}
            out["loss"][marks[k]] = loss.item()
    out["mean_share"] = mean_share(model, trans, batch, g)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--smoke", action="store_true", help="one off-grid run for timing")
    args = parser.parse_args()
    torch.set_num_threads(1)
    trans = chain()
    if args.smoke:
        print(json.dumps(run(args.seed, 32, 2 ** 13, trans))[:400])
        return
    with open(args.out, "w") as f:
        for cell, (batches, durations) in CELLS.items():
            for batch in batches:
                for tokens in durations:
                    f.write(json.dumps({"cell": cell, **run(args.seed, batch, tokens, trans)}) + "\n")
                    f.flush()


if __name__ == "__main__":
    main()
