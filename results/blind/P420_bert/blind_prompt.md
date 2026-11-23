# Task: derive hyperparameter scaling rules for one model, from first principles

You are given the complete PyTorch source of one model, the optimizer it is trained with, and the *scaling axes*
(sizes that grow: e.g. width n, depth L). Work only from this message and your own knowledge of the theory
(Tensor Programs / maximal-update parametrisations, depth scaling of residual networks, optimizer update geometry).
You have no repository and no reference table; do not search the web for one. You may write and run small PyTorch
experiments (CPU; `pip install torch --index-url https://download.pytorch.org/whl/cpu`) to check your derivation,
but the answer must be a derivation, not a fit.

## The question

A user tunes O(1) *base constants* on a small model (base init std, base lr, base eps, base weight decay per
parameter) and wants to reuse them at a larger size. For every trainable parameter tensor P and every axis a, give
the exponent of each coefficient, so that

    coefficient(P, at sizes) = base(P) * prod_a (size_a / base_size_a) ^ exponent_a

for these coefficients:

- `init_std`: std of P's entries at initialisation (for a zero- or constant-initialised parameter say `"zero"` or
  `"const"`; it keeps that init);
- `lr`: P's learning rate (per-parameter-group lr of the optimizer described below);
- `eps`: the optimizer's epsilon for P, if the optimizer has one;
- `wd`: P's decoupled weight-decay coefficient, in the convention `P <- P * (1 - lr * wd)` each step
  (`torch.optim.AdamW`'s); answer it for every parameter, including ones the user may choose not to decay;
- each *knob*: the case lists the scalar constants of the source that you may rescale. Give each knob's exponents.

Nothing else may change: the forward pass is exactly the source, no extra multipliers, no other init or optimizer
changes. Momentum/beta coefficients stay fixed. Batch size, sequence length, vocabulary / class count, input
dimension and number of training steps stay fixed unless the case lists them as an axis.

## The target regime (what "correct" means)

As every listed axis grows (jointly, in any order), at initialisation and after any fixed number of steps:

1. **Stability.** Every pre-activation / residual-stream coordinate, every attention logit and every output logit
   stays O(1) (no blow-up), and hidden coordinates stay Theta(1) (no collapse to zero) at init.
2. **Maximal update.** Every trainable tensor learns as fast as stability allows: one optimizer step on P alone
   changes the output of the layer P feeds by as much as it can without violating 1 after training correlates
   things (the feature-learning / mu-P limit, not the kernel / lazy limit). Use the standard worst-case alignment
   assumptions (updates are correlated with the inputs they act on; after training, queries align with keys, etc.).
3. **Depth.** Each of the L residual blocks changes the stream by Theta(1/L) both at init-plus-training and through
   its own parameter updates, with every block's parameters still learning features inside the block as L grows
   (no block becomes linearised / lazy): the total function change per step stays Theta(1).
4. **Epsilon.** eps keeps a fixed ratio to the quantity it is added to (so the optimizer's behaviour is
   size-independent). If that quantity's scale differs between parameters, eps differs.
5. **Weight decay.** Decay stays the size of the update, measured where it matters: one step's decay of P
   (`lr * wd * P`) changes the output of the layer P feeds by the same order as one step's gradient-driven update
   of P does in the trained (aligned) regime, so the balance between decay and learning does not move with size.
   If this criterion is ambiguous or inapplicable for some tensor, say so and state the reading you used.

Where the theory genuinely leaves an exponent open (a degenerate direction, a parameter with exactly zero
gradient, a symmetry that lets two exponents trade off), say so and give the family, with the member you would pick
under "no extra multipliers".

## Answer format

Finish with (a) a short derivation per parameter class, (b) the list of assumptions you relied on, and (c) one
fenced JSON block, exactly this schema (exponents as rational strings such as "-1/2"; "n/a" where a coefficient
does not exist; "zero"/"const" for such inits; the keys of `params` are the torch parameter names listed in the
case, with a block index replaced by `*` where blocks repeat):

```json
{"axes": ["width", "depth"],
 "knobs": {"<knob>": {"width": "0", "depth": "-1"}},
 "params": {"<name>": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {...}, "eps": {...}, "wd": {...}}},
 "open": [{"what": "...", "family": "..."}],
 "assumptions": ["..."]}
```


# The case

## Case: post-norm BERT encoder with a masked-language-model head

The model is `Model(width=n, depth=L)` in the source below: token, learned position and token-type embeddings summed
and passed through a LayerNorm; then L post-norm blocks, each `x = LayerNorm(x + SelfAttention(x))` followed by
`x = LayerNorm(x + FeedForward(x))` (the LayerNorm comes after the residual add and has a gain and a bias);
bidirectional (unmasked) multi-head self-attention with biases on all four projections and the fixed score scale
`1/sqrt(head_dim)`; a GELU feed-forward of hidden size 4n; and an MLM head `dense -> GELU -> LayerNorm -> decoder`
whose decoder weight is the token embedding table itself (tied: one parameter, used twice) plus its own output bias.
The model returns the vocabulary logits at every position; the loss is the cross-entropy of those logits.

### Optimizer

`torch.optim.AdamW`, with one parameter group per trainable tensor, each with its own `lr`, `eps` and
`weight_decay`; betas fixed at (0.9, 0.999). Per step, for a parameter P with gradient g:

    m <- beta1 m + (1 - beta1) g
    v <- beta2 v + (1 - beta2) g^2
    P <- P * (1 - lr * wd)
    P <- P - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)

The tied token-embedding / decoder table is a single parameter with a single group (its gradient is the sum of both
uses).

### Axes

- `width` (n, base 32): the hidden size. The head count stays fixed at `HEADS = 2`, so the head dimension n/2 grows;
  the feed-forward hidden size is 4n. Vocabulary (32), token-type vocabulary (2), position-table size (8), batch size
  (4) and sequence length (8) stay fixed.
- `depth` (L, base 1): the number of post-norm blocks. Everything else stays fixed.

The training step's shape is a batch of 4 sequences of 8 positions (`BATCH` x `SEQ`); token ids and token-type ids
are drawn uniformly from their vocabularies, and every position uses its own position embedding.

### Knobs

None. No scalar constant of the source may be rescaled: the attention score scale `1/sqrt(head_dim)`, `LN_EPS`,
`FFN_RATIO` and `HEADS` stay as written. `INIT_STD = 0.02` is the base init std of every weight and embedding
(biases start at zero, LayerNorm gains at one and LayerNorm biases at zero); your `init_std` exponents rescale each
parameter's init.

### Parameters

- `tok_emb.weight`: token embedding table, vocab x n (also the MLM decoder's weight).
- `pos_emb.weight`: position embedding table, 8 x n.
- `type_emb.weight`: token-type embedding table, 2 x n.
- `emb_norm.weight`, `emb_norm.bias`: embedding LayerNorm gain and bias, n each.
- `blocks.*.attn.q.weight`, `blocks.*.attn.k.weight`, `blocks.*.attn.v.weight`: n x n (output x input);
  `blocks.*.attn.q.bias`, `blocks.*.attn.k.bias`, `blocks.*.attn.v.bias`: n each.
- `blocks.*.attn.o.weight`: attention output projection, n x n; `blocks.*.attn.o.bias`: n.
- `blocks.*.attn_norm.weight`, `blocks.*.attn_norm.bias`: post-attention LayerNorm gain and bias, n each.
- `blocks.*.ffn.fc1.weight`: 4n x n; `blocks.*.ffn.fc1.bias`: 4n.
- `blocks.*.ffn.fc2.weight`: n x 4n; `blocks.*.ffn.fc2.bias`: n.
- `blocks.*.ffn_norm.weight`, `blocks.*.ffn_norm.bias`: post-feed-forward LayerNorm gain and bias, n each.
- `head.dense.weight`: n x n; `head.dense.bias`: n.
- `head.norm.weight`, `head.norm.bias`: MLM-head LayerNorm gain and bias, n each.
- `head.decoder.bias`: output bias, vocab (32).

# Model source (`model.py`)

```python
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
```
