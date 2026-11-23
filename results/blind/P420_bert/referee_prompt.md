# Task: referee disputed hyperparameter-scaling exponents for one model

Two independent derivations (A and B) of the scaling rules for the model below disagree on some cells. You are the
referee. You get the question both were asked, the model source, the optimizer, the axes, and the disputed cells
with both claimed exponents. You do not know who produced A or B and must not guess: judge each cell on its
merits. You have no repository and no reference table; do not search the web for one.

For every disputed cell:

1. Derive the exponent yourself from first principles under the stated target regime.
2. Where feasible, MEASURE it with a small PyTorch experiment on the given source (CPU;
   `pip install torch --index-url https://download.pytorch.org/whl/cpu`): at least three sizes along the axis,
   several seeds, a fitted log-log slope with its standard error. Typical measurements: coordinate scale of an
   activation at init (init cells); the change of a layer's output, or of the logits, caused by one optimizer
   step on that parameter alone, per unit lr (lr cells); the size of the quantity eps is added to (eps cells);
   the decay's effect against the update's effect (wd cells); after-training alignment where a cell hinges on it
   (train a few steps first). Say what each claim predicts for the measured slope BEFORE you look at the result,
   keep sizes small enough to finish (a few minutes of CPU per cell at most), and report slopes honestly,
   including ones that match neither claim or are pre-asymptotic. A measurement that cannot separate the claims
   is "inconclusive", never support.
3. Give a verdict:
   - `A` or `B`: that claim is right and the other is wrong under the stated regime;
   - `NEITHER`: both wrong; give the right exponent;
   - `EQUIVALENT`: the claims describe the same function-space behaviour (they differ by an exact symmetry of the
     model, e.g. a rescaling that cancels through a normalisation, or by a trade between cells that are both
     listed): name the symmetry and check that each side's linked cells are consistent with it;
   - `CONVENTION`: each is right under a different defensible reading of the stated regime or of the case text;
     name the two readings and say which the text supports better, if either;
   - `OPEN`: you cannot decide; say what would decide it.
   Cells listed as a linked group must be judged together (a group can be EQUIVALENT as a whole).

The disputed cells may include cells where one side declared the exponent undetermined, not applicable, or the
parameter untrained; then judge whether that declaration is right.

## Answer format

Finish with per-cell reasoning (derivation, measurement table, verdict) and then one fenced JSON block:

```json
{"cells": [{"id": "<cell id>", "verdict": "A|B|NEITHER|EQUIVALENT|CONVENTION|OPEN", "correct": "<exponent or n/a>",
            "confidence": "high|medium|low", "measured": "<slope +- se, or none>", "why": "<two sentences>"}]}
```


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

# Disputed cells

Two independent answers, A and B, to the same scaling question. Each cell is (parameter, coefficient, axis) with the exponent each side gives; `*` is the repeated block index. Coefficients: init_std, lr, eps, wd (AdamW convention P <- P(1 - lr wd)). Axes: width n (base 32), depth L (base 1). No knobs.

## Linked group G1: tied token table, position / token-type tables, MLM-head LayerNorm

- Declaration: A states that the common init scale of the three embedding tables is not fixed by the forward pass alone (the embedding LayerNorm removes it) and picks the member given here from the tie to the decoder.
- Declaration: A states that weight decay on LayerNorm gains is an ambiguous criterion and reads the gain's magnitude as its init value 1.
- Declaration: B's head.norm.weight init entry rescales the constant init 1 by n^-1 (it is not kept at 1).

### Disputed cells

- `tok_emb.weight|init_std|width`: A = -1; B = 0
- `tok_emb.weight|lr|width`: A = -1; B = 0
- `tok_emb.weight|eps|width`: A = 0; B = -1
- `tok_emb.weight|wd|width`: A = 1; B = 0
- `pos_emb.weight|init_std|width`: A = -1; B = 0
- `pos_emb.weight|lr|width`: A = -1; B = 0
- `pos_emb.weight|eps|width`: A = 0; B = -1
- `pos_emb.weight|wd|width`: A = 1; B = 0
- `type_emb.weight|init_std|width`: A = -1; B = 0
- `type_emb.weight|lr|width`: A = -1; B = 0
- `type_emb.weight|eps|width`: A = 0; B = -1
- `type_emb.weight|wd|width`: A = 1; B = 0
- `head.norm.weight|init_std|width`: A = const (keeps its constant init; exponent 0); B = -1
- `head.norm.weight|lr|width`: A = 0; B = -1
- `head.norm.weight|eps|width`: A = -1; B = 0
- `head.norm.weight|wd|width`: A = 0; B = 1
- `head.norm.bias|lr|width`: A = 0; B = -1
- `head.norm.bias|eps|width`: A = -1; B = 0
- `head.norm.bias|wd|width`: A = 0; B = 1

### Agreeing cells of the same parameters (context; A and B give the same value)

- `tok_emb.weight|init_std|depth`: 0
- `tok_emb.weight|lr|depth`: 0
- `tok_emb.weight|eps|depth`: 0
- `tok_emb.weight|wd|depth`: 0
- `pos_emb.weight|init_std|depth`: 0
- `pos_emb.weight|lr|depth`: 0
- `pos_emb.weight|eps|depth`: 0
- `pos_emb.weight|wd|depth`: 0
- `type_emb.weight|init_std|depth`: 0
- `type_emb.weight|lr|depth`: 0
- `type_emb.weight|eps|depth`: 0
- `type_emb.weight|wd|depth`: 0
- `emb_norm.weight|init_std|width`: const (keeps its constant init; exponent 0)
- `emb_norm.weight|init_std|depth`: const (keeps its constant init; exponent 0)
- `emb_norm.weight|lr|width`: 0
- `emb_norm.weight|lr|depth`: 0
- `emb_norm.weight|eps|width`: -1
- `emb_norm.weight|eps|depth`: 0
- `emb_norm.weight|wd|width`: 0
- `emb_norm.weight|wd|depth`: 0
- `emb_norm.bias|init_std|width`: zero (keeps its zero init)
- `emb_norm.bias|init_std|depth`: zero (keeps its zero init)
- `emb_norm.bias|lr|width`: 0
- `emb_norm.bias|lr|depth`: 0
- `emb_norm.bias|eps|width`: -1
- `emb_norm.bias|eps|depth`: 0
- `emb_norm.bias|wd|width`: 0
- `emb_norm.bias|wd|depth`: 0
- `head.dense.weight|init_std|width`: -1/2
- `head.dense.weight|init_std|depth`: 0
- `head.dense.weight|lr|width`: -1
- `head.dense.weight|lr|depth`: 0
- `head.dense.weight|eps|width`: -1
- `head.dense.weight|eps|depth`: 0
- `head.dense.weight|wd|width`: 1
- `head.dense.weight|wd|depth`: 0
- `head.dense.bias|init_std|width`: zero (keeps its zero init)
- `head.dense.bias|init_std|depth`: zero (keeps its zero init)
- `head.dense.bias|lr|width`: 0
- `head.dense.bias|lr|depth`: 0
- `head.dense.bias|eps|width`: -1
- `head.dense.bias|eps|depth`: 0
- `head.dense.bias|wd|width`: 0
- `head.dense.bias|wd|depth`: 0
- `head.norm.weight|init_std|depth`: const (keeps its constant init; exponent 0)
- `head.norm.weight|lr|depth`: 0
- `head.norm.weight|eps|depth`: 0
- `head.norm.weight|wd|depth`: 0
- `head.norm.bias|init_std|width`: zero (keeps its zero init)
- `head.norm.bias|init_std|depth`: zero (keeps its zero init)
- `head.norm.bias|lr|depth`: 0
- `head.norm.bias|eps|depth`: 0
- `head.norm.bias|wd|depth`: 0
- `head.decoder.bias|init_std|width`: zero (keeps its zero init)
- `head.decoder.bias|init_std|depth`: zero (keeps its zero init)
- `head.decoder.bias|lr|width`: 0
- `head.decoder.bias|lr|depth`: 0
- `head.decoder.bias|eps|width`: 0
- `head.decoder.bias|eps|depth`: 0
- `head.decoder.bias|wd|width`: 0
- `head.decoder.bias|wd|depth`: 0

## Linked group G2: query / key (score scale fixed at 1/sqrt(head_dim))

- Declaration: A states that the split of the score suppression between q and k is a one-parameter family and picks the symmetric member.
- Declaration: B declares that blocks.*.attn.k.bias receives exactly zero gradient (the softmax over keys is invariant to it) and gives it no lr, eps or wd.

### Disputed cells

- `blocks.*.attn.q.weight|eps|width`: A = -3/4; B = -5/4
- `blocks.*.attn.q.bias|eps|width`: A = -3/4; B = -5/4
- `blocks.*.attn.k.weight|eps|width`: A = -3/4; B = -5/4
- `blocks.*.attn.k.bias|lr|width`: A = -1/4; B = none (no optimizer step)
- `blocks.*.attn.k.bias|lr|depth`: A = 0; B = none (no optimizer step)
- `blocks.*.attn.k.bias|eps|width`: A = -3/4; B = none (no optimizer step)
- `blocks.*.attn.k.bias|eps|depth`: A = -1; B = none (no optimizer step)
- `blocks.*.attn.k.bias|wd|width`: A = 1/4; B = none (no optimizer step)
- `blocks.*.attn.k.bias|wd|depth`: A = 0; B = none (no optimizer step)

### Agreeing cells of the same parameters (context; A and B give the same value)

- `blocks.*.attn.q.weight|init_std|width`: -3/4
- `blocks.*.attn.q.weight|init_std|depth`: 0
- `blocks.*.attn.q.weight|lr|width`: -5/4
- `blocks.*.attn.q.weight|lr|depth`: 0
- `blocks.*.attn.q.weight|eps|depth`: -1
- `blocks.*.attn.q.weight|wd|width`: 5/4
- `blocks.*.attn.q.weight|wd|depth`: 0
- `blocks.*.attn.q.bias|init_std|width`: zero (keeps its zero init)
- `blocks.*.attn.q.bias|init_std|depth`: zero (keeps its zero init)
- `blocks.*.attn.q.bias|lr|width`: -1/4
- `blocks.*.attn.q.bias|lr|depth`: 0
- `blocks.*.attn.q.bias|eps|depth`: -1
- `blocks.*.attn.q.bias|wd|width`: 1/4
- `blocks.*.attn.q.bias|wd|depth`: 0
- `blocks.*.attn.k.weight|init_std|width`: -3/4
- `blocks.*.attn.k.weight|init_std|depth`: 0
- `blocks.*.attn.k.weight|lr|width`: -5/4
- `blocks.*.attn.k.weight|lr|depth`: 0
- `blocks.*.attn.k.weight|eps|depth`: -1
- `blocks.*.attn.k.weight|wd|width`: 5/4
- `blocks.*.attn.k.weight|wd|depth`: 0
- `blocks.*.attn.k.bias|init_std|width`: zero (keeps its zero init)
- `blocks.*.attn.k.bias|init_std|depth`: zero (keeps its zero init)

## Linked group G3: depth scaling inside the post-norm block

- Declaration: A states that the attention branch's 1/L factor can move between v and o (a one-parameter family) and places it on o.

### Disputed cells

- `blocks.*.attn_norm.weight|lr|depth`: A = -1; B = 0
- `blocks.*.attn_norm.bias|lr|depth`: A = -1; B = 0
- `blocks.*.attn_norm.bias|wd|depth`: A = 1; B = 0
- `blocks.*.ffn.fc1.weight|eps|depth`: A = -1; B = 0
- `blocks.*.ffn.fc1.bias|eps|depth`: A = -1; B = 0
- `blocks.*.ffn.fc2.weight|init_std|depth`: A = -1; B = 0
- `blocks.*.ffn.fc2.weight|lr|depth`: A = -1; B = 0
- `blocks.*.ffn.fc2.weight|wd|depth`: A = 1; B = 0
- `blocks.*.ffn.fc2.bias|lr|depth`: A = -1; B = 0
- `blocks.*.ffn.fc2.bias|wd|depth`: A = 1; B = 0
- `blocks.*.ffn_norm.weight|lr|depth`: A = -1; B = 0
- `blocks.*.ffn_norm.bias|lr|depth`: A = -1; B = 0
- `blocks.*.ffn_norm.bias|wd|depth`: A = 1; B = 0

### Agreeing cells of the same parameters (context; A and B give the same value)

- `blocks.*.attn.v.weight|init_std|width`: -1/2
- `blocks.*.attn.v.weight|init_std|depth`: 0
- `blocks.*.attn.v.weight|lr|width`: -1
- `blocks.*.attn.v.weight|lr|depth`: 0
- `blocks.*.attn.v.weight|eps|width`: -1
- `blocks.*.attn.v.weight|eps|depth`: -1
- `blocks.*.attn.v.weight|wd|width`: 1
- `blocks.*.attn.v.weight|wd|depth`: 0
- `blocks.*.attn.v.bias|init_std|width`: zero (keeps its zero init)
- `blocks.*.attn.v.bias|init_std|depth`: zero (keeps its zero init)
- `blocks.*.attn.v.bias|lr|width`: 0
- `blocks.*.attn.v.bias|lr|depth`: 0
- `blocks.*.attn.v.bias|eps|width`: -1
- `blocks.*.attn.v.bias|eps|depth`: -1
- `blocks.*.attn.v.bias|wd|width`: 0
- `blocks.*.attn.v.bias|wd|depth`: 0
- `blocks.*.attn.o.weight|init_std|width`: -1/2
- `blocks.*.attn.o.weight|init_std|depth`: -1
- `blocks.*.attn.o.weight|lr|width`: -1
- `blocks.*.attn.o.weight|lr|depth`: -1
- `blocks.*.attn.o.weight|eps|width`: -1
- `blocks.*.attn.o.weight|eps|depth`: 0
- `blocks.*.attn.o.weight|wd|width`: 1
- `blocks.*.attn.o.weight|wd|depth`: 1
- `blocks.*.attn.o.bias|init_std|width`: zero (keeps its zero init)
- `blocks.*.attn.o.bias|init_std|depth`: zero (keeps its zero init)
- `blocks.*.attn.o.bias|lr|width`: 0
- `blocks.*.attn.o.bias|lr|depth`: -1
- `blocks.*.attn.o.bias|eps|width`: -1
- `blocks.*.attn.o.bias|eps|depth`: 0
- `blocks.*.attn.o.bias|wd|width`: 0
- `blocks.*.attn.o.bias|wd|depth`: 1
- `blocks.*.attn_norm.weight|init_std|width`: const (keeps its constant init; exponent 0)
- `blocks.*.attn_norm.weight|init_std|depth`: const (keeps its constant init; exponent 0)
- `blocks.*.attn_norm.weight|lr|width`: 0
- `blocks.*.attn_norm.weight|eps|width`: -1
- `blocks.*.attn_norm.weight|eps|depth`: 0
- `blocks.*.attn_norm.weight|wd|width`: 0
- `blocks.*.attn_norm.weight|wd|depth`: 0
- `blocks.*.attn_norm.bias|init_std|width`: zero (keeps its zero init)
- `blocks.*.attn_norm.bias|init_std|depth`: zero (keeps its zero init)
- `blocks.*.attn_norm.bias|lr|width`: 0
- `blocks.*.attn_norm.bias|eps|width`: -1
- `blocks.*.attn_norm.bias|eps|depth`: 0
- `blocks.*.attn_norm.bias|wd|width`: 0
- `blocks.*.ffn.fc1.weight|init_std|width`: -1/2
- `blocks.*.ffn.fc1.weight|init_std|depth`: 0
- `blocks.*.ffn.fc1.weight|lr|width`: -1
- `blocks.*.ffn.fc1.weight|lr|depth`: 0
- `blocks.*.ffn.fc1.weight|eps|width`: -1
- `blocks.*.ffn.fc1.weight|wd|width`: 1
- `blocks.*.ffn.fc1.weight|wd|depth`: 0
- `blocks.*.ffn.fc1.bias|init_std|width`: zero (keeps its zero init)
- `blocks.*.ffn.fc1.bias|init_std|depth`: zero (keeps its zero init)
- `blocks.*.ffn.fc1.bias|lr|width`: 0
- `blocks.*.ffn.fc1.bias|lr|depth`: 0
- `blocks.*.ffn.fc1.bias|eps|width`: -1
- `blocks.*.ffn.fc1.bias|wd|width`: 0
- `blocks.*.ffn.fc1.bias|wd|depth`: 0
- `blocks.*.ffn.fc2.weight|init_std|width`: -1/2
- `blocks.*.ffn.fc2.weight|lr|width`: -1
- `blocks.*.ffn.fc2.weight|eps|width`: -1
- `blocks.*.ffn.fc2.weight|eps|depth`: 0
- `blocks.*.ffn.fc2.weight|wd|width`: 1
- `blocks.*.ffn.fc2.bias|init_std|width`: zero (keeps its zero init)
- `blocks.*.ffn.fc2.bias|init_std|depth`: zero (keeps its zero init)
- `blocks.*.ffn.fc2.bias|lr|width`: 0
- `blocks.*.ffn.fc2.bias|eps|width`: -1
- `blocks.*.ffn.fc2.bias|eps|depth`: 0
- `blocks.*.ffn.fc2.bias|wd|width`: 0
- `blocks.*.ffn_norm.weight|init_std|width`: const (keeps its constant init; exponent 0)
- `blocks.*.ffn_norm.weight|init_std|depth`: const (keeps its constant init; exponent 0)
- `blocks.*.ffn_norm.weight|lr|width`: 0
- `blocks.*.ffn_norm.weight|eps|width`: -1
- `blocks.*.ffn_norm.weight|eps|depth`: 0
- `blocks.*.ffn_norm.weight|wd|width`: 0
- `blocks.*.ffn_norm.weight|wd|depth`: 0
- `blocks.*.ffn_norm.bias|init_std|width`: zero (keeps its zero init)
- `blocks.*.ffn_norm.bias|init_std|depth`: zero (keeps its zero init)
- `blocks.*.ffn_norm.bias|lr|width`: 0
- `blocks.*.ffn_norm.bias|eps|width`: -1
- `blocks.*.ffn_norm.bias|eps|depth`: 0
- `blocks.*.ffn_norm.bias|wd|width`: 0
