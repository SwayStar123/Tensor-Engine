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

## Case: T5-style encoder-decoder with cross-attention

The model is `Model(width=..., depth=...)` in the source below: a T5-style encoder-decoder. One token embedding
(`shared`) embeds both the encoder's and the decoder's input tokens and is also the output head (`lm_head.weight` is
the same tensor as `shared.weight`); the decoder's final hidden state is multiplied by `head_scale = width ** -0.5`
before the head, as in T5. Pre-norm residual blocks with bias-free RMS norms (a gain only), bias-free linears, ReLU
feed-forward, unscaled attention scores (no `1/sqrt(head_dim)` factor), encoder self-attention, decoder causal
self-attention plus cross-attention over the encoder's output, a final norm on each stack, and T5's learned
relative-position score bias (one table per stack, shared by all of that stack's blocks, added to the self-attention
scores; the cross-attention has none). The loss is cross-entropy of the decoder logits against target tokens.

### Optimizer

`torch.optim.AdamW` with one parameter group per trainable tensor:

    m <- beta1 m + (1 - beta1) g ;  v <- beta2 v + (1 - beta2) g^2
    P <- P * (1 - lr * wd)
    P <- P - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)

Per-group hyperparameters: `lr`, `eps`, `wd` (decoupled weight decay, the convention above). `beta1`, `beta2` are
fixed constants. No gradient clipping.

### Axes

- `width` (n): the model width `d_model`. Grows: the embedding width, every q / k / v / o projection (the number of
  heads `HEADS = 2` is fixed, so the head dimension `width / HEADS` grows), the feed-forward hidden size
  `FF_MULT * width` (`FF_MULT = 4` fixed), every norm gain, and `head_scale = width ** -0.5` (it is part of the
  architecture and follows width as written). Base value 32.
- `depth` (L): the number of blocks in the encoder AND the number of blocks in the decoder (both equal `depth`; one
  axis grows both stacks together). Base value 1.
- Fixed: vocabulary `VOCAB = 32`, `HEADS = 2`, the relative-position bucket count `NUM_BUCKETS = 8` and
  `MAX_DISTANCE = 16`, batch size 2, encoder sequence length 4, decoder sequence length 3, training steps. One
  training step's input is `tokens` of shape (2, 4) and `decoder_tokens` of shape (2, 3).

### Knobs

None. `head_scale` is fixed by the architecture as written (`width ** -0.5`) and may not be changed; no other scalar
of the source may be rescaled. Answer `"knobs": {}`.

### Parameters

(`*` is a block index, 0 .. depth-1; `lm_head.weight` is not a separate parameter: it is `shared.weight`.)

- `shared.weight`: (VOCAB, width), the token embedding for both inputs and the tied output head.
- `encoder.relative_attention_bias.weight`: (NUM_BUCKETS, HEADS), the encoder's position-bias table.
- `encoder.blocks.*.attn_norm.weight`, `encoder.blocks.*.ff_norm.weight`: (width,), RMS-norm gains.
- `encoder.blocks.*.attn.q.weight`, `.k.weight`, `.v.weight`, `.o.weight`: (width, width) each.
- `encoder.blocks.*.ff.wi.weight`: (4 width, width); `encoder.blocks.*.ff.wo.weight`: (width, 4 width).
- `encoder.final_norm.weight`: (width,).
- `decoder.relative_attention_bias.weight`: (NUM_BUCKETS, HEADS), the decoder's position-bias table.
- `decoder.blocks.*.self_attn_norm.weight`, `decoder.blocks.*.cross_attn_norm.weight`,
  `decoder.blocks.*.ff_norm.weight`: (width,).
- `decoder.blocks.*.self_attn.q.weight`, `.k.weight`, `.v.weight`, `.o.weight`: (width, width) each (causal
  self-attention).
- `decoder.blocks.*.cross_attn.q.weight`, `.k.weight`, `.v.weight`, `.o.weight`: (width, width) each (queries from
  the decoder stream, keys and values from the encoder's final-norm output).
- `decoder.blocks.*.ff.wi.weight`: (4 width, width); `decoder.blocks.*.ff.wo.weight`: (width, 4 width).
- `decoder.final_norm.weight`: (width,).

# Model source (`model.py`)

```python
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
```
