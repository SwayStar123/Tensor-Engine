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

## Case: GPT-NeoX / Pythia-style decoder-only language model (parallel attention + MLP residual)

Each layer computes `x = x + attention(input_layernorm(x)) + mlp(post_attention_layernorm(x))`: the attention and MLP
branches read the same stream through their own LayerNorms and are added to it together. Attention uses rotary
position embeddings on the first quarter of each head's features (the rest pass through unrotated), causal masking
and score scale `1/sqrt(head_dim)`. LayerNorms have gain and bias; the MLP is `Linear -> GELU -> Linear` with biases;
the input embedding and output unembedding are separate (untied) matrices; a final LayerNorm precedes the
unembedding.

### Optimizer

`torch.optim.AdamW` with one parameter group per parameter tensor; each group has its own `lr`, `eps` and
`weight_decay`; `betas = (0.9, 0.95)` fixed for every group; no AMSGrad. Per entry, with gradient `g` at step `t`:

    m <- beta1 * m + (1 - beta1) * g
    v <- beta2 * v + (1 - beta2) * g^2
    P <- P * (1 - lr * wd)
    P <- P - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)

### Axes

- `width` (n): the model width (`Model(width=...)`), i.e. the embedding / residual-stream size. The number of
  attention heads is fixed at 4, so the head dimension is n/4 and grows; the number of rotated features per head is
  a quarter of the head dimension (n/16) and grows; the MLP hidden size is 4n. Base width 32.
- `depth` (L): the number of layers (`Model(depth=...)`). Base depth 1.

Fixed: vocabulary 64, sequence length 16, batch size 2 (a training step reads token ids of shape (2, 16)), head count
4, rotary fraction and base, LayerNorm epsilon, number of training steps.

### Knobs

None: the source has no scalar that may be rescaled. The attention score scale `1/sqrt(head_dim)`, the rotary
settings and the LayerNorm epsilon are part of the architecture and stay exactly as written; only per-parameter
init std, lr, eps and weight decay may change.

### Parameters

- `embed_in.weight`: vocabulary x n embedding table.
- `layers.*.input_layernorm.weight`, `layers.*.input_layernorm.bias`: length-n gain and bias of the LayerNorm before
  attention.
- `layers.*.post_attention_layernorm.weight`, `layers.*.post_attention_layernorm.bias`: length-n gain and bias of the
  LayerNorm before the MLP (it reads the same stream as the attention branch).
- `layers.*.attention.query.weight`, `layers.*.attention.key.weight`, `layers.*.attention.value.weight`: n x n
  projections; `layers.*.attention.query.bias`, `layers.*.attention.key.bias`, `layers.*.attention.value.bias`:
  length-n biases.
- `layers.*.attention.dense.weight`: n x n attention output projection; `layers.*.attention.dense.bias`: length n.
- `layers.*.mlp.dense_h_to_4h.weight`: 4n x n; `layers.*.mlp.dense_h_to_4h.bias`: length 4n.
- `layers.*.mlp.dense_4h_to_h.weight`: n x 4n; `layers.*.mlp.dense_4h_to_h.bias`: length n.
- `final_layer_norm.weight`, `final_layer_norm.bias`: length n.
- `embed_out.weight`: vocabulary x n unembedding (no bias).

# Model source (`model.py`)

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 64
SEQ_LEN = 16
N_HEADS = 4
ROTARY_PCT = 0.25
ROTARY_BASE = 10000.0
MLP_RATIO = 4
LN_EPS = 1e-5
INIT_STD = 0.02


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.head_dim = width // N_HEADS
        self.rotary_ndims = int(self.head_dim * ROTARY_PCT)
        self.norm_factor = math.sqrt(self.head_dim)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.dense = nn.Linear(width, width)
        inv_freq = 1.0 / (ROTARY_BASE ** (torch.arange(0, self.rotary_ndims, 2).float() / self.rotary_ndims))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def rope(self, x, cos, sin):
        x_rot, x_pass = x[..., :self.rotary_ndims], x[..., self.rotary_ndims:]
        x_rot = x_rot * cos + rotate_half(x_rot) * sin
        return torch.cat((x_rot, x_pass), dim=-1)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (proj(x).view(B, T, N_HEADS, self.head_dim).transpose(1, 2)
                   for proj in (self.query, self.key, self.value))
        positions = torch.arange(SEQ_LEN, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(positions, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos(), emb.sin()
        q, k = self.rope(q, cos, sin), self.rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0 / self.norm_factor)
        return self.dense(y.transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.dense_h_to_4h = nn.Linear(width, MLP_RATIO * width)
        self.dense_4h_to_h = nn.Linear(MLP_RATIO * width, width)

    def forward(self, x):
        return self.dense_4h_to_h(F.gelu(self.dense_h_to_4h(x)))


class Layer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(width, eps=LN_EPS)
        self.post_attention_layernorm = nn.LayerNorm(width, eps=LN_EPS)
        self.attention = Attention(width)
        self.mlp = MLP(width)

    def forward(self, x):
        return x + self.attention(self.input_layernorm(x)) + self.mlp(self.post_attention_layernorm(x))


class Model(nn.Module):
    def __init__(self, width=64, depth=2):
        super().__init__()
        self.embed_in = nn.Embedding(VOCAB, width)
        self.layers = nn.ModuleList([Layer(width) for _ in range(depth)])
        self.final_layer_norm = nn.LayerNorm(width, eps=LN_EPS)
        self.embed_out = nn.Linear(width, VOCAB, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=INIT_STD)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, idx):
        x = self.embed_in(idx)
        for layer in self.layers:
            x = layer(x)
        return self.embed_out(self.final_layer_norm(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=64, depth=2)
    idx = torch.randint(0, VOCAB, (2, SEQ_LEN))
    logits = model(idx)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), idx.roll(-1, dims=1).reshape(-1))
    loss.backward()
    print(tuple(logits.shape), loss.item())
    for name, p in model.named_parameters():
        print(name, tuple(p.shape))
```
