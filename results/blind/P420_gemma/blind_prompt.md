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

## Case: Gemma-2-style language model with logit soft-capping

The model (`Model(width=..., depth=...)` in model.py below) is a token model in the style of Gemma 2: token
embedding multiplied by sqrt(width), a stack of pre-norm blocks (rotary multi-head self-attention, then a gated-GELU
MLP), a final RMSNorm, and an output head tied to the embedding. RMSNorm gains are stored as `weight` and applied as
`(1 + weight)`, with `weight` initialised to zero. No biases. Two soft caps are part of the architecture and stay
exactly as written: every attention score is replaced by `50 * tanh(score / 50)` before the softmax, and every
output logit by `30 * tanh(logit / 30)`. Attention in this case attends to all positions (no causal mask). The loss is
cross-entropy of the soft-capped logits against token targets.

### Optimizer

`torch.optim.AdamW` with one parameter group per trainable tensor. Per group: learning rate `lr`, epsilon `eps`,
decoupled weight decay `wd` (`P <- P * (1 - lr * wd)` each step, then the Adam step). Betas are fixed at
(0.9, 0.95) for every group and do not change with size. Bias correction as in torch.

### Axes

- **width** n = `width` (base 32): the model dimension. The number of heads is fixed (`HEADS = 2`), so the head
  dimension is n / 2 and grows with n; the MLP hidden size is 4n. Vocabulary (64), sequence length (8), batch
  size (4) and the number of training steps stay fixed.
- **depth** L = `depth` (base 1): the number of blocks; every block has the same shape.

The training step's input is a (4, 8) batch of token ids.

### Knobs

- `Model.head_multiplier` (1.0 at the base size): multiplies the tied head's output logits before the final soft
  cap.

Everything else in the source is fixed: `embed_scale = sqrt(width)`, the attention scale `head_dim ** -0.5`, the
two soft-cap constants, the RMSNorm epsilon and the `(1 + weight)` form of the gains. `INIT_STD` is the base init
std of every embedding / linear weight at the base size (its size dependence is what you answer as `init_std`).

### Parameters

- `embed.weight`: VOCAB x n. The token embedding; the same tensor is the output head's weight
  (`lm_head.weight` is tied to it, so it is one parameter with one lr / eps / wd).
- `blocks.*.input_layernorm.weight`: n. Gain (as `1 + weight`) of the RMSNorm before attention; zero init.
- `blocks.*.attn.q_proj.weight`, `blocks.*.attn.k_proj.weight`, `blocks.*.attn.v_proj.weight`: n x n.
  Query / key / value projections (2 heads of size n / 2; rotary embedding on queries and keys).
- `blocks.*.attn.o_proj.weight`: n x n. Attention output projection, written into the residual stream.
- `blocks.*.pre_feedforward_layernorm.weight`: n. Gain (as `1 + weight`) of the RMSNorm before the MLP; zero init.
- `blocks.*.mlp.gate_proj.weight`, `blocks.*.mlp.up_proj.weight`: 4n x n. Gate (through tanh-approximated GELU)
  and up projections of the gated MLP.
- `blocks.*.mlp.down_proj.weight`: n x 4n. MLP output projection, written into the residual stream.
- `norm.weight`: n. Gain (as `1 + weight`) of the final RMSNorm before the tied head; zero init.

# Model source (`model.py`)

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 64
SEQ = 8
BATCH = 4
HEADS = 2
FF_MULT = 4
ROPE_BASE = 10000.0
NORM_EPS = 1e-6
ATTN_SOFTCAP = 50.0
FINAL_SOFTCAP = 30.0
INIT_STD = 0.02


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.eps = NORM_EPS
        self.weight = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * (1.0 + self.weight)


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.head_dim = width // HEADS
        self.scaling = self.head_dim ** -0.5
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)
        self.register_buffer("inv_freq", 1.0 / (ROPE_BASE ** (torch.arange(0, self.head_dim, 2).float()
                                                                / self.head_dim)))

    def rope(self, x):
        positions = torch.arange(x.shape[-2])
        freqs = positions[:, None].float() * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        return x * emb.cos()[None, None] + rotate_half(x) * emb.sin()[None, None]

    def forward(self, x):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, HEADS, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, HEADS, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, HEADS, self.head_dim).transpose(1, 2)
        q, k = self.rope(q), self.rope(k)
        scores = (q @ k.transpose(-1, -2)) * self.scaling
        scores = ATTN_SOFTCAP * torch.tanh(scores / ATTN_SOFTCAP)
        probs = scores.softmax(-1)
        return self.o_proj((probs @ v).transpose(1, 2).reshape(b, t, -1))


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate_proj = nn.Linear(width, FF_MULT * width, bias=False)
        self.up_proj = nn.Linear(width, FF_MULT * width, bias=False)
        self.down_proj = nn.Linear(FF_MULT * width, width, bias=False)

    def forward(self, x):
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.input_layernorm = RMSNorm(width)
        self.attn = Attention(width)
        self.pre_feedforward_layernorm = RMSNorm(width)
        self.mlp = MLP(width)

    def forward(self, x):
        x = x + self.attn(self.input_layernorm(x))
        return x + self.mlp(self.pre_feedforward_layernorm(x))


class Model(nn.Module):
    def __init__(self, width=64, depth=2):
        super().__init__()
        self.embed_scale = math.sqrt(width)
        self.head_multiplier = 1.0
        self.embed = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.norm = RMSNorm(width)
        self.lm_head = nn.Linear(width, VOCAB, bias=False)
        self.lm_head.weight = self.embed.weight
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=INIT_STD)

    def forward(self, tokens):
        x = self.embed(tokens) * self.embed_scale
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.norm(x)) * self.head_multiplier
        return FINAL_SOFTCAP * torch.tanh(logits / FINAL_SOFTCAP)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=64, depth=2)
    tokens = torch.randint(0, VOCAB, (BATCH, SEQ))
    logits = model(tokens)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), tokens.roll(-1, 1).reshape(-1))
    loss.backward()
    print(tuple(logits.shape), loss.item())
    print(sorted(name for name, _ in model.named_parameters()))
```
