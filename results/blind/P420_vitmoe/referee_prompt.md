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

## Case: Vision Transformer with a mixture-of-experts MLP (V-MoE style)

A ViT classifier: a strided convolution embeds 4x4 patches, a learned class token is prepended, a learned position
embedding is added, then L pre-LayerNorm blocks (multi-head self-attention, then a mixture-of-experts MLP, each on a
residual branch), a final LayerNorm, and a linear head on the class token's output. In every block the MLP is a
mixture of experts: a bias-free linear router gives each token N logits, a softmax over all N experts is taken, the
top k = 2 experts are selected, their two probabilities are renormalised to sum to one (equivalently, a softmax over the
two selected logits), and the token's output is the weighted sum of the two selected experts' outputs. Each expert is a
bias-free two-layer GELU MLP (width -> 2 x width -> width). The experts' matrices are stored stacked, one tensor per
layer type with the expert index first. There is no capacity limit (no tokens are dropped) and no auxiliary loss.

### Optimizer

`torch.optim.AdamW` with one parameter group per parameter tensor, each with its own `lr`, `eps` and `weight_decay`;
betas fixed at (0.9, 0.999). Per step, for each parameter P with gradient g:

    m <- beta1 m + (1 - beta1) g;   v <- beta2 v + (1 - beta2) g^2
    P <- P * (1 - lr * wd) - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)

(For the stacked expert tensors the update is entrywise as written: one tensor, one lr / eps / wd for all experts.)

### Axes

- `width` (n): the hidden size. Grows: the residual stream, the patch-embedding output channels, the class token and
  position embedding's feature size, q / k / v / output projections, each expert's hidden size (2n), the router's input.
  The number of attention heads stays fixed at 2, so the head dimension is n / 2 (attention uses the standard
  softmax(q k^T / sqrt(head_dim)) scaling, as written in the source).
- `depth` (L): the number of blocks.
- `experts` (N): the number of experts per block. Grows: the router's output size and the leading (expert) dimension
  of the stacked expert tensors. Fixed: top-k = 2 selected per token, each expert's size. Routing is taken to be
  balanced: each expert receives on average a k / N share of the batch's token slots per step (B x T x k / N of them).
- Fixed: image size 8 x 8, 3 channels, patch size 4 (4 patches + 1 class token = 5 tokens), 10 classes, batch size,
  number of training steps.
- Base sizes (where the user tunes): width 32, depth 1, experts 4. Training step shape: a batch of 2 images
  (2 x 3 x 8 x 8), i.e. 10 tokens and 20 expert slots per block per step.

### Knobs

None. The source has no rescalable scalar constant: the attention scale is fixed at 1 / sqrt(head_dim) and the
residual branches are added unscaled; everything must be done through init std, lr, eps and wd.

### Parameters

- `patch.weight`: patch-embedding convolution kernel, n x 3 x 4 x 4; `patch.bias`: n.
- `cls_token`: class token, 1 x 1 x n.
- `pos_embed`: position embedding, 1 x 5 x n.
- `blocks.*.ln1.weight`, `blocks.*.ln1.bias`: pre-attention LayerNorm gain and bias, n each.
- `blocks.*.attn.q.weight`, `blocks.*.attn.k.weight`, `blocks.*.attn.v.weight`: query / key / value projections,
  n x n each; `blocks.*.attn.q.bias`, `blocks.*.attn.k.bias`, `blocks.*.attn.v.bias`: n each.
- `blocks.*.attn.proj.weight`: attention output projection, n x n; `blocks.*.attn.proj.bias`: n.
- `blocks.*.ln2.weight`, `blocks.*.ln2.bias`: pre-MoE LayerNorm gain and bias, n each.
- `blocks.*.moe.router.weight`: router, N x n.
- `blocks.*.moe.up`: stacked expert input matrices, N x 2n x n (expert e's matrix is `up[e]`, 2n x n).
- `blocks.*.moe.down`: stacked expert output matrices, N x n x 2n (expert e's matrix is `down[e]`, n x 2n).
- `ln_f.weight`, `ln_f.bias`: final LayerNorm gain and bias, n each.
- `head.weight`: classification head, 10 x n; `head.bias`: 10.

# Model source (`model.py`)

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE = 8          # image side (pixels)
PATCH = 4          # patch side: (IMAGE // PATCH) ** 2 = 4 patches, plus one class token
CHANNELS = 3
CLASSES = 10
HEADS = 2          # attention heads (fixed); head dim = width // HEADS
TOP_K = 2          # experts selected per token (fixed)
EXPERT_RATIO = 2   # each expert's hidden size = EXPERT_RATIO * width
LN_EPS = 1e-5


def _normal(weight, std):
    with torch.no_grad():
        weight.normal_(0.0, std)


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (f(x).view(b, t, HEADS, d // HEADS).transpose(1, 2) for f in (self.q, self.k, self.v))
        y = F.scaled_dot_product_attention(q, k, v)          # softmax(q k^T / sqrt(head_dim)) v
        return self.proj(y.transpose(1, 2).reshape(b, t, d))


class MoE(nn.Module):
    """Softmax router over the experts, top-k selection, gate weights renormalised over the selected experts
    (= a softmax over the selected experts' logits); each expert a bias-free GELU MLP."""

    def __init__(self, width, experts):
        super().__init__()
        hidden = EXPERT_RATIO * width
        self.router = nn.Linear(width, experts, bias=False)
        self.up = nn.Parameter(torch.empty(experts, hidden, width))      # expert e: hidden x width
        self.down = nn.Parameter(torch.empty(experts, width, hidden))    # expert e: width x hidden

    def forward(self, x):
        b, t, d = x.shape
        rows = x.reshape(-1, d)
        probs = torch.softmax(self.router(rows), dim=-1)
        weights, members = torch.topk(probs, TOP_K, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        ids = members.reshape(-1)
        slots = rows.repeat_interleave(TOP_K, dim=0)                     # each token once per selected expert
        h = F.gelu(torch.bmm(self.up[ids], slots.unsqueeze(-1)).squeeze(-1))
        y = torch.bmm(self.down[ids], h.unsqueeze(-1)).squeeze(-1) * weights.reshape(-1).unsqueeze(-1)
        return y.view(-1, TOP_K, d).sum(1).reshape(b, t, d)


class Block(nn.Module):
    def __init__(self, width, experts):
        super().__init__()
        self.ln1 = nn.LayerNorm(width, eps=LN_EPS)
        self.attn = Attention(width)
        self.ln2 = nn.LayerNorm(width, eps=LN_EPS)
        self.moe = MoE(width, experts)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.moe(self.ln2(x))


class Model(nn.Module):
    def __init__(self, width=32, depth=1, experts=4):
        super().__init__()
        patches = (IMAGE // PATCH) ** 2
        self.patch = nn.Conv2d(CHANNELS, width, PATCH, stride=PATCH)
        self.cls_token = nn.Parameter(torch.empty(1, 1, width))
        self.pos_embed = nn.Parameter(torch.empty(1, patches + 1, width))
        self.blocks = nn.ModuleList(Block(width, experts) for _ in range(depth))
        self.ln_f = nn.LayerNorm(width, eps=LN_EPS)
        self.head = nn.Linear(width, CLASSES)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):               # std 1/sqrt(fan_in), zero bias
                _normal(module.weight, 1.0 / math.sqrt(module.weight[0].numel()))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, MoE):                                # std 1/sqrt(fan_in) per expert matrix
                _normal(module.up, 1.0 / math.sqrt(module.up.shape[2]))
                _normal(module.down, 1.0 / math.sqrt(module.down.shape[2]))
        _normal(self.cls_token, 0.02)
        _normal(self.pos_embed, 0.02)

    def forward(self, image):
        x = self.patch(image).flatten(2).transpose(1, 2)                  # (batch, patches, width)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x)[:, 0])


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=32, depth=2, experts=4)
    image = torch.randn(2, CHANNELS, IMAGE, IMAGE)
    logits = model(image)
    assert logits.shape == (2, CLASSES)
    F.cross_entropy(logits, torch.tensor([1, 2])).backward()
    for name, p in model.named_parameters():
        print(f"{name:28s} {tuple(p.shape)!s:16s} std={p.detach().std().item():.4f} grad={p.grad.norm().item():.2e}")
```

# Disputed cells

# Disputed cells: vitmoe

Exponents are per axis (width n, depth L, experts N) of the coefficient relative to its base value. Cells marked
DISPUTED differ between claim A and claim B; the other cells of each group are context. Cell ids are
`<parameter>|<coefficient>|<axis>`.

## Linked group — Group 1: attention query / key (q.weight, q.bias, k.weight, k.bias)

Format: `cell id`: A value / B value [status].

- `blocks.*.attn.q.weight|init_std|width`: A -3/4 / B -3/4 [context, agree]
- `blocks.*.attn.q.weight|init_std|depth`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.weight|init_std|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.weight|lr|width`: A -5/4 / B -5/4 [context, agree]
- `blocks.*.attn.q.weight|lr|depth`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.weight|lr|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.weight|eps|width`: A -5/4 / B -3/4 [DISPUTED]
- `blocks.*.attn.q.weight|eps|depth`: A -1 / B -1 [context, agree]
- `blocks.*.attn.q.weight|eps|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.weight|wd|width`: A 5/4 / B 5/4 [context, agree]
- `blocks.*.attn.q.weight|wd|depth`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.weight|wd|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.bias|init_std|width`: A zero / B zero [context, agree]
- `blocks.*.attn.q.bias|init_std|depth`: A zero / B zero [context, agree]
- `blocks.*.attn.q.bias|init_std|experts`: A zero / B zero [context, agree]
- `blocks.*.attn.q.bias|lr|width`: A -1/4 / B -1/4 [context, agree]
- `blocks.*.attn.q.bias|lr|depth`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.bias|lr|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.bias|eps|width`: A -5/4 / B -3/4 [DISPUTED]
- `blocks.*.attn.q.bias|eps|depth`: A -1 / B -1 [context, agree]
- `blocks.*.attn.q.bias|eps|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.bias|wd|width`: A 1/4 / B 1/4 [context, agree]
- `blocks.*.attn.q.bias|wd|depth`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.bias|wd|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.k.weight|init_std|width`: A -3/4 / B -3/4 [context, agree]
- `blocks.*.attn.k.weight|init_std|depth`: A 0 / B 0 [context, agree]
- `blocks.*.attn.k.weight|init_std|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.k.weight|lr|width`: A -5/4 / B -5/4 [context, agree]
- `blocks.*.attn.k.weight|lr|depth`: A 0 / B 0 [context, agree]
- `blocks.*.attn.k.weight|lr|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.k.weight|eps|width`: A -5/4 / B -3/4 [DISPUTED]
- `blocks.*.attn.k.weight|eps|depth`: A -1 / B -1 [context, agree]
- `blocks.*.attn.k.weight|eps|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.k.weight|wd|width`: A 5/4 / B 5/4 [context, agree]
- `blocks.*.attn.k.weight|wd|depth`: A 0 / B 0 [context, agree]
- `blocks.*.attn.k.weight|wd|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.k.bias|init_std|width`: A zero / B zero [context, agree]
- `blocks.*.attn.k.bias|init_std|depth`: A zero / B zero [context, agree]
- `blocks.*.attn.k.bias|init_std|experts`: A zero / B zero [context, agree]
- `blocks.*.attn.k.bias|lr|width`: A not applicable (no optimizer step) / B -1/4 [DISPUTED]
- `blocks.*.attn.k.bias|lr|depth`: A not applicable (no optimizer step) / B 0 [DISPUTED]
- `blocks.*.attn.k.bias|lr|experts`: A not applicable (no optimizer step) / B 0 [DISPUTED]
- `blocks.*.attn.k.bias|eps|width`: A not applicable (no optimizer step) / B -3/4 [DISPUTED]
- `blocks.*.attn.k.bias|eps|depth`: A not applicable (no optimizer step) / B -1 [DISPUTED]
- `blocks.*.attn.k.bias|eps|experts`: A not applicable (no optimizer step) / B 0 [DISPUTED]
- `blocks.*.attn.k.bias|wd|width`: A not applicable (no optimizer step) / B 1/4 [DISPUTED]
- `blocks.*.attn.k.bias|wd|depth`: A not applicable (no optimizer step) / B 0 [DISPUTED]
- `blocks.*.attn.k.bias|wd|experts`: A not applicable (no optimizer step) / B 0 [DISPUTED]

- Claim A: blocks.*.attn.k.bias: declares this parameter has exactly zero gradient (a per-head shift of all keys cancels in the softmax), so it receives no optimizer step and its lr / eps / wd are not applicable.
- Claim B: blocks.*.attn.k.bias: declares this parameter has exactly zero gradient (a per-head shift of all keys cancels in the softmax), so any lr / eps / wd exponents are admissible; the listed values are its chosen member.
- Claim B: q / k split: declares the split of the attention-logit scale between q and k open (q coordinates n^-a, k coordinates n^-(1/2-a), a in [0, 1/2]; width exponents q.weight init -1/2-a, lr -1-a, wd 1+a, eps -1+a; k.weight init -1+a, lr -3/2+a, wd 3/2-a, eps -1/2-a) and picks a = 1/4.

## Linked group — Group 2: MoE router (moe.router.weight)

Format: `cell id`: A value / B value [status].

- `blocks.*.moe.router.weight|init_std|width`: A -1 / B -1 [context, agree]
- `blocks.*.moe.router.weight|init_std|depth`: A 0 / B 0 [context, agree]
- `blocks.*.moe.router.weight|init_std|experts`: A 0 / B 0 [context, agree]
- `blocks.*.moe.router.weight|lr|width`: A -1 / B -1 [context, agree]
- `blocks.*.moe.router.weight|lr|depth`: A 0 / B 0 [context, agree]
- `blocks.*.moe.router.weight|lr|experts`: A 0 / B 0 [context, agree]
- `blocks.*.moe.router.weight|eps|width`: A -1/2 / B 0 [DISPUTED]
- `blocks.*.moe.router.weight|eps|depth`: A -1 / B -1 [context, agree]
- `blocks.*.moe.router.weight|eps|experts`: A -1/2 / B -1 [context, inside the declared open family]
- `blocks.*.moe.router.weight|wd|width`: A 1 / B 1 [context, agree]
- `blocks.*.moe.router.weight|wd|depth`: A 0 / B 0 [context, agree]
- `blocks.*.moe.router.weight|wd|experts`: A 0 / B 0 [context, agree]

- Claim B: blocks.*.moe.router.weight: declares its width init exponent open (any value <= -1, including zero init) and picks -1.
- Claim B: blocks.*.moe.router.weight (also moe.up, moe.down): declares the experts exponent of eps open between -1 and 0 (-1/2 for a steady-state reading of the second moment) and pick -1.
