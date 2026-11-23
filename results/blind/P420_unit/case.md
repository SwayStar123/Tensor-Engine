## What this case asks (read first: it overrides the generic question where they differ)

This model is written in a *unit-scaled* form. Every weight matrix and embedding table is stored with entries drawn
i.i.d. N(0, 1) at every size, and every norm gain is stored initialised to the constant 1 at every size. All
size-dependence of the forward pass lives in fixed (non-trainable) Python-float multipliers, the **knobs**, one per
weight use, written explicitly in the source as `self.m_<x> * <layer x>(...)`. The optimizer acts on the stored
tensors.

So, compared with the generic question above:

- **`init_std` is fixed by construction, not asked.** Write `"0"` for every parameter along every axis (for the norm
  gains too: they stay initialised to exactly 1 at every size).
- **Asked: each knob's exponent along each axis** (how `m_<x>` must scale with width and depth, relative to its
  base value written in the source), and **for each parameter the `lr`, `eps` and `wd` exponents** along each axis,
  all in the units of the stored tensor (definitions below).
- **Not asked: the O(1) base values.** The base values of the knobs (the module constants `M_*` in the source, valid
  at the base size width = 32, depth = 1) are fixed O(1) numbers: a 1/sqrt(fan-in)-type normalisation at the base
  size times O(1) gain constants that keep each activation unit-scale at initialisation at the base size (they absorb
  the RMS changes of the activation function, the attention average and similar ops at the base size and sequence
  length 16). You do not have to derive or check these numbers; treat them as given constants. Base lr / eps / wd are
  not asked either.

Answer in the generic JSON schema: `knobs` holds every knob below (keys exactly as listed), `params` every parameter
below with `init_std` all `"0"` and your `lr`, `eps`, `wd` exponents.

## Conventions (pinned)

- **Where a knob sits.** The knob of a parameter multiplies that parameter's use in the forward pass and nothing
  else: `m_q * q(x) = (m_q * W_q) x`, `m_wte * wte(idx)` (the selected embedding rows times `m_wte`), and for a norm
  gain `m_ln_1 * ln_1(x) = (m_ln_1 * g) * x / rms(x)`. Gradients flow through the knob to the stored tensor
  (d loss / d W_q contains the factor m_q). Knobs are never trained and never change during training. The knob of
  parameter `<path>.<x>.weight` is `<path>.m_<x>`.
- **Knob exponents** are relative to the written base value: `m_<x>(width, depth) = M_<X> * (width/32)^a * depth^b`;
  report a and b.
- **`lr`** is the AdamW learning rate of the stored tensor's parameter group (the stored tensor, not the product
  knob x weight, is what AdamW updates).
- **`eps`** is AdamW's epsilon for that group, added to sqrt(v_hat) where v is the running mean of the squared
  gradient of the loss with respect to the stored tensor.
- **`wd`** is AdamW's decoupled weight decay on the stored tensor: `P <- P * (1 - lr * wd)` each step (torch's
  convention), answered for every parameter including norm gains and embeddings.
- **Fixed, not knobs:** `ATTN_SCALE = 1/sqrt(HEAD_DIM)` (the attention logit scale), `NORM_EPS`, the residual additions
  `x = x + branch(...)` (they have no multiplier of their own: a residual branch's output scale is set by the knob of
  the branch's last weight, `m_o` or `m_fc2`), the GELU, and everything else in the source not listed as a knob.

## Optimizer

`torch.optim.AdamW` with one parameter group per parameter tensor; each group has its own `lr`, `eps` and
`weight_decay`; betas fixed at (0.9, 0.95) for every group and every size; bias correction as in torch; no gradient
clipping, no schedule. Per step, for a stored tensor P with gradient g of the loss with respect to P:

    P <- P * (1 - lr * wd)
    m <- beta1 * m + (1 - beta1) * g
    v <- beta2 * v + (1 - beta2) * g**2
    P <- P - lr * (m / (1 - beta1**t)) / (sqrt(v / (1 - beta2**t)) + eps)

## Axes

- **width** n (base 32; trace sizes 32, 64, 128): the model width. The number of attention heads n / 16 grows with
  it; the head dimension `HEAD_DIM = 16` is fixed. The MLP hidden size is 4n.
- **depth** L (base 1): the number of residual blocks (each block = one attention sub-block and one MLP sub-block).
- Fixed: vocabulary 64, sequence length 16 (= the number of learned positions), batch size, number of steps. The
  training step's shape is batch 2 x 16 positions; the loss is a next-token-style cross-entropy on the logits.

## Knobs

All knobs of the source (each multiplies exactly the parameter on its line; blocks repeat with `*` = block index):

| knob | multiplies |
|---|---|
| `m_wte` | `wte.weight` |
| `m_wpe` | `wpe.weight` |
| `blocks.*.m_ln_1` | `blocks.*.ln_1.weight` |
| `blocks.*.attn.m_q` | `blocks.*.attn.q.weight` |
| `blocks.*.attn.m_k` | `blocks.*.attn.k.weight` |
| `blocks.*.attn.m_v` | `blocks.*.attn.v.weight` |
| `blocks.*.attn.m_o` | `blocks.*.attn.o.weight` |
| `blocks.*.m_ln_2` | `blocks.*.ln_2.weight` |
| `blocks.*.mlp.m_fc1` | `blocks.*.mlp.fc1.weight` |
| `blocks.*.mlp.m_fc2` | `blocks.*.mlp.fc2.weight` |
| `m_ln_f` | `ln_f.weight` |
| `m_head` | `head.weight` |

## Parameters

- `wte.weight`: token embedding table, 64 x n.
- `wpe.weight`: learned absolute position embedding table, 16 x n.
- `blocks.*.ln_1.weight`, `blocks.*.ln_2.weight`: RMSNorm gains, n each (pre-norm before attention / MLP).
- `blocks.*.attn.q.weight`, `blocks.*.attn.k.weight`, `blocks.*.attn.v.weight`: n x n each (query / key / value
  projections, split into n/16 heads of size 16).
- `blocks.*.attn.o.weight`: n x n, attention output projection (writes into the residual stream).
- `blocks.*.mlp.fc1.weight`: 4n x n, MLP input projection (followed by GELU).
- `blocks.*.mlp.fc2.weight`: n x 4n, MLP output projection (writes into the residual stream).
- `ln_f.weight`: final RMSNorm gain, n.
- `head.weight`: 64 x n, untied output head (logits).
