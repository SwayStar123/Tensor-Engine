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
