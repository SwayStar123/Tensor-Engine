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
