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
