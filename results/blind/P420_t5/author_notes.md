# t5 author notes (not shown to blind agents)

## Faithfulness concessions

- **Relative-position bias table at stack level.** HF T5 owns the table in block 0 (`has_relative_attention_bias`)
  and passes the computed bias to later layers. Here each stack (`encoder`, `decoder`) owns one table and passes its
  gathered lookup `(q, k, heads)` to every block. The computation is identical (one table per stack, shared by all
  of that stack's self-attentions, none in cross-attention); only the module that owns it moves, so the repeated
  blocks are identical (`repeated_blocks`).
- **Causal mask as a fixed buffer.** A mask built from shapes inside a block (`torch.ones(queries, keys).tril()`)
  fails the standalone block trace (engine issue 1). The decoder self-attention registers
  `visible = ones(TGT_LEN, TGT_LEN).tril()` instead; this is equivalent because the sequence lengths are fixed.
- **Bias permute inside the attention.** `position_bias.permute(2, 0, 1).unsqueeze(0)` runs inside `Attention` and
  not in `Stack.position_bias`, as a workaround for engine issue 2. The arithmetic is the same.
- **Attention through SDPA.** The scores are computed as `F.scaled_dot_product_attention(q, k, v, attn_mask=bias,
  scale=1.0)`. `bias` is the permuted bias table, and in decoder self-attention it is `masked_fill`ed with -inf by
  the causal buffer; cross-attention passes no mask. This equals T5's manual `softmax(q k^T + bias) v` to 9e-8
  (checked). Run 3 refused the manual form verbatim: `FrontendError: unsupported op masked_fill at masked_fill in
  module decoder.blocks.0.self_attn (Attention)`. The source comment in `softmax` says masking manual-softmax scores
  is expressible only by an added fixed table, which is refused, or by `masked_fill`, which is unsupported. A
  learned score bias plus a causal mask therefore has to go through SDPA's `attn_mask`.
- Bucket function: HF's `_relative_position_bucket`, written out (bidirectional for the encoder, unidirectional
  for the decoder).
- Init: T5's `_init_weights` (factor 1), written explicitly.

## Engine issues found

1. Standalone block trace refuses a shape-built mask (run 1, verbatim):
   `FrontendError: block DecoderBlock: cannot compare executed graph: FX tracing failed (ones() takes 1 positional
   argument but 2 were given); torch.export tracing also failed: missing a required argument: 'x'`
   The source was `torch.ones(queries, keys, dtype=torch.bool, device=x.device).tril()` inside `Attention.forward`
   (`queries, keys` from `x.shape`, `memory.shape`). `_block_graph` symbolic-traces each block alone, so the shape
   ints are proxies. Arguably a gap, since the whole-model trace accepts shape-derived masks
   (`test_masks_not_computed_from_runtime_input_values_pass_the_check`, "shape").
2. **Crash, not a refusal** (run 2): `AttributeError: 'NoneType' object has no attribute 'producer'` at
   `frontend.py` `start_stream` (`producer = x.tensor.producer`). `stream_inputs` takes as a stack's residual
   stream the outside operand of the block's first `add` that has exactly one operand from outside the block. When
   the stack-level gathered score bias (a `Value` of kind "gathered", `tensor=None`) is added to the scores inside
   the block (`scores + position_bias`, the permute done outside the block), that add comes before the residual add
   in node order. So the bias is taken as the stream, and the engine crashes with no `FrontendError`. Smallest
   reproduction: this model with `Stack.position_bias` returning
   `self.relative_attention_bias(buckets).permute(2, 0, 1).unsqueeze(0)` and `Attention` adding it as is, traced
   with a depth axis. A non-gathered stack-level tensor added before the residual would likewise be misread as the
   stream, silently.

## Frozen output (run 4, commit 10bb50f)

- `table.txt` has a row for every parameter in case.md: 28 torch names (`names.json`) map to the base-depth rows,
  and `lm_head.weight` is `shared.weight`. Every value in the multiplier column is 1, `factors.txt` is empty and no
  `free=` is passed, so there are no knobs (case.md says so). `head_scale = width ** -0.5` stays a fixed
  architectural scalar, not a knob. The engine absorbs it in `decoder.final_norm.weight` (init `n^(-1/2)`), as the
  corpus `hf_t5` placement predicts.
- Gaps between T5's own init and the engine's table come from exchange symmetries, recorded in `undetermined.txt`:
  - cross-attention q/k on width (engine -1/2: q init `n^(-1/2)`, k `n^(-3/2)`; T5's init has q `n^-1`, k
    `n^(-1/2)`);
  - each attention norm gain against its v (or cross q) on width and depth;
  - `shared.weight` against `decoder.final_norm.weight` on width.

  A blind answer may pick other members of these families.
- Lint:
  - 2 `dead` findings: relative-bias bucket rows that the short sequences (4 and 3) never index. These rows are
    unreachable at the fixed lengths, which is faithful and not a bug.
  - 1 `vanishing` finding: the cross-attention head-specific scores, a diagnostic.
  - 2 `gauge` findings.
- Worth a look:
  - **Encoder and decoder eps get different depth exponents.** Encoder norms and q/k/v get `L^(-3/2) n^-1`, and
    encoder o/wo and `encoder.final_norm` get `L^(-1/2) n^-1`. The decoder counterparts get `L^-1 n^-1` and `n^-1`
    (no L).
  - Possible cause: every one of the L decoder blocks reads the encoder output, so encoder gradients sum over L
    cross-attentions. That is plausible but unverified.
  - `stated.txt` lists "grown response unchecked: add_4, add_11".
