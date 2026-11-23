# P420 gemma: author notes (not shown to blind agents)

Frozen at commit in `engine/commit.txt`; trace `axes={"width": (32, 64), "depth": (1, 2)}`, input (4, 8) token ids,
`free={"lm_head": ("width", "depth")}`, `derive_for(graph, ADAM)`, `parameterize(derivation, ADAM)`. No declared
assumptions or geometry. All engine names equal the torch names (`engine/names.json`); `lm_head.weight` is tied to
`embed.weight` and has no row of its own.

## Knob mapping

- `Model.head_multiplier` = the `free=` factor on `lm_head` (`engine/factors.txt`: `{'lm_head': n^(-1/2)}`, depth 0).
- The soft caps are not knobs: the engine reads them as fixed constants (the trace records `tanh` ops on scaled
  scores / logits; nothing makes them free). `embed_scale = sqrt(width)` and `head_dim ** -0.5` are likewise fixed
  power laws in the source (lint: the fixed attention scale n^-1/2 vs derived n^-1 is carried by q/k, n^-1/4 each).
- Every other table column has multiplier 1.

## Concessions (two parts of Gemma 2 could not be kept)

1. **No causal mask.** With the score soft-cap, the scores cannot go through `F.scaled_dot_product_attention`, and
   every plain-torch way to causally mask explicit scores is refused by the frontend. Each was run through the queue
   with the attention line replaced (model otherwise as frozen):
   - `scores.masked_fill(~causal, float("-inf")).softmax(-1)` ->
     `FrontendError: unsupported op masked_fill at masked_fill in module blocks.0.attn (Attention)`
   - `(scores + torch.where(causal, 0.0, float("-inf"))).softmax(-1)` ->
     `FrontendError: add_4: adding a fixed table with non-finite entries (e.g. an additive -inf mask)`
   - `(scores + torch.where(causal, 0.0, torch.finfo(torch.float32).min)).softmax(-1)` (HF Gemma 2 eager's form) ->
     `FrontendError: softmax: softmax of scores with a fixed table 'where' added (an additive mask or position bias) is not modelled`
   - `torch.where(causal, scores, float("-inf")).softmax(-1)` ->
     `FrontendError: unsupported op _VariableFunctionsClass.where at where in module blocks.0.attn (Attention)`
   (`causal = positions[:, None] >= positions[None, :]`, `positions = torch.arange(t)`; `torch.ones(t, t)` fails
   earlier, in the per-block FX comparison, because t is symbolic there.) The engine has a `keymask` op
   (`primitives/keymask.py`, test `test_a_softcap_before_the_mask_still_restricts_the_contraction`) that would
   express softcap-then-causal-mask, but no frontend pattern reaches it from plain torch. So the soft-capped
   attention is traced unmasked (bidirectional): T = 8 is fixed, so the key count is fixed either way; the
   soft-cap (the case's point) is kept on both scores and logits.
2. **No post-branch norms (Gemma 2's sandwich norm).** With `post_attention_layernorm` / `post_feedforward_layernorm`
   (`(1 + w)` gains, zero init) around each branch, the trace succeeds but the derivation is infeasible along depth:
   `tensor_engine.solve.Infeasible: [depth] no stable parameterization exists: every case of the stability and
   desiderata constraints is infeasible; conflicting rows: term of F[embed.weight]; embed.weight is O(1) at init;
   term of F[rms_norm_1]; term of F[mul_12]; branches of add_6 summed over depth stay within the stream's scale at
   init, under the pinned values of sigma[blocks.0.post_attention_layernorm.weight]`.
   This reads as correct, not a bug: the post-norm output is Theta(1) at init whatever the branch's weights, its
   gain is `1 + 0` (the zero init is pinned, the 1 is fixed), and the model has no free branch multiplier, so L
   blocks cannot each contribute Theta(1/L) next to an O(1) embedding. Adding a residual multiplier would not be
   Gemma 2, so the frozen case is the pre-norm-only (Gemma-1-style block) subset. The refused variant is `Block`
   with `x + post_norm(branch(pre_norm(x)))` for both branches, everything else as frozen.

## Engine output worth a look

- `undetermined.txt`: a depth trade-off between sigma[embed.weight] and alpha[lm_head] (embedding init L^-1 with
  head multiplier L^1 is an alternative; engine picks 0 for both), and a width trade-off on the same pair (engine
  picks embed init n^-1/2 with head n^-1/2). A blind solver may list these as open families.
- lint: q/k and v/o and up/down rescaling symmetries (gauge), liveness unchecked because of the rotary buffer.
- q/k init n^-3/4, lr n^-5/4, eps L^-1 n^-5/4, wd n^5/4: the fixed n^-1/2 attention scale vs derived n^-1 split
  over q and k (n^-1/4 each). The scores also pass through tanh(./50): the engine treats the cap as fixed and reads
  tanh as linear at O(1) inputs ("nondegenerate reads ... matmul (read by tanh)" is stated, not derived).
- eps of o_proj / down_proj is n^-1 with no L factor while every other block parameter has L^-1; wd of o_proj /
  down_proj is L n. Plausible (their gradients are the stream gradient, not shrunk by L), but check it against the
  blind answers.
