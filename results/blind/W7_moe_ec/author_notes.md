# moe_ec author notes (not shown to blind agents)

Status: **refused** (`REFUSED.md`). Engine at 36fae2e31 (tree d131c35, `tensor_engine/` unchanged). No case.md: with
no frozen table there are no knobs to list and nothing to compare.

## Case as written

`model.py`: ViT-style classifier (as wave 6's `P420_vitmoe`: 4x4 patch conv, class token, learned position embedding,
pre-LN blocks of 2-head attention + MoE, final LN, linear head on the class token), with the MLP an expert-choice MoE
(Zhou et al. 2022): affinity = softmax over the experts of a bias-free router; each expert takes its top
`capacity = tokens * TOP_K // experts` tokens of the whole batch (`topk(probs.t(), capacity, dim=-1)`), gathers them
(`rows[index]`), runs its bias-free GELU MLP (stacked (experts, out, in) tensors, `bmm`), scales by the affinity, and
`index_add_`s back. Batch 4 x 5 tokens = 20 tokens, k = 2: capacity 10 at 4 experts, 5 at 8 (integer on every build).
`engine_case.py`: width (32, 64), depth (1, 2), experts (4, 8), `derive_for(graph, ADAM)`; batch was not added (the
trace never got that far; it would need a `TrainingScale` assertion).

## Refusals (all clean `FrontendError`s; no crash)

Every repro is a 4-expert, k = 2 block on embedded token ids (2 x 4 tokens, capacity 4), traced at width (8, 16);
logs in `engine/<repro>.log`. All forms compute the same function (checked in plain torch: equal outputs).

1. `repro_ec_gather.py`, the reference form (= `model.py`'s; `engine/freeze.log` refuses the full case identically,
   at `getitem_10`): `tensor_engine.errors.FrontendError: getitem_4: top-k dispatch from topk: an index into a region
   tensor that is not a flat slot index, token or member`. Expected: a route whose members choose positions.
2. `repro_ec_dim0.py`, top-c over the token axis of the (tokens, experts) scores: `tensor_engine.errors.FrontendError:
   topk: a dispatch selects the largest scores over their last axis (the members)` (as tested in
   `test_selection_other_than_the_largest_over_the_members_rejects`).
3. `repro_ec_onehot.py`, the paper's one-hot dispatch / combine (matmuls): `tensor_engine.errors.FrontendError:
   one_hot: top-k dispatch from topk: one_hot of the member ids has no known semantics in the index algebra`.
   Its first version with a 3-operand einsum combine (`engine/repro_ec_onehot_einsum.log`): `einsum_3: einsum
   'ect,ec,ecd->td' is lowered for one or two operands` (an einsum-lowering limit, not EC-specific).
4. `repro_ec_mask.py`, the same function computed densely (every expert on every token, weighted by affinity x a 0/1
   mask scattered from the top-c ids): `tensor_engine.errors.FrontendError: scatter: top-k dispatch from topk: scatter
   of the member ids has no known semantics in the index algebra`. Its first version (log overwritten by the rerun)
   failed earlier on `einsum 'td,ehd->eth' is lowered to one matmul: one contracted label, one free label of the
   second operand and free labels of the first (several only without batch labels); merge or add labels with a
   reshape first` (einsum lowering, not EC-specific).
5. `repro_ec_threshold.py`, dense with no top-k: threshold = each expert's capacity-th largest affinity from a
   descending sort: `tensor_engine.errors.FrontendError: sort: tuple output from sort is not supported`.
6. `repro_ec_argsort.py`, the same threshold via argsort + gather: `tensor_engine.errors.FrontendError: unsupported op
   argsort at argsort`.

## Observations

- The frontend reads any top-k over a last axis as token choice: for `topk(probs.t(), c)` it takes the experts as
  "tokens" and the token ids as "member ids" (messages 3 and 4 call the chosen token ids "member ids"). It does not
  check that the scores' last axis is the router's member axis; here every downstream use then refuses, so no silent
  misreading was found, but the refusal messages describe the wrong roles.
- Batch coupling: the engine states nothing about it, since no derivation ran. Its `route` primitive is per-position
  by construction (`position_map` POSITION_WISE; its comment: "capacity-based token dropping would make it False") and
  assumes `BALANCED_EXPOSURE` (an expert's exposure k/N on average). Under expert choice the exposure k/N is exact,
  but a token's output depends on the other tokens of the batch (its rank among them per expert), and a token's
  number of experts varies 0..N: neither is expressible in the current primitive.
- No concession freezes while keeping expert choice: the only traced routed form is token choice (top-k over the
  experts per token), which is wave 6's `P420_vitmoe` and drops the distinguishing feature. So no frozen answer.
