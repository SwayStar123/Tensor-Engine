F200-G01c | DONE | 13/23 (57%) softmax/attention/CE ops certifiable with zero new per-op core code (10/11 hand-ruled today, 3/12 refused today); strict share under today's `cert` is 0 until one shared instance binder exists

Static census at master bbf02df: rule sources read from `PRIMITIVES` (`rule_set.source`), claims from
`Generated/Credit.lean`, deciders from `Core/Queries.lean`'s `proved` table. 42 torch spellings were traced, but
**without the compiled core** (its build did not finish in the time box), so no certificate was run and every
"accepts" below is a reading of the decider's theorem, not an executed check. No engine, test or doc file changed.

## Definitions

- **Proposable**: the op has a `defn` term and its rows are instances of claims already in the credit table, so a
  generic proposer needs no op-specific knowledge.
- **Certifies with zero new core code**: every structural premise of those instances is decided today by a proved
  core decider on the op's bound term (`prog` / `vt`).
- **Shared gap (counted once, not per op)**: `Core/Cert.lean:207,214` replays only the trusted table
  `Gen.forwardRules op.kind` / `Gen.deltaRules op.kind`. No certificate line carries a proposer's rule instance, and
  the term deciders (`scalar.row`, `scalar.keys`, `slots`, `reads.mask`) are query ops, not read by `cert`. One
  binder (a row justification "claim instance at this op's term", discharged by those deciders) is needed for any op
  class. Until it lands the strict share is 0/23.

## Census

Y0 = certifiable with no new per-op core code. All listed claims are Lean-credited unless noted.

| # | op (spelling) | today | proposable | core decider that accepts / rejects | Y0 | single new checker |
|---|---|---|---|---|---|---|
| 1 | softmax over keys | hand `RuleSet` (`softmax.py:131-141`) | yes: `softmax_uniform_init`, `softmax_derivative` (exact, no conditions) | accepts: `scalar.row` (`rowReply_sound`: weight = e / sum e), `slots` (`normalized_sound`), `scalar.keys` (`softmax_safe`: nonempty row) | yes | none |
| 2 | feature / grouped softmax | hand (`feature_softmax.py:147-155`) | yes: `block_softmax_weights`, `block_softmax_derivative` | same as 1; grouped mask via `scalar.keys` | yes | none |
| 3 | sink softmax | hand (`sink_softmax.py:93-110`) | yes | rejects: row witness gap, the shift is `max(rowmax, sink)` (`docs/todo.md` R10) | no | row witness for a max with an extra operand |
| 4 | score contraction (q·k) | hand (`contract.py:101-127`) | yes: `contract_init_forward`, `contract_self_diagonal`, backward under stated `gradient independence` | accepts: `product` (`Core/Product.lean`), `Coherence` / `Slices`, `scalar.keys` (`diagonal_sound`) | yes | none |
| 5 | attend (weights·values) | hand (`attend.py:88-117`) | yes: `attend_mean_plus_noise`, `attention_score_scale_moment`, `attend_backward_*` | accepts: `overlap` (`Core/Overlap.lean`), `support` (`check_average`), `Cert.coreAverage`; `attention_value_weight_gradient` and `attention_average_energy` are not in the credit table | yes | none |
| 6 | fixed masks: causal, window, blocks, bool table, 0/-inf float | hand (`keymask.py:226-231`) plus the frontend classifier | yes: `keymask_restriction`, `keymask_hidden_diagonal` | accepts: `reads.mask` (`maskLag_sound`, `mask_shows`), `scalar.keys` (`keyReply_sound`, `masked_gain_sound`), `scalar.window` | yes | none |
| 7 | learned score bias | hand, "no term yet" (`score_bias.py:33`) | yes once its `defn` binds: `Bias`'s term rule | none needed in the core | yes | none (Python binding) |
| 8 | `F.scaled_dot_product_attention` | frontend composite of 4, 6, 1, 5 | yes | as its parts | yes | none |
| 9 | `nn.MultiheadAttention` | frontend composite | yes | as its parts | yes | none |
| 10 | cross-entropy objective at the boundary | declared law (`objectives.py`) | yes: seed Θ(1) | accepts: `Netsor.provedLoss` ("cross_entropy", ≥ 2 classes); the law name is a trusted field | yes | none |
| 11 | top-k routing weights (`route`) | already term-sourced (`route.py:202`) | yes: `route_*` (`route_flip` under stated `route margin`) | accepts: `reads.member` (`Member.covers_all`), `Selection.once`; `TermEval` excludes `sel` | yes | none |
| 12 | respelled softmax in model code (`exp/sum`, `exp(z - log sum)`) | refused | yes | accepts: `rowReply_sound` (any spelling); `equivalent` (`Core/Canonical`) rejects: no reciprocal, pow, log, `Stop` | yes | none |
| 13 | softmin, temperature-scaled scores | refused | yes: a gain on the scores, then 1 | accepts: `scalar.keys` (`gain_action_sound`), then as 1 | yes | none |
| 14 | finite additive mask / fixed score table | refused ("needs a fixed-table score rule") | yes: a bounded shift keeps the row and the spread premise | accepts: `rowReply_sound` ("one shifted exponential over the sum"), `shift_action_sound` | yes (least sure) | none |
| 15 | `log_softmax`, fixed axis | refused (no scalar law) | no credited claim for log-weight rows | `rowReply` gives the log law on its domain only; no floor on the weight | no | certified positive floor of a row weight |
| 16 | `logsumexp`, fixed axis | refused | no claim | same gap as 15 | no | same as 15 |
| 17 | `nll_loss(log_softmax)`, manual CE, `kl_div` | refused | through 15 | same gap as 15 | no | same as 15 |
| 18 | `logsumexp` / top-k values / max over a growing axis | refused (logarithmic order statistic) | no | rejects: `Core/Scale.lean` holds power-law monomials only | no | none fits (out of scope, `aten_lowering.md`) |
| 19 | CE with label smoothing or weights, BCE-with-logits | refused / not declarable | yes: bounded seed | rejects: `provedLoss` is a closed name table | no | loss-derivative law decided from a scalar program |
| 20 | data-dependent masks (`key_padding_mask`, top-k sparse attention) | refused | no: the visible-key count is a data law | none | no | none (a stated premise, not a checker) |
| 21 | `gumbel_softmax` | refused | no: needs a Gumbel draw law | none | no | none (a claim, not a checker) |
| 22 | argmax / hard one-hot ids | refused in the no-core probe | unclear | `step.leaf` (`Core/Step.lean`) exists; not run | no | not established |
| 23 | softmax over the batch axis, `dim=None` | refused by design | no | none | no | none |

Sinkhorn (adjacent, not counted): hand; `alternating` (`check_sound`) accepts its spine, its later sums need a
positive-normalisation read (`docs/todo.md`).

Three new checkers cover every "no" row that a checker can cover: the sink row witness (3), the row-weight floor
(15, 16, 17) and a loss-derivative decider (19). Rows 18, 20, 21 and 23 need a premise, a claim or a new scale
kind, not a checker.

## Hand-written lines that would go

Rule sets (102 lines; 84 before the sink witness lands):

| file | lines | count |
|---|---|---|
| `tensor_engine/primitives/softmax.py` | 131-141 | 11 |
| `tensor_engine/primitives/feature_softmax.py` | 147-155 | 9 |
| `tensor_engine/primitives/sink_softmax.py` | 93-110 | 18 |
| `tensor_engine/primitives/attend.py` | 88-117 | 30 |
| `tensor_engine/primitives/keymask.py` | 226-231 | 6 |
| `tensor_engine/primitives/contract.py` | 101-127 | 27 |
| `tensor_engine/primitives/score_bias.py` | 33 | 1 |

- `tensor_engine/defn/rules.py:345-354` and `426-431` (16 lines): `softmax_parts`, a spelling matcher that hands a
  softmax-shaped term back to the hand primitives; `rowReply` certifies the same fact from the value.
- Their generated twins in `formal/TensorEngine/Rules/Gen.lean` follow.
- Frontend spelling arms in `tensor_engine/frontend.py` are candidates only (about 350 lines by `def` ranges:
  `masks_scores` / `score_mask` 6837-6868, `softmax` 6869-6910, `attention_mask` 6982-7048, `multihead_attention`
  from 7091, `sdpa` 9396-9468, `group_softmax` from 10664). They go with the ATen lowering reading these ops, not
  with certification.

## Limits of this census

- The verified core was not compiled here, so no decider was executed on any of these terms. Most of the 42 traced
  spellings refused with "verified core unavailable" or a conservative no-core refusal; only the core-independent
  refusals (rows 14-19, 21, 23) are evidence about today's engine.
- Rows 14 and 22 are the least sure verdicts; row 22 is counted as not certifiable.
- Whether a row's claim list is complete is stated, not mechanised (`docs/research/derivation_certificates.md`), and
  that carries over to any proposer.
