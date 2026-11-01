# State (2026-10-30)

A snapshot, so check it against `gh pr list` and `git log origin/master`.

## Master
At `81de48cc` or later. Landed so far:
- **Merge train 1** (#27, tasks 1): 31 branches.
- **Integration train 2** (#33, tasks 2, 3, 4, 5, 7, 9):
  - DUAL;
  - Lipschitz certificates, plus the Stiefel / SpectralBall constraints;
  - orthogonal init;
  - liveness and `lint()`;
  - the Reduction record;
  - the attention source axis;
  - max_norm;
  - canonical LP conflicts.
- **Integration train 3** (#43, tasks 6, 10, 11, 19): the rule language, the depth-coherence split in it (decision
  B), frontend reach, TeX-sourced paper references.

- **Integration train 4** (#54, tasks 12, 13, 21, 24, 26): open rule findings (use-mean stepping), the attained step
  magnitude across the optimizer calculus, eight new optimizers, TP limits without pivot hypotheses.

For each, the execution golden was checked on the Windows reference machine (train 3: unchanged; train 4: regenerated,
every line as predicted).

## Open PRs
| PR | Task | What | Next step |
|---|---|---|---|
| #37 | 14 | normalised-stream leftovers | reviewed and fixed; train 5 with the leftovers below |
| #44 | 17 | pathwise precision effects (no longer needs #41) | reviewed, fixed, re-reviewed (head 8ad855f); train 5 |
| #48 | 25 | open coefficient certificates (105/121) | reviewed, two fix rounds (head 5c99976); train 5 |
| #49 | 34 | module conformance on both release models | lead self-check; train 5 |
| #50 | 31 | cited trained-network theorems tied to rules | self-check done (head 152600c5); train 5 |
| #51 | 32 | TP Master Theorem part 2 (stacked on #35) | lead self-check; train 5 after #54 |
| #52 | 30 | Modula superset (DUAL tied, tangent steps, certificate exponents) | reviewed, fix round done (head 5ec70f85); tied lr ∝ n accepted; train 5 |
| #53 | 35 | CPU transfer evidence (HF Llama, ViT) | reviewed, fixed (head f2f302c); train 5 |
| #40, #41 | 15, 16 | Newton–Schulz linear branch; precision theory | tasks still running |
| #55 | 33 | rectangular-class Z-dot, read by `rules.propagation_gain` (touches one `Rules/` arm: reconcile with task 29) | self-check done (head d0a4ce1); train 5 |
| #59 | 8 | lint part 2 (gauge, starvation, fading; per-entry liveness; identical-writes engine fix) | self-check done (head 2f3fe63e); train 5; resolve with #57: router flagged starved under `norm_topk_prob=False` |
| #56 | 22 | attention first-step statistics under masks | finished, self-check done (head a70ed24d); train 5 (execution dump: 78 last-digit summation-order changes) |
| #57 | 27 | frontend reach 2 (torch top-k MoE, tables, T5 bias, Conv1d) | self-check done (head 9f3254af); 4 tradeoffs accepted as recommended; train 5 |
| #58 | 18 | remove the lr-free research | lead self-check |
| #61 | 28 | library silent failures | train 5b |
| #62 | 41 | TP universality (iid every degree, three classes; square Haar layered; rectangular open) | self-check done (head 2f04a8f9); train 6 |
| #63 | 39 | TP almost-sure convergence (rank-free for `StableLipAt` nonlinearities; in-probability chain now a special case, −660 lines) | self-check done (head 89b955f); train 6 |
| #64 | 44 | trained L-layer pre-norm transformer under Adam (every group but W_Q/W_K at step 1; QK later steps open: `AdamNet.lr_deriv`) | self-check done (head 9195104); train 6 |
| #65 | 40 | TP moments without rank stability (transposed case reduced to one stated Prop, `ZdotMom`) | self-check done (head f0a26916); train 6; already merged train 4 + master into #51 (17 real conflicts: merge train 4's branch first so #35's head is the base): reuse it |
| #66 | 45 | joint width–depth limit (α = 1 exponents for every history; trained limit open: `netDk_loo_L2`) | lead self-check; stacked on #51; train 6 |
| #67 | 46 | finite-width TP rates: general n^-1/2 (exponent only); usable proved init widths for relu chains / residual MLPs (15, 52, 89, 127; residual 624–874); relu training rate refuted via KinksOK (n^-1/4 counterexample) | self-check done (head a9312de9); stacked on #51; train 6 |
| #68 | 47 | Adam SDE theorem (agrees with `sde.schedule`; Muon susceptibility counterexample; innovations become a stated default) | lead self-check; train 6 |
| #69 | 43 | engine soundness: x* is the lexicographic max of the executed stable set (k = 1, 2 unconditional; k ≥ 3 given named facts); silent alignment gap at a non-odd activation | lead self-check (engine fix asked); based on #51; train 6 |
| #70 | 42 | ViT per-group diagnostic: per-role base constants, not exponents; Llama norm-gain lr is a theory lead (todo 10.7); undocumented lr·wd coupling under torch AdamW | self-check done (head 1e4a985); stacked on #53; lands after train 5b |
| #71 | 37 | route √k: experts' own changes add as √k (frozen-router test −0.50 ± 0.015); routed output stays 0 along granularity (#49's −0.47 is finite-size); DeepSeek / Kimi exponents unchanged | lead self-check; builds on #49 |
| #72 | 49 | speed bundle (#46 + #60 on train 4): byte-identical output, frontier 2.6× faster, full suite 1:28 at -n 3 (master doesn't finish) | lead self-check; then merge before trains 5a / 5b finish |

Superseded and closed: #46 and #60 (in #72); #35, #39, #42 and #45 (in #54); #16, #34, #36 and #38 (in #43); #23–#26 and #28–#32 (in #33).

## Not yet landed
- **Running:** tasks 8 (lint part 2), 18 (remove the lr-free research) and the finish of 22 (#56) were launched
  2026-10-31 by the orchestrator (8 and 18 had never started); 15, 16 and 23 (#40, #41, #47) are the user's, still running.
- **Tasks 49–51** (speed bundle #46 + #60; train 5a #37 #44 #48 #50 #55 #56; train 5b #52 #53 #57 #59): running.
  Train 6 (Lean TP: #51 #62 #63 #64 #65 #66 #67 #68 #69) when their self-checks are back.
  Train 6's #51 × train-4 merge: start from #65's resolution (f0a26916) rather than redoing it.
- **Tasks 27–35** (frontend reach 2, library silent failures, rule language 2, Modula superset, cited theorems, TP
  part 2, rectangular Z-dot, release-model conformance, CPU transfer evidence): running.
- **DeepSeek in the release (user, 2026-10-31):** gate 1a.1 must pass on its merits, no loosened gate: task 37 (route √k)
  and task 38 (every #49 miss fixed at its root) before DeepSeek's Stage 1a.
- **Critical path to the release:** 34 (gate 1a.1 measures both models), 23 (JUPITER submit-ready), then the user
  submits Stage 1a; 35 is the public evidence until JUPITER results exist; release hygiene after 18.
- **Queued, not yet written:**
  - nondegeneracy beyond task 25 (after 25 lands);
  - after 18: release hygiene (a README focused on transfer, a quickstart, API docs, packaging).

## Train 5 leftovers for #37 (re-review, no must-fix)
- `householder_block_nondegenerate` proves only c(w) ≠ c(0) pointwise; prove `lam < 1` (or positive variance of
  c(w_0)) or reword "non-constant frame maps" in the doc comment and docs.
- `tests/test_sequence.py:87`: drop the redundant `-0.2 <` lower bound (it would fail once the derived -1/4 holds;
  `kept - null > 0.1` already excludes the CLT reading).
- One Δattn/attn number everywhere (docstring -0.16, todo/PR -0.15); wrap `docs/formalization.md:707`.

## Train 5 leftovers for #44 (re-review nits)
- `assumptions.py:~209`: the comment above `ZERO_PRODUCTS` says "none of the kind below"; say zero products need no
  exact-cancellation or exact-copies assumption, only the finiteness and eps condition.
- `tests/test_exact_arithmetic.py:~92-112`: make the "not stated elsewhere" check zoo-wide (no `ZERO_PRODUCTS` in any
  `param_stated` without a delayed first update).
- The fixer hand-inserted one `docs/formalization_map.md` line; the train's map regeneration must confirm it.

## Follow-ups after train 5
- Engine soundness gap (#59): a depth-tied `hyper_residual` accepts unstable stacks (stated, not fixed).

## Pending user decisions (don't act on them)
- **License,** before any PyPI release or public push.
- **"Beat Modula" release-protocol arms** (not approved): a Modula arm, a one-tune every-axis grid, AdamW at zero
  overhead, the MoE exposure test, an HF drop-in demo, fine-tuning/LoRA, and a public verification table.
- **JUPITER Stage 1a / 1b:** the user submits them from `experiments/release/`.
