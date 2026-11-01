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
| #49 | 34 | module conformance on both release models | lead self-check; train 5 |
| #51 | 32 | TP Master Theorem part 2 (stacked on #35) | lead self-check; train 5 after #54 |
| #52 | 30 | Modula superset (DUAL tied, tangent steps, certificate exponents) | reviewed, fix round done (head 5ec70f85); tied lr ∝ n accepted; train 5 |
| #53 | 35 | CPU transfer evidence (HF Llama, ViT) | reviewed, fixed (head f2f302c); train 5 |
| #40, #41 | 15, 16 | Newton–Schulz linear branch; precision theory | tasks still running |
| #59 | 8 | lint part 2 (gauge, starvation, fading; per-entry liveness; identical-writes engine fix) | self-check done (head 2f3fe63e); train 5; resolve with #57: router flagged starved under `norm_topk_prob=False` |
| #57 | 27 | frontend reach 2 (torch top-k MoE, tables, T5 bias, Conv1d) | self-check done (head 9f3254af); 4 tradeoffs accepted as recommended; train 5 |
| #58 | 18 | remove the lr-free research (coverage-checked; a kept rule regained a direct test) | self-check done (head 3c4bea04); lands after trains 5a and 5b: merge master, then the full suite once (it deletes widely) and the Windows golden (−sf=False ×304, two lr-free blocks deleted) |
| #61 | 28 | library silent failures | train 5b |
| #62 | 41 | TP universality (iid every degree, three classes; square Haar layered; rectangular open) | self-check done (head 2f04a8f9); train 6 |
| #63 | 39 | TP almost-sure convergence (rank-free for `StableLipAt` nonlinearities; in-probability chain now a special case, −660 lines) | self-check done (head 89b955f); train 6 |
| #64 | 44 | trained L-layer pre-norm transformer under Adam (every group but W_Q/W_K at step 1; QK later steps open: `AdamNet.lr_deriv`) | self-check done (head 9195104); train 6 |
| #65 | 40 | TP moments without rank stability (transposed case reduced to one stated Prop, `ZdotMom`) | self-check done (head f0a26916); train 6; already merged train 4 + master into #51 (17 real conflicts: merge train 4's branch first so #35's head is the base): reuse it |
| #66 | 45 | joint width–depth limit: α = 1 one-step trained limit proved along joint rays (log L = O(n)) via `netDk_loo_L2`; α = ½ prefix bound for linear ResNet; T ≥ 2 open | self-check done (head 6342f965); stacked on #51; train 6 |
| #67 | 46 | finite-width TP rates: general n^-1/2 (exponent only); usable proved init widths for relu chains / residual MLPs (15, 52, 89, 127; residual 624–874); relu training rate refuted via KinksOK (n^-1/4 counterexample) | self-check done (head a9312de9); stacked on #51; train 6 |
| #68 | 47 | Adam SDE theorem: chain to the exponents closed in Lean (`adam_sde_limit_classes`; diffusion bound explicit only for large K); Adam / AdamW / AdEMAMix covered; Muon trace positive (isotropic), counterexample recorded; innovations a stated default (derivation golden: 780 header lines) | self-check done (head 8c398e6b); train 6 |
| #69 | 43 | engine soundness: x* is the lexicographic max of the executed stable set, every depth (`stage1_all`); odd or one-signed increasing activations; readout-coherence stated assumption in the engine | self-check done (head b9a3df19); based on #51; train 6 |
| #70 | 42 | ViT per-group diagnostic: per-role base constants, not exponents; Llama norm-gain lr is a theory lead (todo 10.7); undocumented lr·wd coupling under torch AdamW | self-check done (head 1e4a985); stacked on #53; lands after train 5b |
| #71 | 37 | route √k: experts' own changes add as √k; routed output 0 along granularity; engine an asymptotic upper bound for SGD / Adam / Muon, with finite-size shares stated (`selected-mean centering`, `row-space share`, `routed flat-update rise`); shared-input correlation in closed form | self-check done (head 8382f938); builds on #49: lands with or after it |
| #72 | 49 | speed bundle (#46 + #60 on train 4): byte-identical output, frontier 2.6× faster, full suite 1:20 at -n 4 with Lean (peak 11.9 GB) | self-check done (head a45fa02f); waits for #73, then the lead merges master, re-audits memo keys (3 known seams from its trial merge) and reruns memo / Lean differential / golden checks |
| #73 | 50 | train 5a (#37 #44 #50 #55 #48 #56): Lean clean; suite 24 failed = 4 seam (fixed) + 19 env pins + golden | lead self-check (SHAMPOO2 init-step assumption asked); then Windows golden (78 rms last-digit lines) and merge; lands before #72 |
| #74 | 29 | rule language 2: 4-channel Lean model, 36/40 kinds from one source (mix being ported), 0 differences on 360k cases, derivation golden identical | lead self-check; lands after #73 and train 5b (port #55's `Rules/` arm and #57's new kinds), own full suite |
| `cl-astra-53` | 53 | astra (ultra) lr transfer, round 2: `tanh_uniform_squared_loss` real and new (fixed-T uniform loss convergence, executed tanh MLP); `tanh_argmin_transfer` conditional with no instance (numerics: unique η* ≈ 3.76 at T = t = 1); rates only for a one-step zero-readout model; ~40 modules unwired | review done; round 3 asked (`results/astra_prompts/53_round3.md`): prove the T = t = 1 instance, wire modules, fix docs |
| #75 | 57 | astra (ultra) long training, round 2: sound but weak (horizon divergence definitional; balanced / constant-feature results width-independent or tautological; counterexample only in absolute error) | review done: not mergeable as is; round 3 sent (`results/astra_prompts/57_round3.md`): explicit H(n) bound + horizon-independent stability on the Gaussian net; then round 4 formalises the gpt-6-pro proof (`docs/research/uniform_in_time.md`; prompt `results/astra_prompts/57_formalize_pro.md`) |
| #76 | 55 | astra (ultra) TP CLT: `network_joint_readout_clt_free` proves the V → ∞ target of the engine's sampled fluctuation (fresh readout at init); homogeneous energy CLT; engine needs no change (the "refuted claim" was a docstring; V = 64 fourth moment 3.093 vs 3.094) | review done; round 3 asked (`results/astra_prompts/55_round3.md`): framing, nonlinear engine tie, own weight law, then the layer-2 hidden CLT |
| #77 | 54 | astra (ultra) block depth 2: sound, but every T = 1 result is α-independent (init decorrelation, corr = O(n^-½), `gauss_corr_sq`), so it can't settle TP6 vs CompleteP; 1024 witnesses vacuous | review done; round 3 asked (`results/astra_prompts/54_round3.md`): the T = 2 learned pairing, Θ(1) at α = 1 vs o(1) at α = ½ |
| #78 | 56 | astra VarDim, round 3 (6c1d2e26): commensurate Master Theorem; engine instances now derived from it with a transpose (forward 1/2, cotangent 1/d, ρ = 4 and 1/4); real moment-feedback witness; Ż = d·X witness; SiLU universality witness; dead code removed | re-review running; then lands after train 6 (base `cl-tp-universal`) |

Superseded and closed: #37, #44, #48, #50, #55 and #56 (in #73); #46 and #60 (in #72); #35, #39, #42 and #45 (in #54); #16, #34, #36 and #38 (in #43); #23–#26 and #28–#32 (in #33).

## Not yet landed
- **Moonshots (tasks 53–57, gpt-6-pro P1–P3):** owned by the local moonshots lead (task 60, an Agent subagent of the CTO session). Forward pasted astra / pro results to it; it opens draft PRs and reports when one is ready for a train.
- **Astra stretch goals 53–57** (Codex Cloud, `gpt-6-astra` at `ultra`, launched 2026-11-01; prompt =
  `astra_preamble.md` + the task file): 53 `task_e_6ae7357bad888333aa1a0269dc1d7b64` (on `cl-rates`), 54
  `task_e_6ae7358a84fc8333a6872d5fed5205ea` (`cl-depth-limit`), 55 `task_e_6ae73592d74883339759f08aed6b5e55`
  (`cl-rates`), 56 `task_e_6ae73599d0488333ad877fff795fa05e` (`cl-tp-universal`), 57
  `task_e_6ae735a19d648333b50e3dfd0a5a6ad0` (`cl-rates`). When one finishes: `codex cloud diff`, apply it in a worktree
  on its base, push as `cl-astra-<N>`, then a Claude cloud lead verifies it (Lean build, statement review) and opens
  the PR stacked on its base. They land after train 6.
- **Running:** tasks 8 (lint part 2), 18 (remove the lr-free research) and the finish of 22 (#56) were launched
  2026-10-31 by the orchestrator (8 and 18 had never started); 15, 16 and 23 (#40, #41, #47) are the user's, still running.
- **Tasks 49–51** (speed bundle #46 + #60; train 5a #37 #44 #48 #50 #55 #56; train 5b #52 #53 #57 #59): running.
  Train 6 (Lean TP: #51 #62–#69): task 59, launched 2026-11-01.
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
