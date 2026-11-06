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
| #47 | 23 | JUPITER release pipeline submit-ready | decisions applied (001cbaa0). Gate 1a.1 investigation → PR #107 (into #47): the logit miss is the derived finite-width case (a). The A term (Adam sign law) has its crossover at ≈ 390, the B term (vocab 320) at ≈ 800. Now `Derivation.crossovers` and `Derivation.unsound` are structured data; crossover rows are checked one-sided. Every engine and μP row passes on CPU. User decisions 2026-11-04: (1) crossover rows also get a low-side check: fit the engine's own declared two-term law and require its leading term to be significantly positive (a mutant with a vanishing update must fail); (2) SP rows undetermined via `Derivation.unsound` are reported, not failed. Applied (#107 at 7f8ebbb3): the low side is a per-seed fit of the derived law with a t-test on a > 0 plus a lack-of-fit F test (catches slow decay); a 0.05 gate error rate was registered. Llama passes on all arms. DeepSeek fails: μP keymask_1/mix_5 have t = 7.5 and 2.9 against 14.1 needed at 3 seeds, which looks like low power (6 seeds give t = 11.6 and 5.1). Decided 2026-11-04: keep 0.05; seed counts per model come from a registered power rule (≥ 0.95 power for the low-side test, computed from the CPU pilot). Power rule applied (#107 at a244bced): Llama 3 seeds, DeepSeek 8 (pilot seeds 101–103, disjoint from the gate); both models pass gate 1a.1 on CPU at their counts. Decided (b) (CTO, 2026-11-04): on JUPITER the count comes from a pilot at the registered widths (128–1024) chained before the gate (`slurm/coord_chain.sh`, #107 at 9c618e78; Llama CPU chain PASS). Train 10 (task 67, `cl-train10`): #47 + #107, #49, #71 |
| #49 | 34 | module conformance on both release models | lead self-check; train 5 |
| #51 | 32 | TP Master Theorem part 2 (stacked on #35) | lead self-check; train 5 after #54 |
| #52 | 30 | Modula superset (DUAL tied, tangent steps, certificate exponents) | reviewed, fix round done (head 5ec70f85); tied lr ∝ n accepted; train 5 |
| #59 | 8 | lint part 2 (gauge, starvation, fading; per-entry liveness; identical-writes engine fix) | self-check done (head 2f3fe63e); train 5; resolve with #57: router flagged starved under `norm_topk_prob=False` |
| #57 | 27 | frontend reach 2 (torch top-k MoE, tables, T5 bias, Conv1d) | self-check done (head 9f3254af); 4 tradeoffs accepted as recommended; train 5 |
| #61 | 28 | library silent failures | train 5b |
| #62 | 41 | TP universality (iid every degree, three classes; square Haar layered; rectangular open) | self-check done (head 2f04a8f9); train 6 |
| #63 | 39 | TP almost-sure convergence (rank-free for `StableLipAt` nonlinearities; in-probability chain now a special case, −660 lines) | self-check done (head 89b955f); train 6 |
| #64 | 44 | trained L-layer pre-norm transformer under Adam (every group but W_Q/W_K at step 1; QK later steps open: `AdamNet.lr_deriv`) | self-check done (head 9195104); train 6 |
| #65 | 40 | TP moments without rank stability (transposed case reduced to one stated Prop, `ZdotMom`) | self-check done (head f0a26916); train 6; already merged train 4 + master into #51 (17 real conflicts: merge train 4's branch first so #35's head is the base): reuse it |
| #66 | 45 | joint width–depth limit: α = 1 one-step trained limit proved along joint rays (log L = O(n)) via `netDk_loo_L2`; α = ½ prefix bound for linear ResNet; T ≥ 2 open | self-check done (head 6342f965); stacked on #51; train 6 |
| #67 | 46 | finite-width TP rates: general n^-1/2 (exponent only); usable proved init widths for relu chains / residual MLPs (15, 52, 89, 127; residual 624–874); relu training rate refuted via KinksOK (n^-1/4 counterexample) | self-check done (head a9312de9); stacked on #51; train 6 |
| #68 | 47 | Adam SDE theorem: chain to the exponents closed in Lean (`adam_sde_limit_classes`; diffusion bound explicit only for large K); Adam / AdamW / AdEMAMix covered; Muon trace positive (isotropic), counterexample recorded; innovations a stated default (derivation golden: 780 header lines) | self-check done (head 8c398e6b); train 6 |
| #69 | 43 | engine soundness: x* is the lexicographic max of the executed stable set, every depth (`stage1_all`); odd or one-signed increasing activations; readout-coherence stated assumption in the engine | self-check done (head b9a3df19); based on #51; train 6 |
| #71 | 37 | route √k: experts' own changes add as √k; routed output 0 along granularity; engine an asymptotic upper bound for SGD / Adam / Muon, with finite-size shares stated (`selected-mean centering`, `row-space share`, `routed flat-update rise`); shared-input correlation in closed form | self-check done (head 8382f938); builds on #49: lands with or after it |
| #83 | 53/P4 | **unconditional nonlinear lr transfer** `tanh_one_step_lr_transfer` with the |η − η*|/1024 separation bound (standard axioms; LrTransfer claim + engine bridge test; 9 research headlines in `EXTRA_THEOREMS`) | code + statement reviews clean, doc qualifiers in 73eb623f; ready for the train after cl-rates/#67 (fast tier + `test_frontier_replicas.py` in that train) |
| #75 | 57 | long training: proofs real, value low | to be folded into #80 and closed by the moonshots lead |
| #76 | 55 | TP CLT: depth-l joint energy/statistic CLT, single-input MLPs, kernel randomness kept; shipped-GraphModel variance test with a correct pre-sampling band | **ready** (943bda2d, re-reviewed); lands in the train after train 6 (base cl-rates). Follow-up: the multi-input Gram CLT |
| #77 | 54 | block depth 2, round 3: sound; α = 1 has a Θ(1) relative gap at an explicit point; α = ½ is absolute O(L^-½) | fixed at 1371042f9 (Norm-free DepthRay lemmas split out, Norm budgets 184/190 and 122/130); lands with #81 after train 6 |
| #78 | 56 | VarDim, commensurate Master Theorem (ρ on transposes, moment feedback, Ż = d·X, SiLU universality witnesses) | re-review passed (6c1d2e26); two nits to the moonshots lead; lands after train 6 (base `cl-tp-universal`) |
| #79 | 56/P3 | VarDim real ratios: unconditional, one deterministic limit F (bridge reviewed, correct) | identification round running (`task56-identify`): witness + doc wording on #79, then F = E ψ(Z_ρ) on cl-vardim-ident |
| #81 | 54 | symmetric block-depth-2 separation (statements sound) | code review clean; the cleanups are applied at 2c7a2a4fc (`wOf_meas` dropped, `opNormLe_neg`/`flipBlk` moved, imports minimal; build 4964 jobs, 272 passed); post-train-6 train with #77 |
| #86 | 56/P3b | **real-ratio VarDim Master Theorem with the limit identified**: `netsor_master_vardim_real_lipschitz` → E ψ(Z_ρ) (exact agreement at rational ρ, continuity incl. singular covariances, tanh witness at (√2, 1), engine test at an irrational shape) | statement review clean (should-fixes in eb7d8a1c: evaluator moved into the claim); tanh lemmas deduped (full build 5066 jobs, 279 passed; the `Propagate.lean` edit is unreviewed, so the train reviews it); #78 → #79 → #86 one train after train 6 |

Running rounds (2026-11-02):
- In task 65: `tests/test_hf_transfer.py::test_provenance_is_written_checked_and_never_changes_the_protocol` fails on CUDA torch builds (it compares `2.14.1` with `2.14.1+cu130`); compare PEP 440 versions properly. Flagged by four rounds.
- Architecture probe (2026-11-04, `cl-arch-probe`: `results/arch_probe/REPORT.md`): 40 cases in 14 families, 13 trace and derive, 27 rejected loudly at trace time. Suspect rules (fused qkv, delta-rule v, tied head absorbed into the final norm gain, log-temperature, BatchNorm train with an unstated batch coupling) → task 68 (`cl-rule-suspects`). Reach work is queued after task 65 lands, because both touch `frontend.py`:
  - R1: elementwise exp / abs / sqrt / pow / cumsum / cumprod / roll; non-token layout ops (mul, layer scale, stack, zeros_like, t / matmul); fixed-index gather (GNN); F.pad on features; runtime extents `[:, :t]`;
  - R2: Python-loop scans lowered to a recurrence primitive (delta_rule / a diagonal scan for Mamba-1); module-attribute `torch_ops` recognition; nn.LSTM / GRU (crash → lowering or a clean rejection);
  - R3: growing + fixed fused outputs (MLA) and strided rope slices; Perceiver latents; token mixing (MLP-Mixer); U-ViT depth stacks; loss inside the module (int targets, label smoothing, in-batch contrastive);
  - plus the earlier gaps: runtime padding and document masks, and HF grouped_mm MoE dispatch.
- gpt-6-pro P9–P13 (2026-11-04, `origin/pro-answers`, unverified): all five refute their targets. Scalar exponents and invariants don't compose: the exact objects are the tangent law (optimizers) and joint-law summaries (architectures). The formulation-first follow-ups P14 (architectures) and P15 (optimizers) don't overlap. Engine-relevant claims to triage and formalise:
  - the exact polar factor is monotone (response PSD, PD under Gaussian noise); the sign change recorded for fixed-memory Muon belongs to the executed quintic Newton–Schulz, so a monotone orthogonaliser would make its rule derivable;
  - sign after a slow EMA needs lr ∝ K^-1;
  - γ = 1 − 1/(p+v) in the frozen-linear class;
  - η* ∝ B^((d+1)/2) below the noise scale;
  - λ_T = −log r / T, with log-parametrised decays needing no T power in their lr;
  - Laurent-polynomial exactness for polynomial programs.
- Theory loop (user-approved 2026-11-04): task 69 (`cl-fuzz`, theory fuzzer) and task 70 (`cl-absint`, the Lean composition theorem plus a per-kind obligation queue). Further pro prompts come only from the fuzzer's minimal cases and task 70's open obligations, one lemma per message.
- Task 52 follow-ups → task 66 (`cl-speed2`), dispatched 2026-11-04. (1) The rulecheck branch-coverage tests that failed in the combined fast tier: diagnosed as corpus-build timeouts (>900 s under load), not isolation; #87's once-per-session parallel corpus should fix them. Confirm on the next fast tier. (2) The remaining 5 / 15 / 5 min targets (todo P0.12: per-stage exact duals, `test_lipschitz`, tp jvp/vjp).
- `generality-audit` → PR #103: 89 candidates, 32 verified (3 wrong result, 8 overstated or silent, 21 code smell). Ranked todo section, plus 4 trivial fixes (momentum override, `-O`-stripped assert, `seq_len or 1` fallbacks, a count-only assert).
  - `ga-wrong-results` → PR #105 (`cl-ga-wrong`): GA-1 fixed (traced init read as constant, zero-mean random, or a kept tensor via an F-test; refusals where a kept init meets a growing fan-in) and GA-2 fixed (Shampoo/SOAP `rank="auto"` from use counts; measured slopes match). Derivation golden +4/~4 lines, execution golden 475 `rank='one'`→`rank='full'`. Added to train 8. GA-3 is gone with #58. Open design point P0.5 (e): Orthogonal's "auto" reads a fixed count as rank one, Shampoo's as full; **user approved 2026-11-03**: unify every `rank="auto"` (Orthogonal, Dual, Kronecker/Shampoo, SOAP) as r = min(R_base, b_in, b_out) at the base sizes, with the crossover width (~R) exposed as structured data; transfer across the crossover is refused or reported, never promised. The defaults stay "full" (decision (a)); "auto" applies only where counts are declared or traced. → task 64 (`cl-rank-auto`, stacked on `cl-gate1a1` for `Derivation.crossovers`), dispatched 2026-11-04.
  - The overstated/silent batch → task 65 (`cl-ga-silent`, with the hf_transfer PEP 440 fix), dispatched 2026-11-04. After it (GA-4..11: the eps 1e-12 default, name-skipped deviations, hand-written tolerances, two-build extent exponents, unrecorded first-step betas, ...), then a code-smell refactor (string or class dispatch, primitives reaching into others, restated step laws).
- `task55-gram` → PR #89 (`cl-clt-gram` → `cl-clt`): ready. The multi-input Gram CLT, including singular kernels for smooth tests (Stein), `conditional_lyapunov_clt` plus `netsor_clt` (history statistics, residual stacks), and #76's k = 1 stack re-derived as corollaries (statements byte-identical). Build 4981; CLT tests 26 passed; fast tier 8603 / 1 known smoke timeout. Lands with #76 after train 6. Open: goal 3 `sgd_fluctuation_expansion`, goal 4 `resampling_fluctuation_expansion`.
- `tp-reuse-shape-path` → PR #88 (`cl-tp-reuse` → `cl-vardim-ident`). Transpose reuse already worked; the real gap was integer base sizes. `Layout` now takes real growing bases, so the VarDim real test runs through `LimitModel` at (√2, 1), with a new transpose-reuse conformance test. Self-check done (d1d42c6): the engine now runs at both ρ = (√2, 1) and (1, 1); degenerate bases raise. tp tests 320 passed, fast tier 8536/0, goldens unchanged. Ready; lands with #78 → #79 → #86.
- Formalisation rounds from pro answers (lead triage; all unverified until reviewed):
  - `task53-order-one-cert` → PR #90 (`cl-lr53-o2`): ready. **`tanh_one_step_lr_transfer_order_one` proved unconditionally**, now with an O_P(n^(−1/3)) rate for every selector: target 1, window [1, 5] containing 1/K, unique η* ∈ (3, 5), η* − 1/K > 3/2. Certificate build 446 → 133 s parallel (90 chunks, max 0.67 s); every interval op is proved sound. Fast tier 8612/0. Open: n^(−1/2), the §7 y-family (~+70% certificate).
  - T ≥ 2 order-one → PR #97 (`cl-lr53-t2` → `cl-lr53-o2`, bfb9b6e2): ready. **`tanh_lr_transfer_order_one_every_horizon`**: η* persists at every T, set transfer, S_T ≠ {1/K}. Three slabs on [1/4, 1] give S₁ = {η*} on the wide window, and #90's one-step results now hold on [1/4, 5]. Fast tier 8618/0. Open: the T = 2 zero set (P5d), whether 1/K ∈ S_T, the n^(−1/2) rate. Lands with #90 and #93.
  - `p8-adam-uniform` → PR #94 (`cl-adam-uniform`, 4e8d464): ready apart from a stale formalization map, which its train regenerates. Constants tightened (log₂ η₀ −17004 → −5313); gaps G1–G3 for a practical version are in docs/research/uniform_in_time.md §9; a script and test reproduce every magnitude. Fast tier 9925/0.
  - `p6-sp-no-transfer` → PR #93 (`cl-lr53-sp`): ready. `sp_tanh_min_argmin_rate` (constant D_1 cut from 10²² to 3.2·10⁵, nontrivial from n ≈ 1.3·10⁶; D_T grows like T²·4^T) plus the weak-form `sp_tanh_no_uniform_transfer`. The stronger form needs a uniform lower bound on a non-Gaussian Ŝ tail (in todo). Fast tier 8617 / 1 known smoke timeout. Goes to the train after train 7 with #90.
  - `p5-argmin-set` → PR #92 (`cl-lr53-set`, 5430b84): ready. Argmin-set transfer at every T; non-collapse at every horizon (slope t·y·K, prefix consistency `tState_eq_sgdRun`; the explicit radius is vacuous in practice); one-step optimum within [1/(K+40|y|), 1/(K−60|y|)]. Fast tier 8599/0. Lands with #83 after cl-rates/#67.
  - `p7-vardim-deg1` → PR #95 (`cl-vardim-pl1`, 856d6ee): ready. Degree-1 pseudo-Lipschitz tests, plus moment feedback covering RMSNorm/LayerNorm (ε > 0), the mean square and (1+μ)u, all proved in Lean (`netsor_plus_master_vardim_real_pl`); controls ≥ 5 tolerances. Fast tier in halves 8537 / 1 known smoke timeout. Open: the uniform q ≥ 4 moment bound, which is p7c round C.
  - p5b and p7b are triaged; neither is formalised now. p5b holds until o2 and set land; then comes a small `tanh_two_step_order_one_set` brief (η₁* in the T = 2 argmin set on [1, 5]). p7b's polynomial-moment theorem is later. The no-moments obstruction is in docs/research/vardim_real_ratios.md. Next pro prompt: P7c_conditional_mean.
- p7c is sound (lead triage plus an independent attack); formalisation in four rounds:
  - A → PR #98 (`cl-vardim-poincare`, 3e05d4ca): ready. Mathlib-level Gaussian Poincaré (any finite-dimensional inner product space, `LipschitzWith`, `variance`), even moments, and the restricted-event bound via McShane. B → PR #96 (`cl-vardim-swap`, 50228d7): ready. C → PR #101 (`claude/vardim-plmom-moments-1vfp0o` → `cl-vardim-ident`): **`uniform_moments_pl` proved**, width-uniform moments of every order for pseudo-Lipschitz programs on the shipped evaluator. Covers products, reuse and transposes, with a SwiGLU-type witness (proved non-Lipschitz). No scalar or moment feedback yet. Self-check done: `PLProgram` reuses `Limits.PseudoLipschitz`, and the SwiGLU witness is proved outside every Lipschitz class. Moment feedback isn't modest (the missing pieces are in todo). Ready. D → PR #102 (`claude/vardim-pl-master-round-d-l3wn3w` → `cl-vardim-ident`): **`netsor_master_vardim_real_pl` proved.** Real-ratio CvP to E ψ(Z_ρ) for pseudo-Lipschitz programs of any degree, with Wᵀ reuse and pseudo-Lipschitz tests; SwiGLU and GEGLU witnesses; engine test via `GaussianMatrix` (wrong ratios rejected by 12–95 tolerances). Self-check done (b5a05644): the engine test now goes through the shipped `LimitModel` shape path (#88 merged in); Lʳ convergence for natural r is proved and in the headline; cross-area duplicates merged (`Limits/Clip.lean`, `silu_lipschitz`). Fast tier 8592 / 3 known. Ready. The VarDim chain #95, #96, #98, #101, #102 (+#88) goes in one train.
  - E (NETSOR⊤+ by freezing) is later.
- `hyper-residual-soundness` → PR #91 (`cl-hyperres`, cfacd5b0): ready. Depth-tied `hyper_residual` rejected at L^-1/2 (`HYPER_DEPTH_SUM_COHERENT`, now proved on the executed `Ops.hyperUpdate`). The self-check also found `depth_read` under-reading on tied stacks, fixed via `DEPTHMIX_CONVEX_BOUND`; coefficients unchanged. Derivation golden and the Linux execution dump are identical to master. Fast tier 9949 / 1 stale-map; `attributes_core` (63 min) not run, so the train runs it. Whichever of #59 and #91 lands second drops #59's note.
- `frontend-query-count` → PR #99 (17c483b47): ready. `pair_counts` plus `keeps_support`: masks are traced through scale/reshape, and ops that break support raise, which fixes a silently dropped window. Contractions take the union of their readers' counts. Top-k reads the router's `BALANCED_EXPOSURE`. 103 → 0 overstated regime statements. Derivation golden identical; execution golden +75 ` queries=` lines (listed in the PR). Fast tier 9997 / 1 stale-map.
- Moonshots lead, 53 order-one (y = 1): stage 1 on `cl-lr53-o1` (bda96c41, reviewed). `order_one_window_root_selector` holds conditional on `OrderOneWindow` (a wide window containing 1/K), with `hasDerivAt_F_zero : HasDerivAt F K 0`. The certificate is proved in #90.

Merged: #120 (943aa3263, 2026-11-06; DeepSeek stream rows undetermined, the CYCLE_RATE convention labelled, the copy-deviation cap unsettles). #119 (df8a77005, 2026-11-06; SCG paper comparison, slow Muon / Dual β1 fix). #118 (dc1f1e318, 2026-11-06; 49 AbsInt obligations on executed Ops). #116 (2026-11-05; task 71: m4 / gmix law facts and sources in the AbsInt certificate; 10 of 13 Lean obligations and 35 of 94 queue entries local, each other entry names its missing fact; sources checked against the engine lineage by a differential test; position independence needs per-position lineage (design in todo); Windows golden unchanged). #112 (e3ff33d53, 2026-11-05; task 70: AbsInt composition theorem at init and t steps over the generated rule model, 13 Lean obligations all proved, 92 open in prose (`tools/absint_queue.py`, exponents rendered from rule claims), the aligned δx0ᵀ step two-sided at bounded kurtosis; independent + statement review; Windows golden unchanged; next piece: a law / independence component in the certificate). Train 8 as #109 (2789472d9, 2026-11-04; #74, #82, #91, #99, #84, #70, #103, #105, #40, #41; Windows golden exactly the predicted 977 lines: 75 queries / 427 polar / 475 rank; self-check: router test derived, particle-noise detector power 10/60 → 56/60 at level 6/120; HDiT JUPITER bundle `experiments/hdit_jupiter/` is now on master for the user). #104 (2105dbe25, 2026-11-04; `tanh_two_step_order_one_displacement` unconditional, so 1/K ∉ S₂ and ρ ∈ (7/5, 7/4) with ρ − 1/K > 3/25; its certificate is in the `TwoStepCert` library; Windows golden unchanged; open: f₂ < 1 on [1/4, 7/5]). Train 9 as #108 (fc13c328e, 2026-11-04; nine Lean moonshot PRs incl. order-one lr transfer #90, every horizon #97, SP rate #93, Adam all-time #94, the pseudo-Lipschitz VarDim chain #95/#96/#98/#101/#102; Windows golden unchanged). Train 7 as #106 (2026-11-03; ten moonshot PRs: the CLT stack, block depth 2, the real-ratio VarDim chain, one-step lr transfer; execution golden unchanged on Windows; a Hayou thm:std-noHP contradiction recorded, which depends on reading the footnote as giving SP the same η on W₀ and V). Task 52 as #87 (ae0be8c93, 2026-11-03; three independent reviews; Windows golden unchanged; full suite about 1:02 → 0:46, PR tier 16 → 13 min; Lean cache branches; attention-mask test recalibrated with new open W_v parts; the 5 / 15 / 5 min targets are still open in todo P0.12). The lr-free removal #58 (300de25e7, 2026-11-03; Windows golden: exactly the predicted 304 `sf=False` drops plus 27 + 130 deleted lines; no lr-free mention left outside docs/cloud_leads/, which leaves the public release). Train 5b as #100 (a8561cde2, 2026-11-03; Windows golden: exactly the predicted 150 changed + 3 inserted lines; #52, #53, #57, #59, #61 closed). Train 6 as #85 (56f49cd10, 2026-11-02; Windows golden: 1897 lines in the 4 predicted blocks, rounding from #62's init draw amplified only in post-training sums and divergent runs; #51 and #62–#69 closed). The speed bundle as #72 (8fa65942b, 2026-11-02; byte-identical output). Train 5a as #73 (769a9c263, 2026-11-02; Windows golden: 62 rms last-digit lines within the predicted 78). Superseded and closed: #37, #44, #48, #50, #55 and #56 (in #73); #46 and #60 (in #72); #35, #39, #42 and #45 (in #54); #16, #34, #36 and #38 (in #43); #23–#26 and #28–#32 (in #33).

## Merge queue and roadmap (2026-11-05; read this first after a compaction)

**Train 10 merged as #117 (ddcc8e8fe, 2026-11-06; Windows golden unchanged; Llama passes the gate 1a.1 CPU check; DeepSeek is not release-ready: four undetermined stream rows → task 75, and 273 conformance clusters → task 38).** The five PRs below go in as train 11 (task 74, `cl-train11`), one integration and one verification. After it merges, pool_done each PR lead. **Merge queue, in train 11's order:** Each lead is standing by. Tell it "train 10 is in": it merges master, reruns and pastes raw lines. Then run the Windows execution-golden test in a D: worktree, squash-merge, and pool_done.
1. #111 (task 64, fc50596d, `cl-rank-auto` on `cl-gate1a1`): one rank="auto" rule; re-reviewed clean.
2. #110 (task 68, ee9c6f78, `cl-rule-suspects`): suspect rules, solver fallback fix, order and symmetry handling. Three re-reviews; the last closed every must-fix. Moves the q/k norm midpoints in the derivation golden.
3. #113 (task 65, c968b233, `cl-ga-silent`): the calibrated gate, the third build, the robust and full-mean gates, the Adam-mini fix. Resolve `coord.py` / PROTOCOL / `validate.py` with train 10's gate 1a.1 semantics.
4. #115 (task 66, c593d19d, `cl-speed2`): suite speed and memory; renames `damping.py` → `step_damping.py` and `parameterize.py` → `parameterization.py`. Merge last; it fixes the new imports.
5. #114 (task 69, 0c24dbbf, `cl-fuzz`, ad253ae): approved. Only `results/fuzz/REPORT.md` is committed; A13 is rescoped as a missing precondition (minimal case tokens → W_gate → sigmoid → mix(·, v) → W_out; SGD only). C1 and C2 are new unclassified candidates for the bug-fix task.
Task 75 → #120 (e7d2a043, `cl-stream-coeff`): DeepSeek's stream rows get a two-term law whose coefficient is a stated `CYCLE_RATE` convention, since the theory leaves the loop's O(1) constant open. The CPU pilot gives 7 seeds, and every Engine / μP 1a.1 row passes (module conformance excluded: task 38). Outcome (2026-11-06): not invariant (best-fit power 0.41 to 8.4, unbounded when the claim-free path dominates), so the four rows are undetermined and DeepSeek has no 1a.1 verdict. #120 (d3f4dfd26) approved after review and a re-review; merges after train 11. Decision (CTO): option (a), a general follow-up task: fit the weighted mix of derived path terms directly, for every tied row, not only DeepSeek's (todo 27's wider problem), with the extra widths (to 2048) registered in PROTOCOL before any stage. Queued after the merge wave, together with moving gate 1a.1 module conformance to the calibrated gate with a power-ruled seed count (decided 2026-11-06). Self-check sent; then review. #119 (task 73) is approved and merges after train 11 (keep #115's registry fix). #118 (task 72) is fixing its review must-fixes: the statement table, and attend / pool / depth_read Ops plus differentials or model-level marking.
**Train 11 merged as #121 (c263ec50e, 2026-11-06; Windows golden: exactly the predicted label line 9160; far-seed trimming and the full-mean tier removed as dead).** Now: #118 (Lean AbsInt obligations, approved), #119 (SCG paper plus slow Muon / Dual β1 fix, approved; keep #115's registry fix) and #120 (cycle analysis, rows undetermined, approved). Each lead merges master and reruns. Merge in that order, with the Windows golden test before each.
Running: task 72 (407f89ad, `cl-absint-obl`), proving the 35 local AbsInt obligations.

**Merge wave done (2026-11-06: trains 10 and 11, #118–#120). Task 76 (docs cleanup) is running. Tasks 77–81 are dispatched alongside it, with their todo edits held in their PR bodies until 76 lands. Still queued, because they edit frontend / primitives broadly: R2, R3, masks + MoE dispatch, per-position lineage, engine speed.** **Queued tasks, to dispatch as the merge wave lands (all agreed; no need to ask):**
- **Docs cleanup (first, right after train 11 merges; user 2026-11-05: "too messy").** `docs/todo.md` is 1638 lines.
  - Rewrite it as a short prioritised list: drop or move what is done, merge duplicates, and keep one line of "why" per item, with detail pointed into findings / research.
  - Fold this roadmap into it, so todo is the single source and state.md only tracks orchestration.
  - Prune this file's stale sections: train 5 leftovers, "Not yet landed", the 2026-10-30 header.
  - Run it once no PR is open against todo, i.e. after the merge wave, so it doesn't conflict with every branch.
- **Fuzzer bug fixes** (from `results/fuzz/REPORT.md` on #114). Each has a minimal case:
  - A2: a learned position table's gradient goes as seq^-1;
  - A6: a zero-gradient gain before a norm still gets an lr;
  - A12: a dead branch ending in a norm raises KeyError;
  - A13: SGD parameters whose init-scale gradient is below the training-scale gradient their lr is sized from; the training reading is missing from `Rule.assumes` (`vocabulary.py:93`, `mix.py:119`, `solve.py:254` / `:1776`, `calculus.py:2145`); plus C1 / C2 from its shrink;
  - the slow-memory K^0 case;
  - the positivity-classification refusals (hardswish / relu6 / hardsigmoid before a norm, delta-rule variants, zero-init shortconv);
  - the B^((d+1)/2) one-step case;
  - the HyperP full-rank and MoE all-experts-get-tokens preconditions;
  - an active clip on SGD.
- **Reach**: the gap list from the 2026-11-04 review plus the architecture probe. After #113 and #115 land, because of frontend.py. Status per gap:
  - **Data masks** (runtime padding, packed per-document masks): the largest practical gap. Needs a visible-count law from the data, stated as an input, not fitted. Not started.
  - **MoE as libraries write it:** HF grouped_mm dispatch, DeepSeek-style per-expert routing biases, capacity limits, expert weights stored as one (members, in, out) tensor. Not started.
  - **Norms over batch / group axes:** #110 settles BatchNorm's width exponents and states its batch / duration rules as leading order in B. Still open: BatchNorm's init prediction, first-step constants, TP limit and unit-scaling constants, and all of these for GroupNorm.
  - **R1, ops and layouts:** exp / abs / sqrt / pow / cumsum / cumprod / roll; non-token layout ops (mul, layer scale, stack, zeros_like, t / matmul); fixed-index gather (GNN); F.pad on features; runtime extents `[:, :t]`. Unblocks Swin, ConvNeXt layer scale, CLIP, GNNs.
  - **R2, recurrences:** Python-loop scans lowered to a scan primitive (cumsum of log-gates → exp → kernel contraction, per p12's compositional framing); module-attribute `torch_ops`; nn.LSTM / GRU (crash → lowering or a clean refusal). Unblocks Mamba, RWKV, GLA, DeltaNet loops, LSTM / GRU.
  - **R3:** growing + fixed fused outputs (MLA) and strided rope slices; Perceiver latents; token mixing (MLP-Mixer); U-ViT depth stacks; loss inside the module (int targets, label smoothing, in-batch contrastive); randomness in forward (`randn_like` as a named draw: VAEs).
  - **Smaller:** SD3 MMDiT's feature reshape after conv-and-flatten positions; train-mode LayerDrop (a random branch); reshapes that merge or split parameter axes.
  - **Done or pending merge:** the probe itself (`cl-arch-probe`, 14 families, 40 cases); the suspect rules (#110); finite-width crossovers for rank (#111); the composition theorem and certificate (#112 and #116 merged, task 72 running); the theory fuzzer (#114).
- **Optimizer-calculus upgrade from p9 / p15** (`origin/pro-answers`), with the fuzzer's optimizer side as the check:
  - per-state-variable grades instead of `output_homogeneity`;
  - the accumulated-covariance exponent α, so the lr exponent is r = (1+α)/2 − u (K^-1 for sign after a slow EMA, measured −1.00);
  - β-clock transfer β_K' = β_K^((K/K')^a), with the memory class from the gap order;
  - fixed-β averaging certificates (Poisson / contraction, rates K^-1/2 and K^-1/3), which would derive the fixed-memory Muon / Lion rules the engine refuses today;
  - a monotone orthogonaliser (exact polar or a monotone NS polynomial): Muon's response is PD there, while the shipped quintic NS isn't monotone;
  - typed claims (exact / bounded / conditional / UNKNOWN).
- **The TP limit as the reference.** Cross-check every local exponent rule against the `tp/` limit program on the fuzzer's graphs. Where they disagree, the program wins and the rule gets a precondition. Nondegeneracy goes to certified quadrature.
- **Engine speed** (#115's todo P0.12): compile rule trees to closures (~300–400 s), reuse one HiGHS model across the case split (~300–500 s), cut the re-sweeps.
- **Per-position lineage** (design in todo from #116): needed for position independence and about 40 lineage rules.
- **The batch / training-length critical path:**
  - explain γ (0.36 measured vs ½; p10's γ = 1 − 1/(p+v) is a candidate);
  - a moving-parameter weak limit for concrete chains (p9 / p15's local-to-global lemma needs derived defects);
  - the critical batch from the per-state invariants (p11).
- **gpt-6-pro:** only from the fuzzer's Q1 / Q2 and task 72's remaining open obligations. One lemma per message, partitioned and dependency-ordered, with prior results as givens (memory: gpt-pro-no-overlap).

## Not yet landed
- **Moonshots (tasks 53–57, gpt-6-pro P1–P3):** owned by the local moonshots lead (task 60, an Agent subagent of the CTO session). Forward pasted astra / pro results to it; it opens draft PRs and reports when one is ready for a train.
  Train placement (lead's proposal, accepted):
  - #79 lands with #78; #78's two nits are on #79's branch (fd23e3b2).
  - #83 lands after `cl-rates` / #67 (train 6).
  - #77 and `cl-bd2-sym` land after train 6.
  - `cl-vardim-ident` follows #79.

  Session 1 finished on 2026-11-02. Resume the lead (SendMessage to its agent) with each cloud result: #77 round 4, the #79 bridge and #83.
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
  Train 6 (Lean TP: #51 #62–#69): task 59, launched 2026-11-01. Train 5b (task 51) resumed 2026-11-02 06:32 on bulbasaur after its weekly reset; it merges master (#73 + #72) first.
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
- Engine soundness gap (#59): a depth-tied `hyper_residual` accepts unstable stacks (fixed in #91, ready).

## Pending user decisions (don't act on them)
- **License,** before any PyPI release or public push.
- **"Beat Modula" release-protocol arms** (not approved): a Modula arm, a one-tune every-axis grid, AdamW at zero
  overhead, the MoE exposure test, an HF drop-in demo, fine-tuning/LoRA, and a public verification table.
- **JUPITER Stage 1a / 1b:** the user submits them from `experiments/release/`.

## Follow-ups from train 5a (#73)
- **Frontend query count (PR #99):** the frontend should record a query count and each key mask's transposed visible count, so the two attention regimes now always stated stop being overstated on fixed-sequence zoo transformers.
- **The ρ = 1 sink xfail:** `attend_out` averages per-pair cosines where consumers read a covariance ratio. Switch it in a train that regenerates the Windows golden.
