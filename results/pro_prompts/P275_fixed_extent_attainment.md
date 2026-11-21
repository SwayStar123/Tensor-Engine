# P275 — General fixed-extent attainment: width-uniform lower bounds for fixed-size reads of fresh projections, per-primitive witnesses and STRUCTURAL gates

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters
`attained divisors` (rank 27) is stated wherever a rule divides by a forward scale whose claimed upper bound is not known to be attained. It is defined at `tensor_engine/assumptions.py:383-389`, decided at `solve.py:934-971` and attached at `:4965-4967`.
- **Release:** GDN ×2 and KDA ×2 (divisors `delta_rule`, `delta_rule_1`, `delta_rule_2`; `results/pro_answers/P157-gdn-engine.txt:68`, `P157-kda-engine.txt:71`); DeepSeek-V4.1 ×2 (13 divisors: `dec.stream`, `flatten_1..5`, `hyper_residual{,_2}`, `mix_{2,3,4,6,7}`; `P156-engine-9ca8e43e5.txt:175`).
- **Goldens:** 10 sections (`attn_norm_unit` 5, `pretrained_ngpt` 5). In total, 2 884 name–coefficient reads (verify/P235.md item 13).
- **What is routed.** P232 item 3 and P235 item 4 route *one* claim, the delta rule's fixed-extent forward lower bound, as a `positivity.STRUCTURAL`-gated `lower:` entry.
- **What is not.** The general mechanism behind it would let *every* fixed-extent primitive's `upper_only` forward entry become attained by structure. Here "fixed-extent" means each summed extent is Θ(1) and the inputs are fresh Gaussian projections of renormalised tensors.

Target: **one theorem, stated and proved: E‖out‖² ≥ c > 0 uniformly in width for any primitive whose read is a fixed-size continuous map of fresh Gaussian projections of renormalised inputs, given a support-point witness valid for every Gram C in K_a = {C ⪰ 0, a ≤ C_tt ≤ 1}; the witness for each of delta_rule, attend at fixed T, shortconv and a fixed-rank bottleneck; the exact `STRUCTURAL` predicates that certify the hypotheses from the graph; and a Lean statement built on `deltaRuleScan_eq_state`.**

Out of scope:
- P232 item 3 and P235 item 4: the delta-rule claim and its gated entry, being implemented. Its mathematics is given below; ask only for its place as an instance and for its Lean statement.
- P232 items 1-2 (the float64 witness; `symmetric activation input`).
- P235 items 1-3 and 5.
- The names 2, 3, 5, 10 and 58 (they stay stated per P232).
- Neighbouring scopes: P263 (GDN/KDA analyticity at fixed ε), P272 (capture), P262/P268/P270 (mHC and Sinkhorn constants). For V4.1's mixes, check only the hypotheses of this theorem, not those constants.

## Givens (refereed; take as given; do not re-derive)
- **The fixed-size hybrid theorem** (`results/pro_answers/P232-astra.txt` §3, verify/P232.md claim 12, CORRECT): 0 < c1 ≤ E o_tj² ≤ c2 uniformly in width. Its proof:
  1. C_rs = z_r·z_s/n, with C_tt ≥ a on an event of width-independent probability. This follows from the embedding's 2nd and 4th moments and from sign-symmetric residual writes (one of x ± y has norm ≥ ‖x‖).
  2. Rows are represented as c C^{1/2} g, with g standard Gaussian of fixed dimension. The witness is g* = C^{1/2}e_t/√C_tt.
  3. The delta-rule witness: β = ½, q and k on one coordinate line, with SiLU preserving sign, so S ≥ 0.
  4. A Lipschitz cube with 2/ε and small-ball mass [2δ e^{-(B+1)²/2}/√(2π)]^M. The constants are astronomically small, so the result is qualitative only.

  Numerically, E o² ∈ [3e-4, 1.7e-2] at n = 128…1024, flat in width (`scratchpad/ref6/P232/probe_scan.py`).
- **Kinds of division** (P232 §3): E D² ≥ c s² does not control 1/D (D = |N(0,1)|). A pathwise floor (RMSNorm with ε = 1e-6) gives E D⁻² = Θ(1). `INTEGRABLE_READ` (`primitives/delta_rule.py:142`) is a separate premise.
- **Row-0 bound** (verify/P235.md item 12): E(q·k)² = tr M² ≥ (tr M)²/dk, E β² ≥ ¼, E SiLU(Y)² ≥ E Y²/4, then 1/T.
  - Acceptance on the executed mixer at head_dim 64: ms(o_0) = 9.6e-5 at W 256 and 1.01e-4 at W 1024, above the bound 8.14e-5.
  - Control: q and k on disjoint channels give o_0 ≡ 0.
  - Probes: `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref6/P235/`.
- **Negative controls** (P232 item 3): a growing memory keeps the name; a zero-init or pretrained q keeps it; orthogonal q and k give exactly 0.
- **`attend_noise_lower`** (`claims/positivity.py:391-403`) is attained only *conditional on* gradient independence, with values uncorrelated across positions. Under fresh projections, the values are correlated through C.

## Code to tie to
- **Divisor check:** `solve.py:934-971`, `:4965`.
- **Attainment table** (`claims/positivity.py`):
  - `:657-665` `STRUCTURAL`;
  - `:694-721`, the key contract of the `ATTAINS` table (`:751`);
  - `:821-832`, the attend forward entries (`COMMON_PART`, `_SCORE_MEAN`, `:740-749`).
- **Recurrence entries** (`claims/recurrence.py`):
  - delta_rule forward `:732`, `:769-774` (`upper_only` `_CONTRACTED` / `_SCORES` / `_COHERENT_KEYS`, defined at `:628-635`);
  - shortconv forward `:801-803` (random taps `exact`; zero-init `upper_only`).
- **Structural reads** (`claims/attainment.py`): `:150-161` `gated`; `:163-232` `InitStructure`, with `fresh` `:194`, `nonzero` `:198`, `flip_sources` `:204`, `renormalised` `:211` and `met` `:228`.
- **Primitives:** `primitives/{delta_rule.py:202-209 (FORWARD), attend.py, shortconv.py, softmax.py, linear.py}`.
- **Models:** the KDA fixed-rank decay bottleneck (`experiments/models/llama.py:63`, `results/blind/pipeline/models/hybrid.py:101`); the `attention_block` default with seq growing (`model_zoo/models.py:188`).
- **Lean:**
  - `Proofs/Recurrence/Step.lean:19` `deltaRuleScan_eq_state`, `:39` `deltaRuleState_succ_fin`;
  - `OpsReal/Recurrence.lean:10` `deltaRuleStep_apply`;
  - `Ops/Recurrence.lean:20` `deltaRuleScan`, `Ops/ShortConv.lean:14` `shortConv`, `Ops.lean:103-117` `causalSoftmaxRow` / `attend`;
  - `Proofs/AttentionLimit/Softmax.lean:88` `softmaxRow_lip`;
  - `Proofs/Positivity.lean:131` `fresh_weight_conditioning_sum_identity_holds`;
  - `Proofs/ActLower/Gaussian.lean`.

## Targets
1. **The general theorem.** Let Z be the T×n renormalised inputs, with C = ZZᵀ/n. Draw m fresh independent rows w_i ~ N(0, c²/n I), and let ξ be independent fixed-size randomness (taps, gates). Let out = F(Zw_1, …, Zw_m, ξ), with F continuous of polynomial growth.
   a. Prove that φ(C) = E[F² | Z] is continuous on K_a, and that min_{K_a} φ > 0 iff F(C^{1/2}·) is not a.e. zero for every C ∈ K_a, including rank-one C.
   b. Then E‖out‖² ≥ P(C ∈ K_a) · min φ.
   c. Make explicit the hypotheses needed for several input tensors (a joint Gram), for shared versus distinct projections, for a pathwise ε floor, and for C_tt ≥ a holding only on an event.
   d. If the theorem is false as stated, give the counterexample and the strongest true form. Where possible, give a constant better than the small-ball cube (e.g. a Gram-uniform quadrature).
2. **Witnesses, uniformly over K_a.**
   - **delta_rule.** Give it as an instance; the P232 witness is given.
   - **attend at fixed T.** Causal softmax of fresh q and k, with fresh v. Note that p fixed and p ⊥ range(C)'s mean can give 0 (e.g. C = [[1, −1], [−1, 1]] with uniform p). Does the joint q / k / v latent always rescue it? Cover QK-norm and no QK-norm.
   - **shortconv.**
   - **A fixed-rank bottleneck** (KDA decay).

   For each, say which existing `upper_only` forward entries become `lower:`, and which stay. For any C ∈ K_a where the witness fails, give that C and the structural predicate that excludes it.
3. **`STRUCTURAL` predicates.** Give the exact graph predicates that certify the hypotheses: every summed extent is fixed along every scaling axis; producers are fresh Gaussian projections (`InitStructure.fresh`, not tied, not pretrained, a Gaussian init law); inputs are renormalised (`renormalised`); a pathwise floor on the divisor. Write each as a per-primitive gate (a recognizer of a model's expression is rejected by P232). Give the composition rule when the read passes through several ops, e.g. attend ← softmax ← contract ← linear.
4. **Engine outcome.**
   - Predicted from `derive_for` (no hand-written counts): GDN/KDA drop rank 27 in 4 sections, consistent with P232 / P235.
   - Check V4.1's 13 divisors against the hypotheses, and say which, if any, move.
   - Goldens: 0 expected (`attn_norm_unit` has growing seq; `pretrained_ngpt` is frozen).
   - Name any new `Stated` (e.g. a Gaussian-init premise for non-Gaussian `InitLaw`s).
5. **Executed test** through `GraphModel` / the shipped `torch_ops`, at widths 128…1024. It must show E‖out‖² width-flat and above the theorem's c for attend at fixed T and for shortconv, and reproduce P235's 8.14e-5 floor on delta_rule. Negative controls that must fire: a growing seq, a zero-init q, orthogonal q/k, and a C at a witness failure.
6. **Lean.**
   - The general theorem: continuity and compactness over K_a, with the Gaussian pushforward C^{1/2}g.
   - The delta-rule witness on `Ops.deltaRuleScan` via `deltaRuleScan_eq_state` / `deltaRuleState_succ_fin` / `deltaRuleStep_apply`: for erase, β = ½, q_s and k_s on one coordinate line with sign(k_s)·v_sj ≥ 0 and decay in [0, 1], S_{s,1j} ≥ 0 and o_tj ≥ β|k_t,1 v_tj|.
   - The attend instance on `Ops.attend`.
   - Name the Mathlib lemmas (compactness, `ContinuousOn` of the matrix square root, dominated convergence).

If the mathematics leads beyond these targets (a more general theorem, a sharper constant, a different engine reading), go there and say what it changes.
