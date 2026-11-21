# P262 — mHC coefficient projection under Balanced: the pre / post / res slice gradient constants and the depth at which τ zeroes the read

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters
DeepSeek-V4.1's four `hc.fn.weight` (`Linear(4d, 24)`: pre rows 0-3, post 4-7, res 8-23) run the shipped `Balanced(tau=1e-3, iterations=11, side="in")` and are NotDerived: "one balanced step over slices of unequal gradients (getitem_2 L^-2, getitem_3 L^-1, getitem_4 L^-1)" (`results/pro_answers/P156-engine-9ca8e43e5.txt:7, 92, 176`; message `tensor_engine/parts.py:172-174`). P214 (refereed): a pre row takes exactly no step once its filtered row RMS is ≤ τ × the mean, past r* = (24/τ − 4)/20 = 1199.8 for block-constant rows. That is a **ratio**: L* = 1199.8·a/b needs the underived constants of the row RMS a·L^-2 (pre), b·L^-1 (post, res). Heuristic (drafter's estimate, unverified): if the pre cotangent reads only the streams' disagreement, it carries an extra α_post·σ'·(write-logit spread) ~ 10^-2·n^-1/2, so a/b ≲ 10^-3 and the cut falls inside the base model; if L^-2 is an artefact of the engine's copy reading, the refusal's reason is wrong. Counts (P214): V4.1 4 NotDerived; Llama / GDN / KDA / Kimi K3 0 (no mHC); derivation and execution goldens 0.
Target: **derive the executed row-RMS constants of V4.1's `fn` pre, post and res slice gradients at init and after s steps, as closed forms or quadratures in (n, L, sublayer position, α, K, η) over the declared input law; decide whether the pre slice's L^-2 (and its width part) is architectural or an engine reading; and give the crossover surface L*(n) where Balanced τ = 1e-3 zeroes the pre read, including how the gates' own updates move it.**

Out of scope: P214's verdicts and items (FORCED at τ > 0; THRESHOLD / EQUAL / None on PR #334 `origin/cl-v41-mhc-sinkhorn` `update_norms.py:341-344`, `parts.py:358`; MOMENTUM_NONCANCELLATION); P270 (Sinkhorn Jacobian radius: state it as a premise if your res constant needs it beyond uniform logits); P268 (plain HC); the P165 / P168 ε rules (`hyper_residual.py:295-296`).

## Givens (refereed; take as given)
- `verify/P214.md` (whole): RMS(U_B)² = |B∩S|/|B| for every odd K (side "in", exact to 1e-6); r* = (m/τ − m_pre)/m_heavy (survives 1199.79, zeroed 1199.81); pre surely survives for r < 1199.8, surely dropped for r ≥ 23999/3; Gaussian rows: RMS 0.866 at r = 1180; the cut reads the Nesterov-EMA-filtered gradient (`update_norms.py:420`), a cancelling step-2 gradient zeroes pre at r = 100; a zero-step slice still decays by −lr·wd·W_B (`torch_optim.py:246`). Probes: `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref6/P214/probe.py` → `probe.out`.
- `P214-astra.txt:56-60` (heterogeneous constants). Pre row i passes iff L < (24a_i/τ − A)/D, with A = Σa_i and D = Σb_j over the 20 heavy rows. Heavy row j passes iff 24b_j > τ(D + A/L).
- `verify/P168.md` rows 10, 13, Target 2 (res slice): J₀ = λI on D at uniform logits, λ = u_{2K−1}/(m u₀); J₀ preserves the isotypic subspaces (const, row, col, D); law (7) Var H_jk = σ_D²σ_C²(1−1/m)² n⁻³; d³E[T4²] ≈ 0.95-1.71e-5 at d = 32..1024, init logit range ω median 0.95 → 0.18 (`ref6/P168/t4.log`); the copy-constant part passes only with factor η (`claims/streammix.py:150-158`).
- Do not re-derive any of these.

## Code
- `experiments/models/deepseek.py:60-77`: mixes = fn(rms_norm(vec X)), pre = σ(α_pre·mixes + base_pre) + 1e-6, post = 2σ(·), res = α_res·mixes + base_res → `sinkhorn`. α = 0.01, base 0.
- `deepseek.py:259-268` (X' = hyper_residual(X, comb, post, body(RMSNorm(mix(pre, X))))), `:350-376` (embedding copied into 4 streams; the decoder continues the encoder's streams); `torch_ops.py:61-68` (iters 20, eps 1e-6); `update_norms.py:403-420`.
- The engine's reading: `primitives/mix.py:333-356` (a SCALE-invariant read gives the weights only the source-centred part, zero for exact copies), `norm.py:186-200`, `hyper_residual.py:33-40` (STREAM_CONSENSUS), `sinkhorn.py:37-40` (UNIFORM_INIT_MIXING).
- Rendered rows `P156-engine-9ca8e43e5.txt:92-98, 181`: fn init n^-1, lr n^-1, wd n; Adam ε alpha_pre L^-2 n^-3/2, base_pre L^-2 n^-1, alpha_post L^-1 n^-1, base_post L^-1 n^-1/2, alpha_res L^-1 n^-1, base_res L^-1 n^-1/2; AdamW fn ε L^-2 n^-1.
- The comment over both mHC replicas, `tests/frontier_replicas_shared.py:208`, lists the slices as (L^-2, L^-1, 1); `docs/findings_log.md:2720-2732`. Gate instruments: `experiments/frontier_mhc_depth.py:150-154`.

## Targets
1. **Mechanism and exponents.**
   - Prove or refute: on exact copies, ∂/∂pre_j of RMSNorm((Σpre)m) = 0, up to rms_norm's eps. So the pre cotangent reads only the deviation X_j − X̄.
   - Derive that deviation after ℓ sublayers from the writes' spread 2(σ(α_post mixes_k) − mean)·branch and from the Sinkhorn column defect.
   - Give the exponent in (n, L) of each factor (branch-input cotangent, deviation, α, mixes spread). Decide whether L^-2 and the width part are architectural (true of the executed forward), an engine artefact, or an init reading that training removes.
   - Reconcile two discrepancies: the slice message prints L only, while base_pre and base_post differ by L^-1 n^-1/2 (`P156:94, :96`); and that comment's res order 1 against V4.1's message L^-1.
2. **Constants.**
   - Give the step-1 filtered row RMS of each slice, a_ℓ (pre) and b_ℓ^post, b_ℓ^res (heavy), per sublayer position ℓ, in closed form or as low-dimensional quadratures over the declared Gaussian law. Use fn std n^-1, σ'(0) = 1/4, the 1e-6 offset and λ (given). Give error terms in α and n^-1/2.
   - Say whether the first sublayer's pre slice is exactly zero at step 1 (GRADIENT_FREE_SLICE, `parts.py:99`). Say whether the res rows can themselves fall under the cut.
3. **Crossover.**
   - Insert the constants into the heterogeneous formula: L*(n, ℓ) per pre row, plus the sure-survive / sure-drop band.
   - Give the first V4.1 depth (enc/dec blocks) at which a pre row drops, at base n = 64 and along n. If r grows with n, give the joint (n, L) curve. Say which block dominates D.
4. **The gates' own updates.** Under the rendered Adam rules (`P156:93-98`): do α_pre, α_post, σ'(base_pre)'s drift or the deviation's growth move a/b after s steps (factor, exponent)? Is L* fixed at init or moved by training, which way? When does the non-cancellation premise bind?
5. **Engine rule and test.**
   - Say whether the THRESHOLD refusal should quote L*, or whether a derived finite-depth crossover can be reported (`crossover.py`, P159 framework). Consistent with CLAUDE.md, the engine emits coefficients only.
   - Give the Stated changes and the predicted four V4.1 messages and coefficient rows, from `derive_for`, never hand-written.
   - Executed test: GraphModel / EngineOptimizer on the V4.1 replica (`tests/frontier_replicas_shared.py`), n ∈ {64, 128}, depth ∈ {1, 2, 4, 8}, three seeds: per-slice filtered row RMS at step 1 against your closed form (within seed SE), slopes against the derivation's slice exponents.
   - Negative controls that must fire: one sublayer's RMSNorm replaced by identity (the pre slope must change as your mechanism predicts); copy-broken streams (per-stream embedding offsets) must lift the first sublayer's pre slice.
6. **Lean.**
   - The copy-annihilation lemma for a degree-0 read. Reuse `fixed_sum_annihilation_identity_holds` (`Proofs/StreamMix.lean:1909`) and `coefficient_gradient_identity_holds` (:91).
   - The crossover inequality as finite real arithmetic, on P214's L1/L2: `unRowN`, `unColN` (`Proofs/UpdateNorms.lean:162, 166`), `balanced_unit_rows_identity_holds` (:137) and `balanced_diagonal_identity_holds` (:190).

If the mathematics leads beyond these targets — a more general theorem, a sharper constant, a different engine reading — go there and say what it changes.
