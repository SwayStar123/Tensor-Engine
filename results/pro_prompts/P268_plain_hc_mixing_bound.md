# P268 — Plain hyper-connections without Sinkhorn: a mixing bound for static + gated-tanh mixing, or the refusal proved forced

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters
The engine refuses any multi-stream residual whose mixing does not come from an op with `Primitive.mixing_bound` (`tensor_engine/primitives/hyper_residual.py:174-180`, hook at `primitives/base.py:984-987`). Only `sinkhorn` implements the hook (`primitives/sinkhorn.py:192-219`). The refusal says "an unconstrained mixing's products grow geometrically in depth". That is an assertion, not a theorem.

The blind case w4-hc (dynamic hyper-connections, AdamW) exits 1 (`results/blind/pipeline/logs/engine.done:53, 78`; `results/pro_answers/P180-w4-hc-engine.txt` has no table), recorded as a stated limit and research target (`results/blind/P180_summary.md:7-8`). Yet the executed M = I + α_res·tanh(·) is within |α_res| of the identity entrywise whatever fn does: a bound exists; the question is whether it is depth-uniform and what it forces. No release model uses plain HC (V4 / V4.1 mix through Sinkhorn: 0 rows move), but the refusal blocks an architecture family, and `MixingBound` is shaped around one primitive's contraction certificate (CLAUDE.md: one small rule per primitive, no family hooks).
Target: **from the executed parametrisation (static e₀ / 1 / I parts plus scalar gates times tanh of one projection), derive a two-sided bound on the stream mixing's products over 2L sublayers, deterministic and typical-case, at init and after t AdamW steps, with explicit constants in (streams m = 4, α, L, t, lr), or prove the refusal forced by a counterexample; then give the depth/width rule it implies and the per-primitive engine rule replacing the refusal.**

Out of scope: P262 (mHC slice constants under Balanced), P270 (Sinkhorn Jacobian radius), P165 / P168 ε rules, P214. The Sinkhorn path (`sinkhorn.mixing_bound`, STREAM_CONSENSUS for mHC) stays as shipped.

## Givens
Refereed: take as given, do not re-derive. These are the engine's proved hyper_residual claims (`tensor_engine/claims/streammix.py`, Lean `formal/TensorEngine/Proofs/StreamMix.lean`):
- COLUMN_SUBSTOCHASTIC_TRANSPORT (:333; Lean :1956). It needs M ≥ 0 and column sums ≤ 1. I + αT breaks both: off-diagonal entries go negative and column sums reach up to 1 + mα.
- HYPER_STREAM_DEVIATION (:304; :1923): contraction by 1 − mδ − η_lo from an entry floor δ.
- FIXED_SUM_ANNIHILATION (:282; :1909) and HYPER_DEPTH_BOUND (:359; :1992).
- HYPER_FEEDBACK_EXPANSION / TRUNCATION (`claims/hyper_feedback.py:18, 220`; `Proofs/HyperFeedback.lean:67, 80`): the exact feedback-path expansion of the stream change.

Not refereed: verify before relying on any of it. `results/pro_answers/p21.txt`, the answer to `results/pro_prompts/P21_hyper_connection_depth_limit.md` (gpt-6-pro). The engine cites it as "unverified, task 85" (`hyper_residual.py:33-40`).
- Theorem 9 (:700): the near-identity ODE limit for M = I + hG + R with ‖R‖ ≤ C_M h^{1+ν}, with an explicit error bound.
- Lemma 10 (:827): C¹ control is necessary for the feedback conclusion.
- Construction A (:940): identity interpolation.

Say which steps you checked.

## Code
- The model: `results/blind/pipeline/models/hc.py:62-95` (standalone), engine form `results/blind/pipeline/w4_originals.py:83-137` (`mix`, `hyper_residual`): h = fn(rms_norm(vec X)), fn : 4n → 24; pre = e₀ + α_pre·tanh(h[:4]), post = 1 + α_post·tanh(h[4:8]), res = I + α_res·tanh(h[8:]); α₀ = 0.01, α_* and base_* trained; embedding copied into 4 streams, summed before the final norm.
- The axes (`results/blind/pipeline/setups_w4.py:100-125`): n and L grow; the streams, the gates' shapes and the static parts are fixed.
- `hyper_residual.py:150-192` (builder; refusal :174-180; copy-start / non-cancelling-write check :181-190), :21-40 (FIXED_MIXING, STREAM_GRADIENT_INDEPENDENCE, STREAM_CONSENSUS), :112-134 (rule set; forward Fail when defect·depth > 1); `base.py:358-363` (`MixingBound(stated, defect)`); `sinkhorn.py:192-238` (`mixing_bound`, `_leakage`); `mix.py:479-487` (first-step refusal on the same hook); the ops of base_res + α·tanh(·): `primitives/add.py`, `mul.py`, `act.py`.

## Targets
1. **Init bound.** Let M_ℓ = I + αT_ℓ with T_ℓ = tanh(fn_ℓ x̂_ℓ), and fresh Gaussian fn_ℓ per sublayer. Treat both the engine's init and torch's default.
   - (a) Deterministic: ‖∏_{ℓ≤2L} M_ℓ‖ ≤ (1 + m|α|)^{2L} in the ∞-norm. Is it sharp?
   - (b) Typical: assume T_ℓ is conditionally sign-symmetric given the past (fn's Gaussian law). Bound the second moment / top Lyapunov growth of the product acting on copies and on deviations, e.g. E‖∏M_ℓᵀv‖² ≤ (1 + cα²)^{2L}‖v‖², with c a quadrature of E tanh²(h) over the declared law. Give a matching lower bound.
   - The column sums are 1 + αΣ_j T_jk, so copies are rescaled but not preserved: give the copy component's law.
   - State the crossover depths, on the scales 1/(mα) and 1/α² (= 10⁴ at α = 0.01).
2. **Along training.**
   - Bound ‖M_{ℓ,t} − I‖ after t AdamW steps: |α_t| ≤ |α₀| + tη_αC(β₁, β₂) and ‖Δbase_res‖ ≤ tη_bC. Since tanh saturates, fn's res rows move M by at most 2|α_t| whatever their lr. Prove the Adam per-step constant you use.
   - Decide which exponents (init and lr of α_res and base_res, the write's residual factor) keep Σ_ℓ‖M_ℓ − I‖ = O(1) uniformly in L (P21's near-identity regime with generator scale L^-1). Decide whether α = Θ(1) admits any depth limit.
   - Give a counterexample family for the regime you reject.
3. **Forced or not.**
   - Either prove the refusal forced: an admissible parametrisation under the declared law for which no exponent choice keeps the stream's moments exponent-determined.
   - Or give the strongest true conditional rule, and what replaces each Sinkhorn-specific reading:
     - transport: no substochasticity;
     - deviation: no contraction gap. Does the streams' disagreement persist, random-walk or grow?
     - STREAM_CONSENSUS;
     - FIXED_SUM_ANNIHILATION: the column sums are not fixed, so a mixing change reaches the mean at order α.
4. **Engine rule.**
   - Compose the mixing bound from per-primitive rules, never an HC hook: a bounded activation gives sup |tanh| ≤ 1, a scalar `mul` gives |α|·, and an `add` with an identity-initialised static parameter gives near-identity.
   - The fields `MixingBound` needs: kind (contraction vs near-identity), operator / entry-deviation exponent and column-defect exponent. Say what each primitive returns and how hyper_residual's forward / delta / backward and `mix.first_step` read it.
   - The new Stated texts and the refusals that remain (an unbounded activation, an unscaled gate where your theorem says so).
   - Predicted w4-hc rows from `derive_for` (alpha_*, base_*, fn, the write path). Confirm that the V4 / V4.1 mHC rows (`results/pro_answers/P156-engine-9ca8e43e5.txt`) and the goldens are unchanged.
5. **Executed test.** GraphModel / EngineOptimizer on `w4_originals.HC`, n ∈ {64, 128}, L ∈ {1, 2, 4, 8}, three seeds: product norm, stream RMS and disagreement at init and after t AdamW steps against the bound and the derived slopes.
   - Negative control that must fire: with α_res = Θ(1) held against the derived exponent, or with identity in place of tanh, the test must show growth or the engine must refuse.
6. **Lean.**
   - The near-identity product bound ∏(1 + ε_ℓ) ≤ exp Σε_ℓ, via `gronwall_discrete` (`Proofs/DiscreteGronwall.lean:8`).
   - The tanh bounds: `tanh_sq_le` (`AbsInt/Kinds/Act.lean:289`) and Mathlib's `Real.abs_tanh_lt_one`.
   - A signed variant of `column_substochastic_transport_identity_holds` (StreamMix.lean:1956).
   - The Adam per-step bound: no existing declaration found. State it.

If the mathematics leads beyond these targets — a more general theorem, a sharper constant, a different engine reading — go there and say what it changes.
