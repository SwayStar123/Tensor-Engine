/- The part of `Proofs/TrainedAttention/Final.lean` with the results that evaluate the rule model, from proven
   claims. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.TrainedAttention.Claims6
import TensorEngine.Proofs.TrainedAttention.FinalClaims
import TensorEngine.Proofs.TrainedAttention.FinalModel

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

open Finset MeasureTheory

namespace TensorEngine.Rules.TrainedAttn

open Exp Claims TensorEngine.Rules Ops

variable {A : Finset String} {r : String → ℝ} {p : Par} {V H D T : ℝ → ℕ} {ed hk : Exp}

section Rand

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable (A r p V H D T) (net : ∀ N, Ω N → Inst (V N) (H N) (D N) (T N)) (E : ∀ N, Set (Ω N))

variable {A r p V H D T net E}

/-! ### the engine's exponents bound the quantities -/

/-- **Head_dim-growing block** (`AttnHd.ops`), the per-op claims fed to the rule model's soundness. -/
theorem attnHd_trained_core {β KS KZ KU : ℝ} (hr : ∀ a, 0 ≤ r a)
    (S : Scales A r p V H D T (Attn.width 1) (Attn.width (-1)))
    (R : RandHyps A r p V H D T net E β KS KZ KU) (M0 M1 : ℝ)
    (hM0 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0)
    (hM1 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1) :
    ∀ i (hi : i < AttnHd.vals.length), ChangeR A r (qAll A r p V H D T net E β KS KU M0 M1 i) AttnHd.vals[i] := by
  obtain ⟨hE, hEl, hln, hq, hk', hv⟩ := prefix_claims S
  have n6 := q6_nonnegQ (p := p) (D := D) β KS R.hβ R.hKS _ _ (prefix_nonneg S).1 (prefix_nonneg S).2.1
  have n9 := q9_nonnegQ (net := net) (E := E) S R.hβ R.hKS M0 M1
  exact attnHd_adam_bounds hr (qAll A r p V H D T net E β KS KU M0 M1) (q0_change S).1 (q0_change S).2 hE hEl hln hq hk' hv
    (contract_claims S β KS R.hβ R.hKS _ _ (prefix_nonneg S).1 (prefix_nonneg S).2.1)
    (softmax_claims S M0 M1 _ n6)
    (attend_claims S β KZ M0 R.hKZ M1 _ _ n6 (prefix_nonneg S).2.2 one (Zf V H D T net E) fun N hN =>
      (R.fZ N hN).trans (mul_le_mul_of_nonneg_left (zBound_le_one hr
        (mul_nonneg ((prefix_nonneg S).2.2.1 N hN) (n6.1 N hN)) hN) R.hKZ))
    (reshape_claims _ n9) (wo_claims hr S R M0 M1 hM0 hM1) (res_claims hr S R M0 M1) (res_lower S R.hβ R.hKS M0 M1)
    (lnf_claims hr S R M0 M1) (unembed_claims hr S R)

/-- **Heads-growing block** (`Attn.ops`, the behaviour dump's `attn_plain`). -/
theorem attn_plain_trained_core {β KS KZ KU : ℝ} (hr : ∀ a, 0 ≤ r a)
    (S : Scales A r p V H D T one one)
    (R : RandHyps A r p V H D T net E β KS KZ KU) (M0 M1 : ℝ)
    (hM0 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0)
    (hM1 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1) :
    ∀ i (hi : i < Attn.vals.length), ChangeR A r (qAll A r p V H D T net E β KS KU M0 M1 i) Attn.vals[i] := by
  obtain ⟨hE, hEl, hln, hq, hk', hv⟩ := prefix_claims S
  have n6 := q6_nonnegQ (p := p) (D := D) β KS R.hβ R.hKS _ _ (prefix_nonneg S).1 (prefix_nonneg S).2.1
  have n9 := q9_nonnegQ (net := net) (E := E) S R.hβ R.hKS M0 M1
  exact attn_plain_adam_bounds hr (qAll A r p V H D T net E β KS KU M0 M1) (q0_change S).1 (q0_change S).2 hE hEl hln hq hk' hv
    (contract_claims S β KS R.hβ R.hKS _ _ (prefix_nonneg S).1 (prefix_nonneg S).2.1)
    (softmax_claims S M0 M1 _ n6)
    (attend_claims S β KZ M0 R.hKZ M1 _ _ n6 (prefix_nonneg S).2.2 one (Zf V H D T net E) fun N hN =>
      (R.fZ N hN).trans (mul_le_mul_of_nonneg_left (zBound_le_one hr
        (mul_nonneg ((prefix_nonneg S).2.2.1 N hN) (n6.1 N hN)) hN) R.hKZ))
    (reshape_claims _ n9) (wo_claims hr S R M0 M1 hM0 hM1) (res_claims hr S R M0 M1) (res_lower S R.hβ R.hKS M0 M1)
    (lnf_claims hr S R M0 M1) (unembed_claims hr S R)

/-- **Head_dim-growing block, bounded number of heads (H ≤ β)**: the per-head conditions and the uniform score bounds
    are DERIVED from the operator-norm event (`headSup_of_heads_le`, `score_consts`); the quantities of `qAll`
    (explicit bounds for the prefix and attention part, the realisation's truncated expectations for W_o … the
    unembedding) have the engine's exponents (`AttnHd.vals`), and bound the realisation (`Realised`, `BaseFwd`). -/
theorem attnHd_adam_trained {β KS KZ KU : ℝ} (hr : ∀ a, 0 ≤ r a)
    (S : Scales A r p V H D T (Attn.width 1) (Attn.width (-1))) (R : RandBase A r p V H D T net E β KS KZ KU)
    (hH : ∀ N : ℝ, 1 ≤ N → (H N : ℝ) ≤ β) :
    ∃ M0 M1 : ℝ, Realised A r p V H D T net E β KS M0 M1 ∧ BaseFwd A r p V H D T net E β KS KU M0 M1 ∧
      ∀ i (hi : i < AttnHd.vals.length),
        ChangeR A r (qAll A r p V H D T net E β KS KU M0 M1 i) AttnHd.vals[i] := by
  obtain ⟨M0, M1, hM0, hM1, hsc⟩ := score_consts hr S β R.hβ
  have hhead : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N,
      HeadSup β (q3 A r p V H D) (q4 A r p V H D) (q5 A r p V H D) N (net N ω) := fun N hN ω hω =>
    headSup_of_heads_le A r p V H D T N β (NW_pos N hN) (net N ω) (R.cond N hN ω hω) (hH N hN)
  let R' : RandHyps A r p V H D T net E β KS KZ KU :=
    ⟨R.meas, R.cond, hhead, R.fS, R.fZ, R.fU, R.iZ, R.iO, R.iR, R.iY, R.hβ, R.hKS, R.hKZ, R.hKU⟩
  have hM0' : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0 := fun N hN ω hω hd s =>
    (hsc N hN (net N ω) (R.cond N hN ω hω) (hhead N hN ω hω)).1 hd s
  have hM1' : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1 := fun N hN ω hω c hd s =>
    (hsc N hN (net N ω) (R.cond N hN ω hω) (hhead N hN ω hω)).2 c hd s
  exact ⟨M0, M1, realised_of hr S R' M0 M1 hM0' hM1', baseFwd_of S R' M0 M1,
    attnHd_trained_core hr S R' M0 M1 hM0' hM1'⟩

/-- **Heads-growing block** (`Attn.ops`): as `attnHd_adam_trained`, with the per-head conditions (`RandHyps.head`) and
    the uniform bounds M0, M1 on the base scores and their changes as HYPOTHESES (for a growing number of heads they
    are not implied by the operator-norm event: a change can concentrate in one head). -/
theorem attn_plain_adam_trained {β KS KZ KU : ℝ} (hr : ∀ a, 0 ≤ r a) (S : Scales A r p V H D T one one)
    (R : RandHyps A r p V H D T net E β KS KZ KU) (M0 M1 : ℝ)
    (hM0 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0)
    (hM1 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1) :
    Realised A r p V H D T net E β KS M0 M1 ∧ BaseFwd A r p V H D T net E β KS KU M0 M1 ∧
      ∀ i (hi : i < Attn.vals.length), ChangeR A r (qAll A r p V H D T net E β KS KU M0 M1 i) Attn.vals[i] :=
  ⟨realised_of hr S R M0 M1 hM0 hM1, baseFwd_of S R M0 M1, attn_plain_trained_core hr S R M0 M1 hM0 hM1⟩

end Rand

end TensorEngine.Rules.TrainedAttn
