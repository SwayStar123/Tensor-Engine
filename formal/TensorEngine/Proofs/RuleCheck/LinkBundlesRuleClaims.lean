/- The part of `Proofs/RuleCheck/LinkBundles.lean` with the results about the rule model's records and helpers, from
   proven claims. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Norm
import TensorEngine.Proofs.RuleCheck.ConcreteAttnRule
import TensorEngine.Proofs.RuleCheck.Link5Rule
import TensorEngine.Proofs.RuleCheck.LinkBundlesBasic
import TensorEngine.Proofs.RuleCheck.LinkMlp2Basic
import TensorEngine.Proofs.RuleCheck.LinkNorm

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- `BiasZeroClaims` for a real bias (grown value B ~ gr, step ΔB ~ μ in the shared channel), from claims.ADD_BOUND. -/
theorem biasZeroClaims_of_real {μ gr : Exp} {n : ℝ → ℕ} (X B ΔB : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) (hB : MsInt Ω n B) (hΔB : MsInt Ω n ΔB)
    (hDX : ∀ c, MsInt Ω n (DX c)) (hb : Upper A r (EQ Ω n B) gr) (hmu : Upper A r (EQ Ω n ΔB) μ) :
    BiasZeroClaims A r (CQ Ω n X DX) (CQ Ω n (Mlp2Net.biasOut X B) (Mlp2Net.biasChg X B ΔB DX)) μ gr := by
  have hstep : ∀ c, MsInt Ω n (stepIn ΔB c) := fun c => by
    match c with
    | 0 => exact hΔB
    | 1 => exact fun N => by simp [stepIn, Ops.meanSquare_eq]
    | 2 => exact fun N => by simp [stepIn, Ops.meanSquare_eq]
    | 3 => exact fun N => by simp [stepIn, Ops.meanSquare_eq]
  have hch : ∀ c (N : ℝ), EQ Ω n (Mlp2Net.biasChg X B ΔB DX c) N
      ≤ 2 * (EQ Ω n (DX c) N + EQ Ω n (stepIn ΔB c) N) := fun c N =>
    EQ_le_two _ (DX c) (stepIn ΔB c) (hDX c) (hstep c) 2 (by norm_num) N (fun ω => by
      have h := add_bound_identity_holds.2.2 (n N) (DX c N ω) (stepIn ΔB c N ω)
      have he : (fun i => Mlp2Net.biasChg X B ΔB DX c N ω i) = fun i => Ops.biasAdd (DX c N ω i) (stepIn ΔB c N ω i) := by
        funext i; simp [Mlp2Net.biasChg, Ops.biasAdd]; ring
      rw [show Mlp2Net.biasChg X B ΔB DX c N ω = fun i => Mlp2Net.biasChg X B ΔB DX c N ω i from rfl, he]
      exact h)
  refine ⟨EQ Ω n B, EQ Ω n ΔB, 2, hb, hmu, EQ_nonneg n B, EQ_nonneg n ΔB, CQ_nonneg_all X DX,
    CQ_nonneg n _ _, fun N _ => ?_, fun N _ => ?_, fun c hc N _ => ?_⟩
  · simp only [CQ]
    exact EQ_le_two (Mlp2Net.biasOut X B) X B hX hB 2 (by norm_num) N
      (fun ω => add_bound_identity_holds.2.2 (n N) (X N ω) (B N ω))
  · have := hch 0 N; rw [EQ_stepIn] at this; simp only [CQ]; exact this
  · have := hch c N
    rw [EQ_stepIn] at this
    rw [chq_CQ, chq_CQ]
    match c, hc with
    | 0, h => exact absurd rfl h
    | 1, _ => simpa [muQ] using this
    | 2, _ => simpa [muQ] using this
    | 3, _ => simpa [muQ] using this

/-- `NormClaims` for a real RMS norm with a uniform gain gv ~ σ and gain step dg ~ μ (the norm's input concentrating:
    ms ≥ xlow for every draw, E ms ≤ Cx xlow), from claims.RMS_NORM_OUTPUT and the norm's Lipschitz bound. -/
theorem normClaims_of_real {σ μ : Exp} {n : ℝ → ℕ} (eps gv dg xlow : ℝ → ℝ) (heps : ∀ N, 0 ≤ eps N)
    (X : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ) (hDX : ∀ c, MsInt Ω n (DX c))
    (hpost : ∀ c (N : ℝ), 1 ≤ N → ∀ ω, 0 < Ops.meanSquare (n N) (fun i => X N ω i + DX c N ω i) + eps N)
    (hrel : ∀ c, MsInt Ω n (normRel n eps gv X DX c)) (hxlow : ∀ N ω, xlow N ≤ Ops.meanSquare (n N) (X N ω))
    (hxpos : ∀ N : ℝ, 1 ≤ N → 0 < xlow N) (Cx : ℝ) (hconc : ∀ N : ℝ, 1 ≤ N → EQ Ω n X N ≤ Cx * xlow N)
    (hg : Upper A r (fun N => gv N ^ 2) σ) (hmu : Upper A r (fun N => dg N ^ 2) μ) :
    NormClaims A r (CQ Ω n X DX)
      (CQ Ω n (fun N ω => Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω)) (normChg n eps gv dg X DX)) σ μ := by
  obtain ⟨hb1, hb2, hb3⟩ := normChange_bounds n eps gv dg xlow heps X DX hDX hpost hrel hxlow hxpos Cx hconc
  refine ⟨fun N => gv N ^ 2, fun N => 2 * dg N ^ 2, fun c N => 2 * EQ Ω n (normRel n eps gv X DX c) N, 1,
    8 * |Cx|, 8, hg, ?_, ⟨fun N _ => sq_nonneg _, fun N _ => by positivity, fun c => ⟨fun N hN => by
      have := EQ_nonneg n (normRel n eps gv X DX c) N hN; linarith, CQ_nonneg n X DX c⟩⟩,
    ⟨EQ_nonneg n _, EQ_nonneg n _, EQ_nonneg n _, EQ_nonneg n _⟩, fun N hN => ?_, fun c N hN => by
      simpa [chq_CQ, CQ_fst] using hb1 c N hN, fun c N hN => hb2 c N hN, fun c N hN => by
      simpa [chq_CQ, CQ_fst] using hb3 c N hN⟩
  · obtain ⟨C, hC⟩ := hmu
    exact ⟨2 * C, fun N hN => by have := hC N hN; show 2 * dg N ^ 2 ≤ _; nlinarith⟩
  · rw [one_mul]
    simp only [CQ]
    exact EQ_le_const (fun N ω => Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω)) _ N
      (fun ω => by
        have hpos : 0 < Ops.meanSquare (n N) (X N ω) + eps N := by
          linarith [hxpos N hN, hxlow N ω, heps N]
        exact (rms_norm_output_identity_holds (n N) (eps N) (gv N) (X N ω) (heps N) hpos).2.1)

end TensorEngine.Rules
