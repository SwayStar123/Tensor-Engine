-- owner: S-G9
import TensorEngine.Proofs.Programs.BPLikePlus.Yang
import TensorEngine.Proofs.VardimRate.BetaStar.Remainder

open MeasureTheory ProbabilityTheory Finset
open scoped MatrixOrder Matrix Topology

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Compact normalized box K_R. -/
def RatioBox (R : ℝ) (ρ : C → ℝ) : Prop :=
  (∀ c, 1 ≤ ρ c ∧ ρ c ≤ R) ∧ ∃ c, ρ c = 1

/-- The balanced profile supplies a point of the normalized ratio box. -/
theorem profile_ratios (n : C → ℕ) (R : ℝ) (hn : Balanced n R (minDim n)) :
    RatioBox R (VardimRate.minimumRatios n) := by
  have hν : 0 < (minDim n : ℝ) := zero_lt_one.trans_le hn.one_le
  refine ⟨fun c => ?_, ?_⟩
  · exact ⟨(le_div_iff₀ hν).2 (by simpa using hn.lower c),
      (div_le_iff₀ hν).2 (hn.upper c)⟩
  · obtain ⟨c, _, hc⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty n
    change minDim n = n c at hc
    exact ⟨c, by rw [VardimRate.minimumRatios, ← hc, div_self hν.ne']⟩

/-- The row correction term in the paper's opposite-orientation basis. -/
def zdot (θ : P.Params) (t : Fin P.T) (z : Fin P.T → ℝ) : ℝ :=
  ∑ r ∈ P.opposite t, θ.gamma t r * P.rowH θ z r

/-- Exact opposite-orientation normal equations (2.16). -/
theorem zdot_normal (p q : ℕ) (hp : P.Valid p q) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (θ : P.Params) (hs : P.Stein ρ θ) (hg : P.ApproxEquations ρ θ 0)
    (t : Fin P.T) (r : Fin P.T) (hr : r ∈ P.opposite t) :
    P.rowMean (P.spec.inputClass r) (fun z => P.rowH θ z r * P.zdot θ t z) =
      (P.spec.aspect ρ t)⁻¹ * P.rowMean (P.spec.inputClass t) (fun z => P.hats θ z r * P.rowH θ z t) := by
  sorry

/-- Lemma 6a: the exact equations recover the complete Gaussian stage and the frozen scalars. -/
theorem exact_stage (p q : ℕ) (hp : P.Valid p q) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (θ : P.Params) (hs : P.Stein ρ θ) (hg : P.ApproxEquations ρ θ 0)
    (hnormal : ∀ t r : Fin P.T, r ∈ P.opposite t →
      P.rowMean (P.spec.inputClass r) (fun z => P.rowH θ z r * P.zdot θ t z) =
        (P.spec.aspect ρ t)⁻¹ * P.rowMean (P.spec.inputClass t) (fun z => P.hats θ z r * P.rowH θ z t)) :
    let S := P.spec.freeze (P.spec.alpha ρ)
    (Programs.stdPi P.T).map (fun z => (WithLp.toLp 2 (P.hats θ z) : Vec (Fin P.T))) =
      multivariateGaussian 0 ((S.stage ρ P.T).hatCov P.T) ∧
    (∀ j : Fin P.T, P.keptMoment j → θ.mu j = P.spec.alpha ρ j) ∧
    (∀ t : Fin P.T, P.zdot θ t =ᵐ[Programs.stdPi P.T] fun z =>
      P.spec.feedbackDot ρ t (WithLp.toLp 2 (P.hats θ z))) ∧
    P.rowMean P.testClass (P.rowTest θ) = P.center ρ := by
  sorry

/-- Compactness at the moving center (2.20), after exact solutions have been identified. -/
theorem anchor (p q : ℕ) (hp : P.Valid p q) (R K ε : ℝ) (hR : 1 ≤ R) (hK : 0 < K) (hε : 0 < ε)
    (hexact : ∀ (ρ : C → ℝ), RatioBox R ρ → ∀ θ : P.Params, P.Stein ρ θ →
      P.ApproxEquations ρ θ 0 → P.rowMean P.testClass (P.rowTest θ) = P.center ρ) :
    ∃ η > (0 : ℝ), ∀ ρ, RatioBox R ρ → ∀ θ : P.Params, θ.Bounded K → P.Stein ρ θ →
      P.ApproxEquations ρ θ η → |P.rowMean P.testClass (P.rowTest θ) - P.center ρ| ≤ ε/2 := by
  sorry

end TensorEngine.VardimReal.BetaStar.Program
