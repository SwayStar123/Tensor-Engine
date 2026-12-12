import TensorEngine.Proofs.Programs.Measurable.RateSucc
import TensorEngine.Proofs.VardimRate.BorelTails.JointSection
import TensorEngine.Proofs.VardimRate.BorelTails.KernelBall
import TensorEngine.Proofs.VardimRate.BorelTails.StructuralStops

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

variable {Z : Predictor k} {D : ℕ} {d x : ℕ → ℝ} {B : ℝ}

/-- Zero pivots transmit the exact old linear combination on the stopped event, at no tolerance loss. -/
lemma JointTests.zero_step (h : JointTests A β d B k Z)
    (hβ : 0 ≤ β) (hB : 0 ≤ B)
    (plan : DegreePlan mat tr φ D d x B) (hk : k < D) (hφ : ∀ a, Measurable (φ a))
    (hI : BorelTailInvariant A (.power β) (WeightedTest d B) (powerBox d) (powerBox x) k)
    (hs : StageBudget A (.power β) (WeightedTest d B) (powerBox d) (powerBox x) k)
    (hq : qStar mat tr σ φ (limLaw mat tr σ φ θ k) = 0) :
    ∃ Z' : Predictor (k+1), JointTests A β d B (k+1) Z' := by
  let ν := limLaw mat tr σ φ θ k
  let G := smoothStar mat tr σ φ θ ν
  let a := regCoef mat tr σ φ ν (cStar mat tr σ φ ν) (dStar mat tr σ φ θ ν)
  let W := max 1 ‖a‖
  have hw : 1 ≤ W := le_max_left _ _
  obtain ⟨V,hV,hv⟩ := plan.regressors hk σ ν
  obtain ⟨Ω,hm,hc,hac,_⟩ := hI.good
  have hstop := exact_zero_stop hφ hs hq hm hc hac 1
  have he (f) (u) : G f u = f (zeroRow (mat := mat) (tr := tr) (σ := σ) (φ := φ) ν u) := by
    have : IsProbabilityMeasure ν := isProbabilityMeasure_limLaw hφ k
    simp [G,smoothStar_apply,stepRow,zeroRow,hq,meanStar_of_qStar_eq_zero hs.residual hq,ν]
  refine ⟨fun p f => Z p (G f),fun L hL => ?_⟩
  obtain ⟨C,hC,hc'⟩ := averaged_ball plan.row hB hL hV hw hv
  obtain ⟨b,hb,hb'⟩ := h C hC
  refine ⟨_,(JointRate.of_fixed hβ hstop).add hb,?_⟩
  filter_upwards [hb'] with z hz t ht hu o f hf had hfL
  have hgf : RowBound d B C (G f) := by
    have h₁ := hc' a 0 (le_max_right _ _) (by simpa using zero_le_one.trans hw) f hfL
    have h₂ : G f = averagedStep mat tr σ φ ν a 0 f := by
      unfold G ν smoothStar
      rw [hq,Real.sqrt_zero]
      rfl
    exact h₂.symm ▸ h₁
  have ha : A.Adm o (G f) := by
    by_cases ho : A.oOut k = o
    · subst o
      exact had.smoothStar ν
    intro u v huv
    rw [he,he]
    exact had.off_snoc ho u v _ _ huv
  have hgm : Measurable (G f) := measurable_smoothStar hφ hf
  let T := movingEvent A k Z z o (G f) t
  refine le_trans (measure_mono (t := {e | ¬ LastRegression A k z e 1} ∪ initCol ⁻¹' T) ?_)
    ((measure_union_le _ _).trans (add_le_add le_rfl ?_))
  · intro e he'
    by_cases hh : LastRegression A k z e 1
    case neg => exact Or.inl hh
    right
    have hf' (i) : f (prefixRows A (k+1) z e i) = G f (prefixRows A k z (initCol e) i) := by
      unfold prefixRows
      rw [resGen_succ_row_of_col (hh.1 hq).2,he]
    change t ≤ |winAvg (A.r z o) (fun i => f (prefixRows A (k+1) z e i)) - _| at he'
    simp_rw [hf'] at he'
    exact he'
  · rw [weightLaw_initCol_preimage (measurable_moving Z z o hgm t)]
    exact hz t ht hu o (G f) hgm ha hgf

end TensorEngine.Programs.Measurable
