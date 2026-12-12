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
    (hgood : PrefixGood A (.power β) (powerBox d) (powerBox x) (k+1))
    {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : TestClass mat tr σ φ θ Tc)
    (hq : qStar mat tr σ φ (limLaw mat tr σ φ θ k) = 0) :
    ∃ Z' : Predictor (k+1), JointTests A β d B (k+1) Z' := by
  let ν := limLaw mat tr σ φ θ k
  let G := smoothStar mat tr σ φ θ ν
  let a := regCoef mat tr σ φ ν (cStar mat tr σ φ ν) (dStar mat tr σ φ θ ν)
  let W := max 1 ‖a‖
  have hw : 1 ≤ W := le_max_left _ _
  obtain ⟨V,hV,hv⟩ := plan.regressors hk σ ν
  have hstop := hgood.zero_rows hφ (hT.integrable_resStar_sq hφ) hq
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
  have ha : A.Adm o (G f) := had.step_average ν a (Real.sqrt (qStar mat tr σ φ ν))
  have hgm : Measurable (G f) := measurable_smoothStar hφ hf
  let T := movingEvent A k Z z o (G f) t
  let good := fun e => ∀ (g : (Fin (k+1) → ℝ) → ℝ) i,
    g (prefixRows A (k+1) z e i) = G g (prefixRows A k z (initCol e) i)
  refine le_trans (measure_mono (t := {e | ¬ good e} ∪ initCol ⁻¹' T) ?_)
    ((measure_union_le _ _).trans (add_le_add le_rfl ?_))
  · intro e he'
    by_cases hh : good e
    case neg => exact Or.inl hh
    right
    change t ≤ |winAvg (A.r z o) (fun i => f (prefixRows A (k+1) z e i)) - _| at he'
    simp_rw [hh f] at he'
    exact he'
  · rw [weightLaw_initCol_preimage (measurable_moving Z z o hgm t)]
    exact hz t ht hu o (G f) hgm ha hgf

end TensorEngine.Programs.Measurable
