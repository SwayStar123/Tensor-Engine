import TensorEngine.Proofs.Programs.Measurable.PolyClass
import TensorEngine.Proofs.VardimRate.BorelTails.FixedTests
import TensorEngine.Proofs.VardimRate.BorelTails.JointPositive
import TensorEngine.Proofs.VardimRate.BorelTails.JointZero
import TensorEngine.Proofs.VardimRate.BorelTails.PrefixStep

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

variable {B : ℝ} {D : ℕ} {d x : ℕ → ℝ}

/-- In a weighted chart, fixed estimates are consequences of the joint clause, even for the stop tests. -/
lemma JointTests.tracking {Z : Predictor k} (h : JointTests A β d B k Z)
    (hβ : (TailScale.power β).Valid) (hB : 0 ≤ B) (hd : ∀ j, 1 ≤ d j)
    (hcal : A.polyRates) :
    FixedTracking A (.power β) (WeightedTest d B) k := by
  refine ⟨?_,fun _ hf hw _ ha _ ht => h.fixed hβ hd hcal hf hw ha ht⟩
  rintro f hf ⟨L,hL⟩ o ha ε hε
  refine h.fixed hβ hd hcal hf ?_ ha hε
  refine ⟨max 1 L,zero_lt_one.trans_le (le_max_left _ _),fun r hr u _ => ?_⟩
  exact ((hL u).trans (le_max_right _ _)).trans (le_mul_of_one_le_right
    (zero_le_one.trans (le_max_left _ _)) (Real.one_le_rpow hr hB))

/-- Uniform weighted charts, specialized from the common stopped induction. -/
theorem joint_prefix (A : Design mat tr σ φ θ)
    (hβ : (TailScale.power β).Valid) (hB : 0 ≤ B) (hbudget : B*β ≤ 2)
    (plan : DegreePlan mat tr φ D d x B)
    (hφ : ∀ j, Measurable (φ j)) (hg : ∀ a, PolyBounded (φ a)) (hcal : A.polyRates) :
    ∀ k ≤ D, BorelTailInvariant A (.power β) (powerBox d) (powerBox x)
      (fun j => ∃ Z, JointTests A β d B j Z) k := by
  obtain ⟨hbase,hstep⟩ := plan.budget A hβ hbudget
  have hT := polyClass (σ := σ) (θ := θ) (mat := mat) (tr := tr) hφ hg
  refine borel_tail_prefix_all A (.power β) (WeightedTest d B) (powerBox d) (powerBox x)
    hβ hφ hT D hbase hstep _ ⟨_,joint_zero A β d B⟩ ?_ ?_
  · rintro j ⟨Z,h⟩
    exact h.tracking hβ hB plan.row hcal
  rintro j hj ⟨Z,h⟩ hI hpast hgood
  have hq : 0 ≤ qStar mat tr σ φ (limLaw mat tr σ φ θ j) := integral_nonneg fun _ => sq_nonneg _
  rcases hq.eq_or_lt with hz | hp
  · exact h.zero_step hβ.1.le hB plan hj hφ hgood hT hz.symm
  exact h.positive hβ hB hbudget plan hj hφ hT hI (hstep j hj) (hpast hp) hp

end TensorEngine.Programs.Measurable
