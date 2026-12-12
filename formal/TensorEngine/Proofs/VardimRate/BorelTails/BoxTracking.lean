import TensorEngine.Proofs.VardimRate.BorelTails.JointCover
import TensorEngine.Proofs.VardimRate.BorelTails.JointPrefix

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable Forward VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

variable {P : Observable C} {r : C → ℝ} {β B L : ℝ} {d x : ℕ → ℝ} {k : ℕ}

lemma local_wide (hp : MeasProgram P.spec P.D) (hr : ∀ c, 0 < r c) :
    Wide (localDesign P hp r hr) := by
  intro o
  obtain ⟨K,hK⟩ := eventually_outerWidth_le hr o
  let W := max 1 K
  have hw : 0 < W := zero_lt_one.trans_le (le_max_left _ _)
  refine ⟨1/(4*W),by positivity,?_⟩
  filter_upwards [hK] with z hz
  change (outerWidth z.1:ℝ)*(1/(4*W)) ≤ (z.1 o:ℝ)/4
  have h := hz.trans (mul_le_mul_of_nonneg_right (show K ≤ W from le_max_right _ _) (Nat.cast_nonneg _))
  field_simp
  linarith

/-- At every prefix, a common pair of constants for all profiles, tolerances, output windows and tests. -/
theorem box_prefix (hp : MeasProgram P.spec P.D)
    (hφ : ∀ a, PolyBounded (rowGate P.spec P.D a)) (hβ : (TailScale.power β).Valid)
    (hB : 0 ≤ B) (hbudget : B*β ≤ 2)
    (plan : DegreePlan P.spec.mat P.spec.tr (rowGate P.spec P.D) P.D d x B)
    (hk : k ≤ P.D) (hL : 0 < L) (R : ℝ) :
    ∃ K > (0:ℝ), ∃ a > (0:ℝ), ∀ z : PosProfile C, z.1 ∈ box R →
      ProfileEstimate P hp β d B L k K a z := by
  refine joint_cover hp hφ hβ plan.row hL (fun r hr => ?_) R
  exact (joint_prefix _ (local_wide hp hr) hβ hB hbudget plan
    (measurable_rowGate P.spec hp) hφ k hk).tests

lemma weighted_readout (hp : MeasProgram P.spec P.D)
    (hφ : ∀ j, PolyBounded (rowGate P.spec P.D j)) (hf : Measurable P.test)
    (hβ : (TailScale.power β).Valid) (hB : 0 ≤ B) (hbudget : B*β ≤ 2)
    (plan : DegreePlan P.spec.mat P.spec.tr (rowGate P.spec P.D) P.D d x B)
    (hw : WeightedTest d B P.D (classTest P.spec P.cls P.test)) (R : ℝ) :
    ∃ K > (0:ℝ), ∃ a > (0:ℝ), ∀ z : PosProfile C, z.1 ∈ box R →
      ∀ t : ℝ, 0 < t → t ≤ 1 →
        Limits.weightLaw (outerWidth z.1) P.D
          (devEvent (ownDesign P hp z) P.D z P.cls (classTest P.spec P.cls P.test) t) ≤
          ENNReal.ofReal (K*Real.exp (-(a*twoScale β (minDim z.1) t))) := by
  obtain ⟨L,hL,hfL⟩ := hw
  obtain ⟨K,hK,a,ha,h⟩ := box_prefix hp hφ hβ hB hbudget plan le_rfl hL R
  refine ⟨K,hK,a,ha,fun z hz t ht hu => h z hz t ht hu P.cls _ (measurable_classTest _ _ hf) ?_ hfL⟩
  exact adm_classTest (S := P.spec) (tr := P.spec.tr) (fun _ _ => rfl) hp
    (fun c => (localScale_pos (S := P.spec) (positive_minimum_ratios z.2) c).ne')
    (localLimits (S := P.spec) (positive_minimum_ratios z.2)) P.cls P.test

end TensorEngine.VardimReal.BorelTails
