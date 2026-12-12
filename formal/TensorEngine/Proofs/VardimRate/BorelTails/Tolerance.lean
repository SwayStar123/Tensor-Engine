import TensorEngine.Proofs.VardimRate.BorelTails.BoxTracking
import TensorEngine.Proofs.VardimRate.BorelTails.Transport

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable Forward VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

omit [DecidableEq C] in
/-- Membership in the balanced box supplies positivity at every class. -/
lemma box_profile_pos {n : C → ℕ} {R : ℝ} (h : n ∈ box R) : ∀ c, 0 < n c :=
  (show Balanced n R (minDim n) from h).pos

/-- The uniform estimate at the final prefix with the reference set to the profile's own ratios. -/
lemma uniform_weighted_prefix_tail (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) (R : ℝ) (_hR : 1 ≤ R) :
    ∃ K > (0 : ℝ), ∃ c > (0 : ℝ), ∀ n : C → ℕ, ∀ hn : n ∈ box R,
      ∀ t : ℝ, 0 < t → t ≤ 1 →
        let A := localDesign P hP.1 (minimumRatios n) (positive_minimum_ratios (box_profile_pos hn))
        let z : PosProfile C := ⟨n, box_profile_pos hn⟩
        Limits.weightLaw (A.N z) P.D
          (devEvent A P.D z P.cls (classTest P.spec P.cls P.test) t) ≤
            ENNReal.ofReal (K * Real.exp (-(c * twoScale (exponent P.D q b) (minDim n) t))) := by
  have hβ := polynomial_exponent_valid P.D hq hb
  obtain ⟨d,x,plan,hw⟩ := depth_plan P q b hq hb hP hD
  have hg := rowGate_mem P.spec (Tc := fun _ => PolyBounded) (fun _ => PolyBounded.const 0)
    (fun hf g ha => hf.comp g ha) (fun k hk => (hP.2.1 k hk).polyBounded (zero_le_one.trans hq))
  obtain ⟨K,hK,a,ha,h⟩ := weighted_readout hP.1 hg hP.2.2.1 hβ (div_nonneg zero_le_two hβ.1.le)
    (div_mul_cancel₀ _ hβ.1.ne').le plan hw R
  exact ⟨K,hK,a,ha,fun n hn => h ⟨n,box_profile_pos hn⟩ hn⟩

/-- Two-scale bound for positive tolerances up to one and a moving centre; no joint optimality is asserted. -/
theorem vardim_borel_two_scale (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) (R : ℝ) (hR : 1 ≤ R) :
    ∃ K > (0 : ℝ), ∃ c > (0 : ℝ), ∀ n ∈ box R, ∀ t : ℝ, 0 < t → t ≤ 1 →
      tail P n (center P (minimumRatios n)) t ≤
        ENNReal.ofReal (K * Real.exp (-(c * twoScale (exponent P.D q b) (minDim n) t))) := by
  obtain ⟨K, hK, c, hc, h⟩ := uniform_weighted_prefix_tail P q b hq hb hP hD R hR
  refine ⟨K, hK, c, hc, fun n hn t ht ht₁ => ?_⟩
  exact (local_dev_transfer P q b hq hb hP (minimumRatios n) (positive_minimum_ratios (box_profile_pos hn)) t
    ⟨n, (box_profile_pos hn)⟩).le.trans (h n hn t ht ht₁)

/-- Fixing the tolerance recovers the stretched power bound, without a new cover. -/
lemma fixed_box_rate {P : Observable C} {R β ε : ℝ} (hβ : (TailScale.power β).Valid)
    (hε : 0 < ε)
    (h : ∃ K > (0:ℝ), ∃ a > (0:ℝ), ∀ n ∈ box R, ∀ t : ℝ, 0 < t → t ≤ 1 →
      tail P n (center P (minimumRatios n)) t ≤
        ENNReal.ofReal (K*Real.exp (-(a*twoScale β (minDim n) t)))) :
    Upper P (box R) (fun n => center P (minimumRatios n)) (fun x => x ^ β) ε := by
  obtain ⟨K,hK,a,ha,he⟩ := h
  let t := min ε 1
  have ht : 0 < t := lt_min hε one_pos
  refine ⟨K,hK,a*min (t^2) (t^β),by positivity,fun n hn => ?_⟩
  have hm : 1 ≤ (minDim n:ℝ) := (show Balanced n R (minDim n) from hn).one_le
  refine le_trans (measure_mono ?_) ((he n hn t ht (min_le_right _ _)).trans (ENNReal.ofReal_le_ofReal ?_))
  · exact fun _ h => (min_le_left ε 1).trans h
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2
    (neg_le_neg (mul_le_mul_of_nonneg_left (fixed_cost_lower hβ.2 hm ht) ha.le))) hK.le

#print axioms vardim_borel_two_scale

end TensorEngine.VardimReal.BorelTails
