import TensorEngine.Proofs.VardimRate.BorelTails.Rate

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable Forward VardimRate

/-- The two-scale cost at raw width x and absolute tolerance t. -/
def twoScale (β x t : ℝ) : ℝ := min (x * t^2) ((x * t)^β)

/-- Conditional trial means with i.i.d. row envelopes; constants do not depend on the past-selected tests. -/
lemma conditional_trials_two_scale (k : ℕ) (β a : ℝ) (hβ : 0 < β) (hβ₁ : β ≤ 1) (ha : 0 < a)
    (H : (Fin k → ℝ) × ℝ → ℝ) (hHm : Measurable H) (hH₀ : ∀ x, 0 ≤ H x)
    (hH : Integrable (fun x => Real.exp (a * H x ^ β)) ((stdPi k).prod (gaussianReal 0 1))) :
    ∃ K > (0 : ℝ), ∃ c > (0 : ℝ), ∀ m : ℕ, 0 < m →
      ∀ F : (Fin m → Fin k → ℝ) × ℝ → Fin m → ℝ, Measurable F →
        (∀ past i y, |F (past,y) i| ≤ H (past i,y)) →
        ∀ t : ℝ, 0 < t → t ≤ 1 →
          ((Limits.weightLaw m k).prod (stdPi m))
            {e | t ≤ |((∑ i, F (e.1,e.2 i) i) -
              ∑ i, ∫ y, F (e.1,y) i ∂gaussianReal 0 1) / m|} ≤
                ENNReal.ofReal (K * Real.exp (-(c * twoScale β m t))) := by
  sorry

/-- Weighted kernel comparison takes the minimum of the size envelope and its derivative envelope. -/
lemma weighted_kernel_min (B d A σ M : ℝ) (hB : 0 ≤ B) (hd : 1 ≤ d)
    (hA : 0 < A) (hσ : 0 < σ) (hM : σ ≤ M) :
    ∃ K > (0 : ℝ), ∀ r ≥ (1 : ℝ), ∀ δ ≥ (0 : ℝ),
      ∀ (f : ℝ → ℝ), Measurable f → (∀ y, |f y| ≤ A * (r + |y| ^ (1 / d)) ^ B) →
      ∀ a a' s s' : ℝ, |a| ≤ M * r^d → |a'| ≤ M * r^d →
        s ∈ Set.Icc σ M → s' ∈ Set.Icc σ M → |a-a'| + |s-s'| ≤ δ * r^d →
        |(∫ z, f (a+s*z) ∂gaussianReal 0 1) - ∫ z, f (a'+s'*z) ∂gaussianReal 0 1| ≤
          K * min (r^B) (δ * r^(B+d)) := by
  sorry

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

omit [DecidableEq C] in
/-- Positive profiles have positive minimum-normalized ratios. -/
lemma positive_minimum_ratios {n : C → ℕ} (h : ∀ c, 0 < n c) :
    ∀ c, 0 < minimumRatios n c :=
  fun c => zero_lt_one.trans_le ((minimumRatios_normal h).1 c)

omit [DecidableEq C] in
/-- Membership in the balanced box supplies positivity at every class. -/
lemma box_profile_pos {n : C → ℕ} {R : ℝ} (h : n ∈ box R) : ∀ c, 0 < n c :=
  (show Balanced n R (minDim n) from h).pos

/-- Uniform weighted-test induction after freezing the centre at each profile's own ratios.
Uniform control of the retained regressions is part of this estimate; conditioning uses independent block trials. -/
lemma uniform_weighted_prefix_tail (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) (R : ℝ) (hR : 1 ≤ R) :
    ∃ K > (0 : ℝ), ∃ c > (0 : ℝ), ∀ n : C → ℕ, ∀ hn : n ∈ box R,
      ∀ t : ℝ, 0 < t → t ≤ 1 →
        let A := localDesign P hP.1 (minimumRatios n) (positive_minimum_ratios (box_profile_pos hn))
        let z : PosProfile C := ⟨n, box_profile_pos hn⟩
        Limits.weightLaw (A.N z) P.D
          (devEvent A P.D z P.cls (classTest P.spec P.cls P.test) t) ≤
            ENNReal.ofReal (K * Real.exp (-(c * twoScale (exponent P.D q b) (minDim n) t))) := by
  sorry

/-- Astra (4), for positive tolerances up to one and a moving centre; no joint optimality is asserted. -/
theorem vardim_borel_two_scale (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) (R : ℝ) (hR : 1 ≤ R) :
    ∃ K > (0 : ℝ), ∃ c > (0 : ℝ), ∀ n ∈ box R, ∀ t : ℝ, 0 < t → t ≤ 1 →
      tail P n (center P (minimumRatios n)) t ≤
        ENNReal.ofReal (K * Real.exp (-(c * twoScale (exponent P.D q b) (minDim n) t))) := by
  obtain ⟨K, hK, c, hc, h⟩ := uniform_weighted_prefix_tail P q b hq hb hP hD R hR
  refine ⟨K, hK, c, hc, fun n hn t ht ht₁ => ?_⟩
  exact (local_dev_transfer P q b hq hb hP (minimumRatios n) (positive_minimum_ratios (box_profile_pos hn)) t
    ⟨n, (box_profile_pos hn)⟩).le.trans (h n hn t ht ht₁)

#print axioms vardim_borel_two_scale

end TensorEngine.VardimReal.BorelTails
