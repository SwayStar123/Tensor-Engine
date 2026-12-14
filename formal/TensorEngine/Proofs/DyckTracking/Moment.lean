/- P484 (66): the expectation of a test over the new column is its prediction, bounded by the earlier energy. -/
import TensorEngine.Proofs.DyckTracking.Noise
import TensorEngine.Proofs.DyckTracking.Fluctuation

open MeasureTheory ProbabilityTheory Matrix Finset Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

local notation "γ" => gaussianReal 0 1

variable {n : ℕ} {P : Matrix (Fin n) (Fin n) ℝ} {f : Fin n → ℝ → ℝ}

lemma integrable_coord (hs : Pᵀ = P) (hP : P * P = P) (hd : ∀ i, P i i ≤ 1 / 2) (hf : ∀ i, Measurable (f i))
    (hi : ∀ i, Integrable (f i) γ) (i : Fin n) : Integrable (fun e => f i ((projStd P *ᵥ e) i)) (stdPi n) := by
  have h := (innovation_law hs hP hd).2 i
  have h2 : Integrable (f i) (((stdPi n).map (innovation P)).map (fun T => T i)) := h ▸ hi i
  rw [integrable_map_measure (hf i).aestronglyMeasurable (measurable_coord i).aemeasurable,
    integrable_map_measure ((hf i).comp (measurable_coord i)).aestronglyMeasurable
      (measurable_innovation P).aemeasurable] at h2
  exact h2

lemma integrable_deviation (hs : Pᵀ = P) (hP : P * P = P) (hd : ∀ i, P i i ≤ 1 / 2) (hf : ∀ i, Measurable (f i))
    (hi : ∀ i, Integrable (f i) γ) : Integrable (deviation P f) (stdPi n) := by
  unfold deviation
  refine Integrable.const_mul ?_ _
  exact integrable_finsetSum (μ := stdPi n) (f := fun i e => f i ((projStd P *ᵥ e) i) - ∫ x, f i x ∂γ) univ
    fun i _ => (integrable_coord hs hP hd hf hi i).sub (integrable_const _)

/-- The standardised innovations have Gaussian marginals, so the deviation has mean zero. -/
lemma integral_deviation (hs : Pᵀ = P) (hP : P * P = P) (hd : ∀ i, P i i ≤ 1 / 2) (hf : ∀ i, Measurable (f i))
    (hi : ∀ i, Integrable (f i) γ) : ∫ e, deviation P f e ∂stdPi n = 0 := by
  have hm (i) : ∫ e, f i ((projStd P *ᵥ e) i) ∂stdPi n = ∫ x, f i x ∂γ := by
    have h := (innovation_law hs hP hd).2 i
    rw [← h, integral_map (measurable_coord i).aemeasurable (hf i).aestronglyMeasurable,
      integral_map (measurable_innovation P).aemeasurable (f := fun T : EuclideanSpace ℝ (Fin n) => f i (T.ofLp i))
        ((hf i).comp (measurable_coord i)).aestronglyMeasurable]
    rfl
  have hint := integrable_coord hs hP hd hf hi
  unfold deviation
  have hs' : ∫ e, ∑ i, (f i ((projStd P *ᵥ e) i) - ∫ x, f i x ∂γ) ∂stdPi n = 0 := by
    rw [integral_finsetSum (f := fun i e => f i ((projStd P *ᵥ e) i) - ∫ x, f i x ∂γ) _
      fun i _ => (hint i).sub (integrable_const _)]
    simp [integral_sub (hint _) (integrable_const _), hm]
  rw [integral_const_mul, hs', mul_zero]

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}
  {x : Sample U K R k} {g : Row (k+1) → ℝ}
local notation "outC" => U.skeleton.outputClass k

lemma measurable_deviation (P : Matrix (Fin n) (Fin n) ℝ) (hf : ∀ i, Measurable (f i)) :
    Measurable (deviation P f) :=
  measurable_const.mul ((fluct_measurable hf).comp (measurable_innovation P))

/-- The expectation of a test of the next prefix over the new column is its prediction. -/
lemma integral_emp_push (ht : Link U k t) (ha : Admissible U K) (hk : k < K) (h : ∀ j, proj x t j j ≤ 1/2)
    (hr : Reads U outC g) (hm : Measurable g) (hi : ∀ j, Integrable (conditional x t g j) γ) :
    ∫ z, emp (push x z) outC g ∂stdPi (Width x.i.val) = predict x t g := by
  have hN := le_outerWidth x.i.val.val outC
  have hs : (proj x t)ᵀ = proj x t := project_symm _
  have hP : proj x t * proj x t = proj x t := project_idem _
  have hmeas : ∀ j, Measurable (conditional x t g j) := fun j => conditional_meas hm x t j
  have hdm : Measurable (deviation (proj x t) (conditional x t g)) :=
    measurable_deviation (proj x t) hmeas
  have hT : Measurable fun z : Row (Width x.i.val) => trim hN z :=
    measurable_pi_iff.mpr fun _ => measurable_pi_apply _
  have e (z : Row (Width x.i.val)) : emp (push x z) outC g =
      predict x t g + deviation (proj x t) (conditional x t g) (trim hN z) := by
    rw [← centered_fiber ht ha hk h hr z]
    ring
  have hI : Integrable (fun z : Row (Width x.i.val) => deviation (proj x t) (conditional x t g) (trim hN z))
      (stdPi (Width x.i.val)) := by
    have := integrable_deviation hs hP h hmeas hi
    rw [← stdPi_map_castLE _ _ hN] at this
    exact (integrable_map_measure hdm.aestronglyMeasurable hT.aemeasurable).mp this
  simp_rw [e]
  rw [integral_add (integrable_const _) hI]
  have h0 : ∫ z, deviation (proj x t) (conditional x t g) (trim hN z) ∂stdPi (Width x.i.val) = 0 := by
    have := integral_map hT.aemeasurable hdm.aestronglyMeasurable (μ := stdPi (Width x.i.val))
    erw [stdPi_map_castLE] at this
    rw [← this]
    exact integral_deviation hs hP h hmeas hi
  rw [h0]
  simp

variable {p : ℕ} {A : ℝ}

/-- The expectation of a test of the next prefix is at most a raw constant times the earlier energy, off a bad fit. -/
lemma integral_emp_push_le (ht : Link U k t) (ha : Admissible U K) (hk : k < K) (h : ∀ j, proj x t j j ≤ 1/2)
    (hA : 0 ≤ A) (hg : Test U outC A p g) {d : ℕ} {V a S D : ℝ} (hd : 1 ≤ d) (hV : 0 ≤ V)
    (hv : ∀ u, |feature U k t u| ≤ V * (1 + ‖u‖)^d) (hsl : |slopeHat x t| ≤ a)
    (hs : ∀ j, 0 ≤ rowScale x t j ∧ rowScale x t j ≤ S) (hD : emp x outC (energy U outC (1*d*p)) ≤ D) :
    ∫ z, emp (push x z) outC g ∂stdPi (Width x.i.val) ≤ rawMoment A a V S p 1 * D := by
  have hi (j) : Integrable (conditional x t g j) γ :=
    memLp_one_iff_integrable.mp (by simpa using conditional_lp hg x t j 1)
  rw [integral_emp_push ht ha hk h hg.reads hg.meas hi]
  have hn := width_pos x.i outC
  have hc := conditional_moment_raw (t := t) (x := x) hA hg hd hV hv hsl hs 1 hD
  have hsum : ∑ j, ∫ y, conditional x t g j y ∂γ ≤ width x.i outC * (rawMoment A a V S p 1 * D) :=
    (sum_le_sum fun j _ => integral_mono (hi j) (hi j).abs fun y => le_abs_self _).trans
      (by simpa only [pow_one] using hc)
  unfold predict
  rw [← div_eq_inv_mul, div_le_iff₀ hn]
  linarith

end TensorEngine.DyckTracking
