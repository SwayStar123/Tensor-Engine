/- P484 (66): the expectation of a test over the new column is its prediction, bounded by the earlier energy. -/
import TensorEngine.Proofs.DyckTracking.Noise
import TensorEngine.Proofs.DyckTracking.Fluctuation
import TensorEngine.Proofs.DyckTracking.LocalEvent
import TensorEngine.Proofs.DyckTracking.Advance
import TensorEngine.Proofs.DyckTracking.Telescope
import TensorEngine.Proofs.DyckTracking.Skip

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

/-- A test of the next prefix is integrable over the new column, with expectation its prediction. -/
lemma integral_emp_push (ht : Link U k t) (ha : Admissible U K) (hk : k < K) (h : ∀ j, proj x t j j ≤ 1/2)
    (hr : Reads U outC g) (hm : Measurable g) (hi : ∀ j, Integrable (conditional x t g j) γ) :
    Integrable (fun z => emp (push x z) outC g) (stdPi (Width x.i.val)) ∧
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
  refine ⟨(integrable_const _).add hI, ?_⟩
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
    Integrable (fun z => emp (push x z) outC g) (stdPi (Width x.i.val)) ∧
      ∫ z, emp (push x z) outC g ∂stdPi (Width x.i.val) ≤ rawMoment A a V S p 1 * D := by
  have hi (j) : Integrable (conditional x t g j) γ :=
    memLp_one_iff_integrable.mp (by simpa using conditional_lp hg x t j 1)
  refine ⟨(integral_emp_push ht ha hk h hg.reads hg.meas hi).1, ?_⟩
  rw [(integral_emp_push ht ha hk h hg.reads hg.meas hi).2]
  have hn := width_pos x.i outC
  have hc := conditional_moment_raw (t := t) (x := x) hA hg hd hV hv hsl hs 1 hD
  have hsum : ∑ j, ∫ y, conditional x t g j y ∂γ ≤ width x.i outC * (rawMoment A a V S p 1 * D) :=
    (sum_le_sum fun j _ => integral_mono (hi j) (hi j).abs fun y => le_abs_self _).trans
      (by simpa only [pow_one] using hc)
  unfold predict
  rw [← div_eq_inv_mul, div_le_iff₀ hn]
  linarith

lemma measurable_energy (U : Usage C M) (c : C) (h : ℕ) {r : ℕ} : Measurable (energy (k := r) U c h) :=
  (measurable_const.add (measurable_mask (P := U.skeleton) c).norm).pow_const _

/-- A column of another class does not enlarge the energy of class `c`. -/
lemma drop_energy_le {c : C} (hc : outC ≠ c) (h : ℕ) (u : Row k) :
    drop (energy (k := k+1) U c h) u ≤ energy (k := k) U c h u := by
  have hn : ‖U.skeleton.mask c (append u 0)‖ ≤ ‖U.skeleton.mask c u‖ := by
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
    cases i using Fin.lastCases with
    | last => simpa [VarDim.Program.mask, append, hc] using norm_nonneg _
    | cast j =>
      by_cases hj : U.skeleton.outputClass j = c
      · simpa [VarDim.Program.mask, append, hj] using norm_le_pi_norm (U.skeleton.mask c u) j
      · simpa [VarDim.Program.mask, append, hj] using norm_nonneg _
  exact pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hn) h

lemma energy_nonneg (c : C) (h : ℕ) {r : ℕ} (u : Row r) : 0 ≤ energy (k := r) U c h u := by
  unfold DyckTracking.energy
  positivity

lemma emp_energy_nonneg (y : Sample U K R k) (c : C) (h : ℕ) : 0 ≤ emp y c (energy (k := k) U c h) :=
  winAvg_nonneg _ fun _ => energy_nonneg c h _

lemma rowScale_bounds' (hlev : ∀ j, proj x t j j ≤ 1/2) {S : ℝ} (hS : scaleHat x ≤ S) (j) :
    0 ≤ rowScale x t j ∧ rowScale x t j ≤ S := by
  have hn := proj_nonneg x t j
  have hs : 0 ≤ scaleHat x := sqrt_nonneg _
  refine ⟨mul_nonneg hs (sqrt_nonneg _), le_trans (mul_le_of_le_one_right hs ?_) hS⟩
  exact sqrt_le_one.mpr (by linarith)

lemma rawMoment_nonneg {a V S : ℝ} (ha : 0 ≤ a) (hV : 0 ≤ V) (hS : 0 ≤ S) (p r : ℕ) :
    0 ≤ rawMoment 1 a V S p r := by
  unfold rawMoment
  have := gauss_moment_nonneg (r*p)
  positivity

lemma energy_reads (c : C) (h : ℕ) {r : ℕ} : Reads U c (energy (k := r) U c h) := fun u v huv => by
  have e : U.skeleton.mask c u = U.skeleton.mask c v := by
    funext i
    unfold VarDim.Program.mask
    split_ifs with hi
    exacts [huv i hi, rfl]
  simp only [DyckTracking.energy, e]

/-- A column of another class does not enlarge the energy average of class `c`. -/
lemma emp_push_energy_le {c : C} (hc : outC ≠ c) (h : ℕ) (z : Row (Width x.i.val)) :
    emp (push x z) c (energy (k := k+1) U c h) ≤ emp x c (energy (k := k) U c h) := by
  have hg (u : Row k) (v : ℝ) : energy (k := k+1) U c h (append u v) = drop (energy (k := k+1) U c h) u :=
    reads_append_eq hc.symm (energy_reads c h) u v
  unfold emp
  refine winAvg_mono _ fun j _ => ?_
  rw [rows_next, hg]
  exact drop_energy_le hc h _

/-- One step of the stopped moments: the expected energy of class `c` after the new column, on the preimage of a
stopped set, is a raw constant times the expected energy of degree `d h` before it. -/
theorem mom_step (ht : Link U k t) (ha : Admissible U K) (hk : k < K) (i : Region U K R)
    {Gd : Set (StageSeed i k)} (hGm : MeasurableSet Gd) {d : ℕ} {V a S : ℝ} (hd : 1 ≤ d) (hV : 0 ≤ V)
    (hv : ∀ u, |feature U k t u| ≤ V * (1 + ‖u‖)^d)
    (hG : ∀ e ∈ Gd, (∀ j, proj (⟨i, e⟩ : Sample U K R k) t j j ≤ 1/2) ∧
      |slopeHat (⟨i, e⟩ : Sample U K R k) t| ≤ a ∧ scaleHat (⟨i, e⟩ : Sample U K R k) ≤ S) (c : C) (h : ℕ) :
    ∫⁻ e in initCol ⁻¹' Gd, ENNReal.ofReal (emp (⟨i, e⟩ : Sample U K R (k+1)) c (energy (k := k+1) U c h))
        ∂seedLaw i (k+1) ≤
      ENNReal.ofReal (rawMoment 1 a V S h 1 + 1) *
        ∫⁻ e in Gd, ENNReal.ofReal (emp (⟨i, e⟩ : Sample U K R k) c (energy (k := k) U c (d*h))) ∂seedLaw i k := by
  have hFm : Measurable fun e : StageSeed i (k+1) =>
      ENNReal.ofReal (emp (⟨i, e⟩ : Sample U K R (k+1)) c (energy (k := k+1) U c h)) :=
    ENNReal.measurable_ofReal.comp (emp_meas ha hk i c (measurable_energy U c h))
  have hGm' : MeasurableSet (initCol ⁻¹' Gd : Set (StageSeed i (k+1))) := (measurable_initCol _ _) hGm
  have hm2 := (hFm.indicator hGm').comp (measurable_snocCol (Width i.val) k)
  rw [← lintegral_indicator hGm', seedLaw, weightLaw_eq_snocCol,
    lintegral_map (hFm.indicator hGm') (measurable_snocCol _ _)]
  erw [lintegral_prod _ hm2.aemeasurable]
  rw [← lintegral_indicator hGm, ← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  refine lintegral_mono fun e => ?_
  by_cases he : e ∈ Gd
  · obtain ⟨hlev, hsl, hsc⟩ := hG e he
    have e1 (y : Row (Width i.val)) :
        ((initCol ⁻¹' Gd).indicator fun e => ENNReal.ofReal (emp (⟨i, e⟩ : Sample U K R (k+1)) c
          (energy (k := k+1) U c h))) (snocCol (e, y)) =
        ENNReal.ofReal (emp (push (⟨i, e⟩ : Sample U K R k) y) c (energy (k := k+1) U c h)) := by
      rw [Set.indicator_of_mem (by simpa [initCol_snocCol] using he)]
      rfl
    rw [Set.indicator_of_mem he]
    refine (le_of_eq (lintegral_congr e1)).trans ?_
    have hD0 := emp_energy_nonneg (⟨i, e⟩ : Sample U K R k) c (d*h)
    have ha0 : 0 ≤ a := (abs_nonneg _).trans hsl
    have hS0 : 0 ≤ S := (sqrt_nonneg _).trans hsc
    have hr0 := rawMoment_nonneg ha0 hV hS0 h 1
    by_cases hc : outC = c
    · subst hc
      have hg : Test (k := k+1) U outC 1 h (energy (k := k+1) U outC h) := by
        have e : dom (k := k+1) U outC 1 h = energy (k := k+1) U outC h := funext fun u => one_mul _
        exact e ▸ dom_test (U := U) (k := k) (r := k+1) (A := 1) (q := h) zero_le_one
      obtain ⟨hint, hle⟩ := integral_emp_push_le ht ha hk hlev zero_le_one hg hd hV hv hsl
        (rowScale_bounds' hlev hsc) (D := emp (⟨i, e⟩ : Sample U K R k) outC (energy (k := k) U outC (d*h)))
        (by rw [one_mul])
      rw [← ofReal_integral_eq_lintegral_ofReal hint (ae_of_all _ fun y => emp_energy_nonneg _ _ _)]
      rw [← ENNReal.ofReal_mul (by linarith)]
      exact ENNReal.ofReal_le_ofReal (hle.trans (by nlinarith))
    · have hb (y : Row (Width i.val)) := emp_push_energy_le (x := (⟨i, e⟩ : Sample U K R k)) hc h y
      have hmono : emp (⟨i, e⟩ : Sample U K R k) c (energy (k := k) U c h) ≤
          emp (⟨i, e⟩ : Sample U K R k) c (energy (k := k) U c (d*h)) :=
        winAvg_mono _ fun j _ => pow_le_pow_right₀ (le_add_of_nonneg_right (norm_nonneg _))
          (Nat.le_mul_of_pos_left h hd)
      refine (lintegral_mono fun y => ENNReal.ofReal_le_ofReal (hb y)).trans ?_
      rw [lintegral_const, measure_univ, mul_one, ← ENNReal.ofReal_mul (by linarith)]
      exact ENNReal.ofReal_le_ofReal (hmono.trans (by nlinarith))
  · simp [Set.indicator_of_notMem, he]

end TensorEngine.DyckTracking
