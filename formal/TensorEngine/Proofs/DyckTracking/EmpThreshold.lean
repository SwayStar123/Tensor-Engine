/- Quantitative checks on the threshold after the discarded copy. The
   first-column Gaussian law is exact on the active window at every width. -/
import TensorEngine.Proofs.DyckTracking.EmpWitness

open MeasureTheory ProbabilityTheory Finset Real Matrix
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward GenX PathJet

local notation "V" => repeatUsage
local notation "γ" => gaussianReal 0 1

variable (i : Region V 7 1)

def firstWindow (e : StageSeed i 2) : Row (width i true) :=
  trim (le_outerWidth i.val.val true) fun j => e j 0

lemma firstWindow_law : MeasurePreserving (firstWindow i) (seedLaw i 2) (stdPi (width i true)) := by
  have hc : MeasurePreserving (fun e : StageSeed i 2 => fun j => e j 0) (seedLaw i 2)
      (stdPi (Width i.val)) :=
    measurePreserving_pi (fun _ => stdPi 2) (fun _ => γ)
      (fun _ => measurePreserving_eval (μ := fun _ : Fin 2 => γ) 0)
  have ht : MeasurePreserving (trim (le_outerWidth i.val.val true))
      (stdPi (Width i.val)) (stdPi (width i true)) :=
    ⟨measurable_pi_iff.mpr fun _ => measurable_pi_apply _, stdPi_map_castLE _ _ _⟩
  exact ht.comp hc

def sizeMoment (r : ℕ) (u : ℝ) := (1 + 2 * |u|)^r

def gaussianMoment (r : ℕ) := ∫ u, sizeMoment r u ∂γ

/-- This threshold also contains the small-column event of the positive
fluctuation example; unlike that event it does not shrink with width. -/
def checkCap (r : ℕ) := max (3^r) (2 * gaussianMoment r)

private lemma sizeMoment_lp (r : ℕ) : MemLp (sizeMoment r) 2 γ := by
  have hm : Measurable (sizeMoment r) := by
    unfold sizeMoment
    fun_prop
  rw [memLp_two_iff_integrable_sq hm.aestronglyMeasurable]
  refine Integrable.mono' ((Limits.integrable_one_add_abs_pow (r*2) 1).const_mul ((2:ℝ)^(r*2)))
    (hm.pow_const 2).aestronglyMeasurable (ae_of_all _ fun u => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), sizeMoment, ← pow_mul, ← mul_pow]
  exact pow_le_pow_left₀ (by positivity) (by linarith) _

lemma gaussianMoment_pos (r : ℕ) : 0 < gaussianMoment r := by
  have h := integral_mono (integrable_const (1:ℝ)) ((sizeMoment_lp r).integrable one_le_two)
    (show (fun _ : ℝ => (1:ℝ)) ≤ sizeMoment r from fun _ =>
      one_le_pow₀ (le_add_of_nonneg_right (by positivity)))
  exact one_pos.trans_le (by simpa [gaussianMoment] using h)

def observedMoment {n : ℕ} (r : ℕ) (x : Row n) := (∑ j, sizeMoment r (x j)) / n

lemma checks_of_window (r : ℕ) (e : StageSeed i 2)
    (he : observedMoment r (firstWindow i e) ≤ checkCap r) :
    Checks r 1 1 (checkCap r) (⟨i,e⟩ : Sample V 7 1 2) := by
  refine checks_of_moment _ r ((pow_le_pow_left₀ (by norm_num) (by norm_num : (2:ℝ) ≤ 3) r).trans
    (le_max_left _ _)) ?_
  exact ((div_le_iff₀ (width_pos i true)).mp he).trans_eq (mul_comm _ _)

/-- The probability of passing all empirical diagnostics through the copy
is at least one half for every order, uniformly in the two widths. -/
theorem diagnostic_success (r : ℕ) :
    1 / 2 ≤ (seedLaw i 2).real {e | Checks r 1 1 (checkCap r) (⟨i,e⟩ : Sample V 7 1 2)} := by
  let m := width i true
  let S := {u : Row m | checkCap r ≤ observedMoment r u}
  have hs : MeasurableSet S := by
    unfold S
    refine measurableSet_le measurable_const ?_
    unfold observedMoment sizeMoment
    fun_prop
  obtain ⟨hi, he, _⟩ := Limits.pi_avg γ (sizeMoment_lp r) (i.val.property true)
  have hn : ∀ u : Row m, 0 ≤ observedMoment r u := by
    intro u
    unfold observedMoment sizeMoment
    positivity
  have h := mul_meas_ge_le_integral_of_nonneg (ae_of_all (stdPi m) hn) (hi.integrable one_le_two) (checkCap r)
  change checkCap r * (stdPi m).real S ≤ ∫ u, observedMoment r u ∂stdPi m at h
  rw [show (∫ u, observedMoment r u ∂stdPi m) = gaussianMoment r from he] at h
  have hh : (stdPi m).real S ≤ 1 / 2 := by
    have hc : 0 < checkCap r := lt_max_of_lt_left (by positivity)
    rw [← mul_le_mul_iff_right₀ hc]
    exact h.trans (by linarith [show 2 * gaussianMoment r ≤ checkCap r from le_max_right _ _])
  refine le_trans (b := (seedLaw i 2).real (firstWindow i ⁻¹' Sᶜ)) ?_
    (measureReal_mono (fun e he => checks_of_window i r e
      (not_le.mp (show ¬checkCap r ≤ observedMoment r (firstWindow i e) from he)).le))
  rw [Measure.real, (firstWindow_law i).measure_preimage hs.compl.nullMeasurableSet, ← Measure.real,
    measureReal_compl hs, probReal_univ]
  linarith

/-- For each fixed order the very same cutoff also gives failure probability
O(1/n) as the active width n grows. The unused width never enters. -/
theorem diagnostic_failure (r : ℕ) :
    seedLaw i 2 {e | ¬ Checks r 1 1 (checkCap r) (⟨i,e⟩ : Sample V 7 1 2)} ≤
      ENNReal.ofReal (variance (sizeMoment r) γ / width i true / (gaussianMoment r)^2) := by
  let n := width i true
  let S := {u : Row n | gaussianMoment r ≤ |observedMoment r u - gaussianMoment r|}
  have ht : seedLaw i 2 {e | ¬ Checks r 1 1 (checkCap r) (⟨i,e⟩ : Sample V 7 1 2)} ≤ stdPi n S := by
    refine le_trans (measure_mono (t := firstWindow i ⁻¹' S) ?_)
      ((Measure.le_map_apply (firstWindow_law i).measurable.aemeasurable _).trans_eq
        (congrArg (· S) (firstWindow_law i).map_eq))
    intro e he
    have hh := lt_of_not_ge (mt (checks_of_window i r e) he)
    have h := (le_max_right _ _).trans hh.le
    exact le_trans (show gaussianMoment r ≤ observedMoment r (firstWindow i e) - gaussianMoment r by
      linarith) (le_abs_self _)
  obtain ⟨hl, hm, hv⟩ := Limits.pi_avg γ (sizeMoment_lp r) (i.val.property true)
  have he := meas_ge_le_variance_div_sq hl (gaussianMoment_pos r)
  rw [hm, hv] at he
  exact ht.trans he

private def centered (y : ℝ) : ℝ := (if 0 < y then 1 else 0) - 1 / 2

private lemma centered_meas : Measurable centered :=
  (Measurable.ite (measurableSet_lt measurable_const measurable_id)
    measurable_const measurable_const).sub measurable_const

private lemma centered_abs (y : ℝ) : |centered y| = 1 / 2 := by
  unfold centered
  split <;> norm_num

private lemma centered_zero : ∫ y, centered y ∂γ = 0 := by
  have he := integral_map (μ := γ) (φ := fun z : ℝ => -z) (f := centered)
    measurable_neg.aemeasurable centered_meas.aestronglyMeasurable
  have hs : ∀ᵐ y ∂γ, centered (-y) = -centered y := by
    have hn : ∀ᵐ y ∂γ, y ≠ 0 :=
      (gaussianReal_absolutelyContinuous 0 one_ne_zero).ae_le (show ∀ᵐ y : ℝ ∂volume, y ≠ 0 by
        rw [ae_iff]
        simp)
    filter_upwards [hn] with y hy
    rcases hy.lt_or_gt with h | h
    · norm_num [centered, h.not_gt, neg_pos.mpr h]
    · norm_num [centered, h, h.not_gt]
  rw [gaussianReal_map_neg, neg_zero, integral_congr_ae hs, integral_neg] at he
  linarith

lemma frozen_half (x : Sample V 7 1 2) : frozen x threshold = 1 / 2 := by
  have hi : Integrable (fun y : ℝ => if 0 < y then (1:ℝ) else 0) γ :=
    (integrable_const 1).indicator (measurableSet_Ioi (a := 0))
  have he := centered_zero
  unfold centered at he
  rw [integral_sub hi (integrable_const _), integral_const, probReal_univ, one_smul,
    sub_eq_zero] at he
  exact (frozen_eq x).trans he

private lemma threshold_deviation (e : StageSeed i 2) :
    emp (⟨i,e⟩ : Sample V 7 1 2) true threshold - 1 / 2 =
      deviation 0 (fun _ => centered) (firstWindow i e) := by
  let n := width i true
  have hn := width_pos i true
  have hp : projStd (0 : Matrix (Fin n) (Fin n) ℝ) = 1 := by
    rw [projStd, sub_zero, mul_one]
    ext a b
    simp [diagonal_apply, projScale, Matrix.one_apply]
  have hc : (width i true : ℝ)⁻¹ * ∑ _j : Fin (width i true), (1:ℝ) / 2 = 1 / 2 := by
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, inv_mul_cancel_left₀ hn.ne']
  rw [emp, winAvg_eq (le_outerWidth _ _), deviation, hp, one_mulVec]
  conv_lhs =>
    rhs
    rw [← hc]
  rw [← mul_sub, ← sum_sub_distrib]
  refine congrArg (_ * ·) (sum_congr rfl fun j _ => ?_)
  rw [centered_zero, sub_zero, threshold]
  erw [next_row _ j]
  rfl

/-- A direct two-sided bound without stopping, using the centered
threshold (absolute bound 1/2) rather than the whole parameter cube. -/
theorem threshold_exponential {η : ℝ} (hη : 0 < η) :
    seedLaw i 2 {e | let x : Sample V 7 1 2 := ⟨i,e⟩
      η ≤ |emp x true threshold - frozen x threshold|} ≤
      ENNReal.ofReal (2 * exp (-(width i true * η^2))) := by
  let n := width i true
  let S := {v : Row n | η ≤ |deviation 0 (fun _ => centered) v|}
  have ht := projected_exponential (P := (0 : Matrix (Fin n) (Fin n) ℝ)) (by simp) (by simp)
    (fun _ => by norm_num) (i.val.property true) (fun _ => centered_meas) (by norm_num : (0:ℝ) < 1 / 2)
    (fun _ y => (centered_abs y).le) hη
  refine le_trans (measure_mono (t := firstWindow i ⁻¹' S) ?_)
    ((Measure.le_map_apply (firstWindow_law i).measurable.aemeasurable _).trans ?_)
  · intro e he
    change η ≤ |emp _ true threshold - frozen _ threshold| at he
    rwa [frozen_half, threshold_deviation] at he
  rw [(firstWindow_law i).map_eq]
  norm_num [S, n] at ht ⊢
  exact ht

/-- Specializing the projected variance estimate costs only 1/(2n),
independently of the dimension of the fitted cube. -/
theorem threshold_variance :
    (∫ e, let x : Sample V 7 1 2 := ⟨i,e⟩
      (emp x true threshold - frozen x threshold)^2 ∂seedLaw i 2) ≤ 1 / (2 * width i true) := by
  let n := width i true
  let f (z : Row n) := deviation 0 (fun _ => centered) z
  have hi : MemLp centered 2 γ := MemLp.of_bound centered_meas.aestronglyMeasurable (1 / 2)
    (ae_of_all _ fun y => by rw [Real.norm_eq_abs, centered_abs])
  have ht := projected_variance (P := (0 : Matrix (Fin n) (Fin n) ℝ)) (by simp) (by simp)
    (fun _ => by norm_num) (fun _ => centered_meas) (fun _ => hi)
  have he (y) : centered y ^ 2 = (1/2:ℝ)^2 := by rw [← sq_abs, centered_abs]
  simp only [he, integral_const, probReal_univ, one_smul, sum_const, card_univ, Fintype.card_fin,
    nsmul_eq_mul] at ht
  have hm : Measurable f := by
    unfold f deviation
    exact measurable_const.mul (Finset.measurable_sum _ fun j _ =>
      (centered_meas.comp (show Measurable fun z : Row n => (projStd 0 *ᵥ z) j by
        simp only [mulVec, dotProduct]
        fun_prop)).sub measurable_const)
  have heq : (∫ e, f (firstWindow i e)^2 ∂seedLaw i 2) = ∫ z, f z ^ 2 ∂stdPi n := by
    rw [← integral_map (firstWindow_law i).measurable.aemeasurable
      ((hm.pow_const 2).aestronglyMeasurable), (firstWindow_law i).map_eq]
  simp_rw [frozen_half, threshold_deviation]
  refine heq.trans_le (ht.trans_eq ?_)
  have hn : (0:ℝ) < n := width_pos i true
  change _ = 1 / (2 * (n:ℝ))
  field_simp

/-- For the copied row the fully frozen mean equals the moving population
mean exactly. In particular this comparison requires no stopping event. -/
theorem threshold_population : pop i threshold = 1 / 2 := by
  let w : Row 2 := hatMat V i.val 2 1
  have hw : ∑ j, w j ^ 2 = 1 := by
    have hc := hatCov_eq (n := i.val) repeat_free (by decide : 2 ≤ 7)
      (i := (1 : Fin 2)) (j := 1) rfl
    have hx (x) : xAt V i.val 2 1 x = 1 := by
      change inpAt V i.val 2 1 _ = 1
      rw [inpAt_eq (by decide : 1 ≤ 2)]
      rfl
    change (hatMat V i.val 2 * (hatMat V i.val 2)ᵀ) 1 1 =
      ∫ x, xAt V i.val 2 1 x * xAt V i.val 2 1 x ∂stdPi 2 at hc
    simpa [w, sq, Matrix.mul_apply, hx] using hc
  have hlaw : (stdPi 2).map (hatAt V i.val 2 1) = γ := by
    have he : hatAt V i.val 2 1 = fun x => x ⬝ᵥ w := funext fun _ => dotProduct_comm _ _
    simp only [he, stdPi, dotProduct, Stab.map_sum_gaussian, hw, toNNReal_one]
  have hnorm : AllRoots.Normal V i.val 2 1 0 :=
    fun t ht => by simp [AllRoots.first_partners] at ht
  have hrow : (fun x => rowAt V i.val 2 x 1) =ᵐ[stdPi 2] hatAt V i.val 2 1 := by
    filter_upwards [hnorm.row_ae (AllRoots.prefix_free repeat_free (by decide)) (by decide)] with x he
    simpa [AllRoots.first_partners] using! he
  let g (y : ℝ) : ℝ := if 0 < y then 1 else 0
  have hg : Measurable g := Measurable.ite (measurableSet_lt measurable_const measurable_id)
    measurable_const measurable_const
  have hh : Measurable (hatAt V i.val 2 1) :=
    Finset.measurable_sum _ fun j _ => measurable_const.mul (measurable_pi_apply _)
  have he : (∫ y, g y ∂γ) = 1 / 2 :=
    (frozen_eq (⟨i,0⟩ : Sample V 7 1 2)).symm.trans (frozen_half _)
  change (∫ u, threshold u ∂lawAt V i.val 2) = _
  rw [AllRoots.lawAt_map repeat_free (by decide), integral_map
    (AllRoots.measurable_rowAt repeat_free (by decide) _).aemeasurable threshold_test.1.aestronglyMeasurable]
  refine Eq.trans ?_ he
  rw [← hlaw, integral_map hh.aemeasurable hg.aestronglyMeasurable]
  exact integral_congr_ae (hrow.mono fun _ hx => congrArg g hx)

/-- For this program there is a direct, unconditional population bound,
not only a bound on a joint event with empirical diagnostics. -/
theorem threshold_tracking {η : ℝ} (hη : 0 < η) :
    seedLaw i 2 {e | η ≤ |emp (⟨i,e⟩ : Sample V 7 1 2) true threshold - pop i threshold|} ≤
      ENNReal.ofReal (2 * exp (-(width i true * η^2))) ∧
    (∫ e, (emp (⟨i,e⟩ : Sample V 7 1 2) true threshold - pop i threshold)^2 ∂seedLaw i 2) ≤
      1 / (2 * width i true) := by
  simpa only [frozen_half, threshold_population] using And.intro (threshold_exponential i hη) (threshold_variance i)

/-- The general seven-step parameter cube already has this prefactor
in its bounded term for tail order one. -/
lemma threshold_cube_factor : dim 7 = 105 ∧
    ((2:ℝ)^(2*(2*1 : ℕ)-1) * 2)^(dim 7) = 2^420 := by
  have he : dim 7 = 105 := by simp [dim, Slot]
  exact ⟨he, by rw [he, ← pow_succ, ← pow_mul]⟩

end TensorEngine.DyckTracking.Empirical
