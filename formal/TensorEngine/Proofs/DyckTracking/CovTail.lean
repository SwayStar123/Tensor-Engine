/- The density change uses the two endpoint Gaussians for domination.
   Integrating their unnormalized contrast recovers the normalizer change. -/
import TensorEngine.Proofs.DyckTracking.CovChange
import TensorEngine.Proofs.DyckTracking.RapidStep

open MeasureTheory Finset Real
open scoped Matrix ContDiff

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback PathJet

variable {k : ℕ} {ι : Type} {W V : ι → Row k ≃L[ℝ] Row k} {A : ℝ} {δ : ι → ℝ}

lemma density_unit (T : Row k ≃L[ℝ] Row k) : ∫ x, density T x = 1 := by
  simpa using integral_density T (F := fun _ => 1) measurable_const

lemma density_integrable (T : Row k ≃L[ℝ] Row k) : Integrable (density T) volume := by
  by_contra hn
  exact one_ne_zero ((density_unit T).symm.trans (integral_undef hn))

private lemma falls_integral {Q : ι → Row k → ℝ} (h : Falls Q) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ i, |∫ x, Q i x| ≤ B := by
  let n := Module.finrank ℝ (Row k) + 1
  obtain ⟨T, _, ht⟩ := h n
  have hi : Integrable (fun z : Row k => (1 + ‖z‖)^(-(n:ℝ))) volume :=
    integrable_one_add_norm (by simp [n])
  refine ⟨|∫ z : Row k, T * (1 + ‖z‖)^(-(n:ℝ))|, abs_nonneg _, fun i => ?_⟩
  rw [← Real.norm_eq_abs]
  refine (norm_integral_le_of_norm_le (hi.const_mul T) (ae_of_all _ fun z => ?_)).trans (le_abs_self _)
  rw [Real.norm_eq_abs, Real.rpow_neg (by positivity), Real.rpow_natCast,
    ← div_eq_mul_inv, le_div_iff₀ (by positivity)]
  exact ht i z

private lemma exp_difference (a b : ℝ) :
    |exp a - exp b| ≤ (exp a + exp b) * |a - b| := by
  have h (x y : ℝ) : exp x - exp y ≤ (exp x + exp y) * |x-y| := by
    have e := mul_le_mul_of_nonneg_right (Real.add_one_le_exp (y-x)) (exp_pos x).le
    rw [← exp_add, sub_add_cancel] at e
    refine le_trans (b := exp x * (x-y)) (by linarith) ?_
    exact (mul_le_mul_of_nonneg_left (le_abs_self _) (exp_pos _).le).trans
      (mul_le_mul_of_nonneg_right (le_add_of_nonneg_right (exp_pos _).le) (abs_nonneg _))
  refine abs_sub_le_iff.mpr ⟨h _ _, ?_⟩
  rw [add_comm, abs_sub_comm]
  exact h _ _

private lemma white_difference (T S : Row k ≃L[ℝ] Row k) (x : Row k) :
    |white k (S.symm x) - white k (T.symm x)| ≤
      (white k (S.symm x) + white k (T.symm x)) * |precision S x x - precision T x x| := by
  let a := precision S x x
  let b := precision T x x
  change |baseWeight k * exp ((-1/2)*a) - baseWeight k * exp ((-1/2)*b)| ≤
    (baseWeight k * exp ((-1/2)*a) + baseWeight k * exp ((-1/2)*b)) * |a-b|
  have h : 0 ≤ baseWeight k := by
    unfold baseWeight
    positivity
  rw [← mul_sub, abs_mul, abs_of_nonneg h, ← mul_add, mul_assoc]
  refine mul_le_mul_of_nonneg_left ((exp_difference _ _).trans ?_) h
  rw [← mul_sub, abs_mul]
  exact mul_le_mul_of_nonneg_left (mul_le_of_le_one_left (abs_nonneg _) (by norm_num)) (by positivity)

private lemma white_falls (hw : Envelope W A) : Falls (fun i x => white k ((W i).symm x)) := by
  have hf : Falls (fun i => density (W i)) := hw.rapid.bound []
  refine (hf.mul_bound hw.pos.le 0 (P := fun _ _ => A) (by simp [abs_of_pos hw.pos])).mono ?_
  intro i x
  rw [abs_of_pos (raw_pos _ _), abs_of_pos (mul_pos (density_pos _ _) hw.pos), density,
    mul_right_comm]
  exact le_mul_of_one_le_left (raw_pos _ _).le ((inv_le_iff_one_le_mul₀ hw.pos).mp (hw.scale i).1)

private lemma contrast_falls (hc : CovClose W V δ) (hw : Envelope W A) (hv : Envelope V A)
    (hd : ∀ i, 0 < δ i) :
    Falls (fun i x => (density (V i) x - jac (V i) / jac (W i) * density (W i) x) / δ i) := by
  let B := (k * A * A)^2
  have hB : 0 ≤ B := sq_nonneg _
  have hA := hw.pos
  have hf := (white_falls hv).add (white_falls hw)
  refine (hf.mul_bound (mul_nonneg hA.le hB) 2
    (P := fun _ x => A * B * (1 + ‖x‖)^2) (fun i x => (abs_of_nonneg (by positivity)).le)).mono ?_
  intro i x
  have hy := (raw_pos k ((V i).symm x)).le
  have hz := (raw_pos k ((W i).symm x)).le
  have ht := hd i
  have he := hc.precision_le hw hv i ht.le x x
  rw [density, density, ← mul_assoc, div_mul_cancel₀ _ (jac_pos _).ne', ← mul_sub,
    abs_div, abs_of_pos ht, abs_mul, abs_of_pos (jac_pos _),
    abs_of_nonneg (mul_nonneg (add_nonneg hy hz) (by positivity)), div_le_iff₀ ht]
  refine (mul_le_mul (hv.scale i).2 ((white_difference (W i) (V i) x).trans
    (mul_le_mul_of_nonneg_left he (add_nonneg hy hz))) (abs_nonneg _) hA.le).trans ?_
  have hsq : ‖x‖^2 ≤ (1 + ‖x‖)^2 := by
    gcongr
    exact le_add_of_nonneg_left zero_le_one
  refine le_trans ?_ (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
    (mul_le_mul_of_nonneg_left hsq (mul_nonneg hA.le hB)) (add_nonneg hy hz)) ht.le)
  unfold B
  exact le_of_eq (by ring)

/-- Uniform decay of the normalized change of the actual probability densities. -/
lemma CovClose.falls (hc : CovClose W V δ) (hw : Envelope W A) (hv : Envelope V A)
    (hd : ∀ i, 0 < δ i) : Falls (fun i x => (density (V i) x - density (W i) x) / δ i) := by
  let c i := jac (V i) / jac (W i)
  let F i x := (density (V i) x - c i * density (W i) x) / δ i
  have hf : Falls F := contrast_falls hc hw hv hd
  obtain ⟨B, hB, hb⟩ := falls_integral hf
  have hg : Falls (fun i => density (W i)) := hw.rapid.bound []
  have h' := hg.mul_bound hB 0 (P := fun i _ => -(∫ z, F i z)) (fun i x => by simpa using hb i)
  refine (hf.add h').mono fun i x => le_of_eq (congrArg abs ?_)
  dsimp only [F]
  rw [integral_div, integral_sub (density_integrable _) ((density_integrable _).const_mul _),
    integral_const_mul, density_unit, density_unit]
  ring

/-- The precision pairing is the negative logarithmic derivative. -/
lemma density_line (T : Row k ≃L[ℝ] Row k) (v x : Row k) :
    HasDerivAt (fun t : ℝ => density T (x + t • v)) (density T x * (-precision T v x)) 0 := by
  let a := (-1/2) * precision T x x
  let b := -precision T v x
  let c := (-1/2) * precision T v v
  have he (t : ℝ) : (-1/2) * precision T (x + t • v) (x + t • v) = a + t*b + t*(t*c) := by
    simp only [a, b, c, precision, map_add, map_smul, dotProduct_add, add_dotProduct,
      dotProduct_smul, smul_dotProduct, smul_eq_mul, dotProduct_comm (T.symm x) (T.symm v)]
    ring
  change HasDerivAt (fun t : ℝ => jac T * (baseWeight k *
    exp ((-1/2) * precision T (x + t • v) (x + t • v)))) (jac T * (baseWeight k * exp a) * b) 0
  simp_rw [he]
  have h := hasDerivAt_id' (0:ℝ)
  have hd := (((h.mul_const b).const_add a).add (h.mul (h.mul_const c))).exp
  simpa only [Pi.add_apply, Pi.mul_apply, zero_mul, one_mul, add_zero, mul_assoc] using
    (hd.const_mul (baseWeight k)).const_mul (jac T)

private def score (T : Row k ≃L[ℝ] Row k) (v : Row k) : Row k →L[ℝ] ℝ :=
  ∑ j : Fin k, precVec T v j • (ContinuousLinearMap.proj j : Row k →L[ℝ] ℝ)

private lemma score_eq (T : Row k ≃L[ℝ] Row k) (v x : Row k) : score T v x = precision T v x := by
  rw [← prec_dot, score, _root_.sum_apply]
  rfl

/-- All mixed density derivatives vary at the covariance scale, with uniform
rapid decay. There is no smallness requirement on the aligned factors. -/
theorem CovClose.rapid (hc : CovClose W V δ) (hw : Envelope W A) (hv : Envelope V A)
    (hd : ∀ i, 0 < δ i) : Rapid (fun i x => (density (V i) x - density (W i) x) / δ i) := by
  refine rapid_step (fun i => ((hv.rapid.smooth i).sub (hw.rapid.smooth i)).div_const _)
    (hc.falls hw hv hd) hw.rapid fun v => ?_
  let B := k * A * A
  have hA := hw.pos
  have hB : 0 ≤ B := by
    unfold B
    positivity
  refine ⟨fun i => -score (V i) v, fun i => (δ i)⁻¹ • (score (W i) v - score (V i) v),
    max (B * ‖v‖) (B^2 * ‖v‖), by positivity, fun i x => ?_, fun i x => ?_, fun i => ?_⟩
  · rw [_root_.neg_apply, score_eq, abs_neg]
    exact (hv.prec_bound i v x).trans (mul_le_mul_of_nonneg_right (le_max_left _ _) (norm_nonneg _))
  · rw [_root_.smul_apply, smul_eq_mul, _root_.sub_apply,
      score_eq, score_eq, abs_mul, abs_of_pos (inv_pos.mpr (hd i)), abs_sub_comm]
    refine le_trans ?_ (mul_le_mul_of_nonneg_right (le_max_right _ _) (norm_nonneg _))
    rw [inv_mul_le_iff₀ (hd i)]
    simpa only [mul_assoc, B] using hc.precision_le hw hv i (hd i).le v x
  · funext x
    rw [D, lineDeriv, _root_.neg_apply, _root_.smul_apply,
      _root_.sub_apply, score_eq, score_eq, smul_eq_mul,
      (((density_line (V i) v x).fun_sub (density_line (W i) v x)).div_const (δ i)).deriv]
    ring

end TensorEngine.DyckTracking.AllRoots
