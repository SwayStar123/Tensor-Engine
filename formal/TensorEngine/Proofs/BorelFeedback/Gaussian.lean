-- owner: S-G5sq
import TensorEngine.Proofs.Programs.Measurable.Smoothing
import Mathlib.Probability.Distributions.Gaussian.Basic
import TensorEngine.Proofs.BorelFeedback.Envelope

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.BorelFeedback

/-- Gaussian average of an observable over its last coordinate. -/
def smooth {d : ℕ} (f : Row d × ℝ → ℝ) (u : Row d) (a σ : ℝ) : ℝ :=
  ∫ z, f (u, a + σ * z) ∂gaussianReal 0 1

/-- The explicit constant from differentiating the Gaussian density. -/
def smoothConstant (A : ℝ) (p : ℕ) (lo hi : ℝ) : ℝ :=
  4 ^ p * A * (1 + hi ^ p) / lo * ∫ z, (1 + |z| ^ p) * (|z| + |z ^ 2 - 1|) ∂gaussianReal 0 1

private lemma four_pow_le {w x y z : ℝ} (hw : 0 ≤ w) (hx : 0 ≤ x) (hy : 0 ≤ y)
    (hz : 0 ≤ z) (p : ℕ) :
    (w+x+y+z)^p ≤ (4:ℝ)^p*(w^p+x^p+y^p+z^p) := by
  have pair (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) :
      (a+b)^p ≤ (2:ℝ)^p*(a^p+b^p) :=
    (add_pow_le ha hb p).trans (mul_le_mul_of_nonneg_right
      (pow_le_pow_right₀ (by norm_num) (Nat.sub_le _ _)) (by positivity))
  calc
    (w+x+y+z)^p = ((w+x)+(y+z))^p := by
      congr 1
      ring
    _ ≤ (2:ℝ)^p*((w+x)^p+(y+z)^p) := pair _ _ (add_nonneg hw hx) (add_nonneg hy hz)
    _ ≤ (2:ℝ)^p*((2:ℝ)^p*(w^p+x^p)+(2:ℝ)^p*(y^p+z^p)) := by
      gcongr
      · exact pair w x hw hx
      · exact pair y z hy hz
    _ = _ := by
      rw [show (4:ℝ) = 2*2 by norm_num, mul_pow]
      ring

private lemma gaussian_score_weight_integrable (p : ℕ) :
    Integrable (fun z : ℝ => (1 + |z|^p) * (|z| + |z^2-1|)) (gaussianReal 0 1) := by
  have hm : Measurable (fun z : ℝ => (1 + |z|^p) * (|z| + |z^2-1|)) := by fun_prop
  refine ((Limits.integrable_one_add_abs_pow (p+2) 1).const_mul 4).mono' hm.aestronglyMeasurable ?_
  refine ae_of_all _ fun z => ?_
  rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  have hp : 1 + |z|^p ≤ 2 * (1+|z|)^p := by
    have hu : 1 ≤ (1+|z|)^p := one_le_pow₀ (le_add_of_nonneg_right (abs_nonneg _))
    have hv : |z|^p ≤ (1+|z|)^p := pow_le_pow_left₀ (abs_nonneg _) (by linarith [abs_nonneg z]) _
    linarith
  have hz : |z| + |z^2-1| ≤ 2*(1+|z|)^2 := by
    have hh := abs_sub (z^2) 1
    rw [abs_of_nonneg (sq_nonneg z), abs_one, ← sq_abs] at hh
    rw [← sq_abs z]
    nlinarith [abs_nonneg z, sq_nonneg |z|]
  calc (1+|z|^p)*(|z|+|z^2-1|) ≤ (2*(1+|z|)^p)*(2*(1+|z|)^2) := by gcongr
    _ = 4*(1+|z|)^(p+2) := by
      rw [pow_add]
      ring

lemma gaussian_density_path {d : ℕ} {f : Row d × ℝ → ℝ} (hf : Measurable f) {A : ℝ} (p : ℕ)
    (hg : ∀ u y, |f (u,y)| ≤ A * (1 + ‖u‖ + |y|) ^ p)
    {lo hi σ σ₀ : ℝ} (hlo : 0 < lo) (hσ : σ ∈ Set.Icc lo hi) (hσ₀ : σ₀ ∈ Set.Icc lo hi)
    (u : Row d) (a a₀ : ℝ) :
    |smooth f u a σ - smooth f u a₀ σ₀| ≤ smoothConstant A p lo hi *
      (|a - a₀| + |σ - σ₀|) * ((1 + ‖u‖) ^ p + |a₀| ^ p + |a - a₀| ^ p + 1) := by
  have hA : 0 ≤ A := nonneg_of_mul_nonneg_left ((abs_nonneg _).trans (hg u 0)) (by positivity)
  have hhi : 0 ≤ hi := hlo.le.trans (hσ.1.trans hσ.2)
  let da := a-a₀
  let ds := σ-σ₀
  let P := (1+‖u‖)^p + |a₀|^p + |da|^p + 1
  let D := 4^p * A * (1+hi^p) * P
  let C := D * ((|da|+|ds|)/lo)
  let H : ℝ → ℝ := fun z => (1+|z|^p)*(|z|+|z^2-1|)
  have hD : 0 ≤ D := by
    dsimp [D,P]
    positivity
  have hC : 0 ≤ C := by
    dsimp [C]
    positivity
  have hH (z : ℝ) : 0 ≤ H z := by
    dsimp [H]
    positivity
  have hs (t : ℝ) (ht : t ∈ Set.Icc (0:ℝ) 1) : σ₀ + t*ds ∈ Set.Icc lo hi := by
    change lo ≤ σ₀ + t*(σ-σ₀) ∧ σ₀ + t*(σ-σ₀) ≤ hi
    have ht' : 0 ≤ 1-t := sub_nonneg.mpr ht.2
    constructor
    · nlinarith [mul_nonneg ht' (sub_nonneg.mpr hσ₀.1), mul_nonneg ht.1 (sub_nonneg.mpr hσ.1)]
    · nlinarith [mul_nonneg ht' (sub_nonneg.mpr hσ₀.2), mul_nonneg ht.1 (sub_nonneg.mpr hσ.2)]
  have hobs (t : ℝ) (ht : t ∈ Set.Icc (0:ℝ) 1) (z : ℝ) :
      |f (u,a₀+t*da+(σ₀+t*ds)*z)| ≤ D*(1+|z|^p) := by
    have hs0 := hlo.le.trans (hs t ht).1
    have hab : |a₀+t*da+(σ₀+t*ds)*z| ≤ |a₀|+|da|+hi*|z| := by
      calc
        |a₀+t*da+(σ₀+t*ds)*z| ≤ (|a₀|+|t| *|da|) + |σ₀+t*ds| *|z| := by
          have hx := abs_add_le (a₀+t*da) ((σ₀+t*ds)*z)
          have hy := abs_add_le a₀ (t*da)
          simpa only [abs_mul] using hx.trans (add_le_add_left hy _)
        _ ≤ _ := by
          rw [abs_of_nonneg ht.1, abs_of_nonneg hs0]
          exact add_le_add (add_le_add_right (mul_le_of_le_one_left (abs_nonneg _) ht.2) _)
            (mul_le_mul_of_nonneg_right (hs t ht).2 (abs_nonneg _))
    have hfour := four_pow_le (w := 1+‖u‖) (x := |a₀|) (y := |da|) (z := hi*|z|)
      (by positivity) (abs_nonneg _) (abs_nonneg _) (by positivity) p
    have hprod : (1+‖u‖)^p+|a₀|^p+|da|^p+(hi*|z|)^p ≤ P*(1+hi^p)*(1+|z|^p) := by
      rw [mul_pow]
      have hP : 0 ≤ P := by dsimp [P]; positivity
      have hP' : 0 ≤ P-1 := by
        have hn : 0 ≤ (1+‖u‖)^p := by positivity
        dsimp [P]
        linarith [hn, pow_nonneg (abs_nonneg a₀) p, pow_nonneg (abs_nonneg da) p]
      have hHi : 0 ≤ hi^p := pow_nonneg hhi _
      have hZ : 0 ≤ |z|^p := pow_nonneg (abs_nonneg _) _
      have hh := (show (1+‖u‖)^p+|a₀|^p+|da|^p = P-1 by dsimp [P]; ring)
      rw [hh]
      nlinarith [mul_nonneg hP hHi, mul_nonneg hP hZ, mul_nonneg hP' (mul_nonneg hHi hZ)]
    calc
      |f (u,a₀+t*da+(σ₀+t*ds)*z)| ≤ A*(1+‖u‖+|a₀+t*da+(σ₀+t*ds)*z|)^p := hg _ _
      _ ≤ A*(((1+‖u‖)+|a₀|+|da|+hi*|z|)^p) := by
        exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith [hab]) _) hA
      _ ≤ A*((4:ℝ)^p*((1+‖u‖)^p+|a₀|^p+|da|^p+(hi*|z|)^p)) := mul_le_mul_of_nonneg_left hfour hA
      _ ≤ A*((4:ℝ)^p*(P*(1+hi^p)*(1+|z|^p))) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hprod (by positivity)) hA
      _ = D*(1+|z|^p) := by dsimp [D]; ring
  have hInt (t : ℝ) (ht : t ∈ Set.Icc (0:ℝ) 1) :
      Integrable (fun z => f (u,a₀+t*da+(σ₀+t*ds)*z)) (gaussianReal 0 1) := by
    refine ((Limits.integrable_one_add_abs_pow p 1).const_mul (2*D)).mono'
      (hf.comp (by fun_prop)).aestronglyMeasurable ?_
    refine ae_of_all _ fun z => ?_
    rw [Real.norm_eq_abs]
    have hp₁ : 1 ≤ (1+|z|)^p := one_le_pow₀ (le_add_of_nonneg_right (abs_nonneg _))
    have hp₂ : |z|^p ≤ (1+|z|)^p := pow_le_pow_left₀ (abs_nonneg _) (by linarith [abs_nonneg z]) _
    have hp : (1:ℝ) + |z|^p ≤ 2*(1+|z|)^p := by linarith
    calc
      _ ≤ D*(1 + |z|^p) := hobs t ht z
      _ ≤ D*(2*(1+|z|)^p) := mul_le_mul_of_nonneg_left hp hD
      _ = _ := by ring
  have hscore (t : ℝ) (ht : t ∈ Set.Icc (0:ℝ) 1) (z : ℝ) :
      |(z*da+(z^2-1)*ds)/(σ₀+t*ds)| ≤ ((|da|+|ds|)/lo)*(|z|+|z^2-1|) := by
    rw [abs_div, abs_of_pos (hlo.trans_le (hs t ht).1)]
    have hn : |z*da+(z^2-1)*ds| ≤ (|da|+|ds|)*(|z|+|z^2-1|) := by
      have ha := abs_add_le (z*da) ((z^2-1)*ds)
      rw [abs_mul, abs_mul] at ha
      have h₁ := mul_nonneg (abs_nonneg da) (abs_nonneg (z^2-1))
      have h₂ := mul_nonneg (abs_nonneg ds) (abs_nonneg z)
      exact ha.trans (by nlinarith)
    calc
      _ ≤ ((|da|+|ds|)*(|z|+|z^2-1|))/(σ₀+t*ds) := div_le_div_of_nonneg_right hn (hlo.le.trans (hs t ht).1)
      _ ≤ ((|da|+|ds|)*(|z|+|z^2-1|))/lo := div_le_div_of_nonneg_left (by positivity) hlo (hs t ht).1
      _ = _ := by ring
  have hHi : Integrable H (gaussianReal 0 1) := gaussian_score_weight_integrable p
  have h0 : a₀ + da = a := by dsimp [da]; ring
  have h1 : σ₀ + ds = σ := by dsimp [ds]; ring
  have hlim := TensorEngine.Programs.Measurable.abs_gauss_affine_sub_le
    (hg := hf.comp (measurable_const.prodMk measurable_id))
    (m := a₀) (dm := da) (s := σ₀) (ds := ds) (M := C*(∫ z, H z ∂gaussianReal 0 1))
    (hlo.trans_le hσ₀.1) (by rw [h1]; exact hlo.trans_le hσ.1)
    (mul_nonneg hC (integral_nonneg hH))
    (by simpa using hInt 0 (by norm_num))
    (by simpa using hInt 1 (by norm_num))
    (fun t ht => by
      refine (lintegral_mono (g := fun z => ENNReal.ofReal (C*H z)) ?_).trans_eq ?_
      · intro z
        dsimp only [Function.comp_apply,id_eq]
        rw [← ofReal_norm, Real.norm_eq_abs, abs_mul]
        apply ENNReal.ofReal_le_ofReal
        calc
          _ ≤ (D*(1+|z|^p))*(((|da|+|ds|)/lo)*(|z|+|z^2-1|)) :=
            mul_le_mul (hobs t ht z) (hscore t ht z) (abs_nonneg _) (by positivity)
          _ = C*H z := by dsimp [C,H]; ring
      · rw [← ofReal_integral_eq_lintegral_ofReal (hHi.const_mul C) (ae_of_all _ fun z => mul_nonneg hC (hH z)),
          integral_const_mul])
  rw [h0,h1] at hlim
  calc
    |smooth f u a σ - smooth f u a₀ σ₀| ≤ C*(∫ z, H z ∂gaussianReal 0 1) := hlim
    _ = _ := by
      dsimp [C,D,P,H,da,ds,smoothConstant]
      ring

/-- Lemma 1.4: Gaussian smoothing without a smallness bound on the shift. -/
theorem borel_feedback_smoothing {d : ℕ} {f : Row d × ℝ → ℝ} (hf : Measurable f) {A : ℝ} (p : ℕ)
    (hg : ∀ u y, |f (u,y)| ≤ A * (1 + ‖u‖ + |y|) ^ p)
    {lo hi : ℝ} (hlo : 0 < lo) :
    ∀ σ ∈ Set.Icc lo hi, ∀ σ₀ ∈ Set.Icc lo hi, ∀ (u : Row d) (a a₀ : ℝ),
      |smooth f u a σ - smooth f u a₀ σ₀| ≤ smoothConstant A p lo hi *
        (|a - a₀| + |σ - σ₀|) * ((1 + ‖u‖) ^ p + |a₀| ^ p + |a - a₀| ^ p + 1) :=
  fun _ hσ _ hσ₀ => gaussian_density_path hf p hg hlo hσ hσ₀

end TensorEngine.BorelFeedback
