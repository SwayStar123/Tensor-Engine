/- Gaussian averages of functions of at most quadratic growth, coupled through the same standard Gaussian z:
   `PL1 f A B` is |f y − f y'| ≤ (A + B (‖y‖₁ + ‖y'‖₁)) ‖y − y'‖₁ (Lipschitz test functions: B = 0; the entry
   functions φ(y_a) φ(y_b) of a Lipschitz φ, unbounded included: A = 2 L |φ 0|, B = L²). For R a matrix:
   * `memLp_comp`: f(R z) is square integrable;
   * `pl1_var`: Var f(R z) ≤ 2 A² (Σ|R|)² + 6 B² (Σ|R|)⁴;
   * `pl1_diff`: |E f(R_G z) − E f(R_S z)| ≤ (A + 2 B Σ|R_S|) Σ|R_G − R_S| + B (Σ|R_G − R_S|)². -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RatesPair.Moments

open MeasureTheory ProbabilityTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.RatesPair

variable {K : ℕ}

/-- Pseudo-Lipschitz of order one in the ℓ¹ norm. -/
def PL1 (f : (Fin K → ℝ) → ℝ) (A B : ℝ) : Prop :=
  ∀ y y', |f y - f y'| ≤ (A + B * (l1 y + l1 y')) * l1 (y - y')

lemma PL1.growth {f : (Fin K → ℝ) → ℝ} {A B : ℝ} (h : PL1 f A B) (y : Fin K → ℝ) :
    |f y - f 0| ≤ (A + B * l1 y) * l1 y := by
  have := h y 0
  simpa [l1_zero] using this

lemma continuous_mulVec (R : Mat K) : Continuous fun z : Fin K → ℝ => Matrix.mulVec R z := by
  unfold Matrix.mulVec dotProduct
  fun_prop

/-- Pointwise: |f(R z) − f 0| ≤ A t + B t², t = Σ_c colsum_c |z_c|. -/
lemma pw_growth {f : (Fin K → ℝ) → ℝ} {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (h : PL1 f A B) (R : Mat K)
    (z : Fin K → ℝ) :
    |f (Matrix.mulVec R z) - f 0| ≤ A * tz (colsum R) z + B * tz (colsum R) z ^ 2 := by
  have h1 := h.growth (Matrix.mulVec R z)
  have h2 := l1_mulVec_le R z
  have h3 := l1_nonneg (Matrix.mulVec R z)
  refine h1.trans ?_
  calc (A + B * l1 (Matrix.mulVec R z)) * l1 (Matrix.mulVec R z)
      ≤ (A + B * tz (colsum R) z) * tz (colsum R) z := by
        apply mul_le_mul _ h2 h3 (by have := tz_nonneg (colsum_nonneg R) z; positivity)
        have := mul_le_mul_of_nonneg_left h2 hB
        linarith
    _ = A * tz (colsum R) z + B * tz (colsum R) z ^ 2 := by ring

theorem memLp_comp {f : (Fin K → ℝ) → ℝ} {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (h : PL1 f A B)
    (hc : Continuous f) (R : Mat K) : MemLp (fun z => f (Matrix.mulVec R z)) 2 (stdK K) := by
  have hm : Continuous fun z => f (Matrix.mulVec R z) := hc.comp (continuous_mulVec R)
  rw [memLp_two_iff_integrable_sq hm.aestronglyMeasurable]
  set t := tz (colsum R) with ht
  have hα := colsum_nonneg R
  have hb : Integrable (fun z => 3 * (f 0) ^ 2 + 3 * A ^ 2 * t z ^ 2 + 3 * B ^ 2 * t z ^ 4) (stdK K) :=
    ((integrable_const _).add ((integrable_tz_pow hα 2 (by norm_num)).const_mul _)).add
      ((integrable_tz_pow hα 4 (by norm_num)).const_mul _)
  refine Integrable.mono' hb (hm.pow 2).aestronglyMeasurable (Filter.Eventually.of_forall fun z => ?_)
  have hg := pw_growth hA hB h R z
  have ht0 := tz_nonneg hα z
  rw [Real.norm_eq_abs, abs_pow, sq_abs]
  have h1 : |f (Matrix.mulVec R z)| ≤ |f 0| + (A * t z + B * t z ^ 2) := by
    have := abs_sub_abs_le_abs_sub (f (Matrix.mulVec R z)) (f 0)
    linarith
  have h2 : f (Matrix.mulVec R z) ^ 2 ≤ (|f 0| + (A * t z + B * t z ^ 2)) ^ 2 := by
    rw [← sq_abs (f (Matrix.mulVec R z))]
    exact pow_le_pow_left₀ (abs_nonneg _) h1 2
  have h3 : (|f 0| + (A * t z + B * t z ^ 2)) ^ 2
      ≤ 3 * (f 0) ^ 2 + 3 * (A * t z) ^ 2 + 3 * (B * t z ^ 2) ^ 2 := by
    nlinarith [sq_nonneg (|f 0| - A * t z), sq_nonneg (|f 0| - B * t z ^ 2),
      sq_nonneg (A * t z - B * t z ^ 2), sq_abs (f 0)]
  refine h2.trans (h3.trans (le_of_eq ?_))
  ring

theorem pl1_var {f : (Fin K → ℝ) → ℝ} {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (h : PL1 f A B)
    (hc : Continuous f) (R : Mat K) :
    Var[fun z => f (Matrix.mulVec R z); stdK K] ≤ 2 * A ^ 2 * l1sum R ^ 2 + 6 * B ^ 2 * l1sum R ^ 4 := by
  have hm : Continuous fun z => f (Matrix.mulVec R z) := hc.comp (continuous_mulVec R)
  have hL2 := memLp_comp hA hB h hc R
  rw [← variance_sub_const hm.aestronglyMeasurable (f 0)]
  have hm' : Continuous fun z => f (Matrix.mulVec R z) - f 0 := hm.sub continuous_const
  refine (variance_le_expectation_sq hm'.aestronglyMeasurable).trans ?_
  set t := tz (colsum R) with ht
  have hα := colsum_nonneg R
  have hi : Integrable (fun z => (f (Matrix.mulVec R z) - f 0) ^ 2) (stdK K) :=
    (hL2.sub (memLp_const (f 0))).integrable_sq
  have hb : Integrable (fun z => 2 * A ^ 2 * t z ^ 2 + 2 * B ^ 2 * t z ^ 4) (stdK K) :=
    ((integrable_tz_pow hα 2 (by norm_num)).const_mul _).add ((integrable_tz_pow hα 4 (by norm_num)).const_mul _)
  calc ∫ z, ((fun z => f (Matrix.mulVec R z) - f 0) ^ 2) z ∂(stdK K)
      = ∫ z, (f (Matrix.mulVec R z) - f 0) ^ 2 ∂(stdK K) := rfl
    _ ≤ ∫ z, (2 * A ^ 2 * t z ^ 2 + 2 * B ^ 2 * t z ^ 4) ∂(stdK K) := by
        refine integral_mono hi hb fun z => ?_
        have hg := pw_growth hA hB h R z
        have ht0 := tz_nonneg hα z
        have h2 : (f (Matrix.mulVec R z) - f 0) ^ 2 ≤ (A * t z + B * t z ^ 2) ^ 2 := by
          rw [← sq_abs (f (Matrix.mulVec R z) - f 0)]
          exact pow_le_pow_left₀ (abs_nonneg _) hg 2
        have h3 : (A * t z + B * t z ^ 2) ^ 2 ≤ 2 * (A * t z) ^ 2 + 2 * (B * t z ^ 2) ^ 2 := by
          nlinarith [sq_nonneg (A * t z - B * t z ^ 2)]
        refine h2.trans (h3.trans (le_of_eq ?_))
        ring
    _ = 2 * A ^ 2 * ∫ z, t z ^ 2 ∂(stdK K) + 2 * B ^ 2 * ∫ z, t z ^ 4 ∂(stdK K) := by
        rw [integral_add ((integrable_tz_pow hα 2 (by norm_num)).const_mul _)
          ((integrable_tz_pow hα 4 (by norm_num)).const_mul _), integral_const_mul, integral_const_mul]
    _ ≤ 2 * A ^ 2 * (∑ c, colsum R c) ^ 2 + 2 * B ^ 2 * (3 * (∑ c, colsum R c) ^ 4) := by
        have h2 := integral_tz_sq_le hα
        have h4 := integral_tz_four_le hα
        have e2 := mul_le_mul_of_nonneg_left h2 (by positivity : (0 : ℝ) ≤ 2 * A ^ 2)
        have e4 := mul_le_mul_of_nonneg_left h4 (by positivity : (0 : ℝ) ≤ 2 * B ^ 2)
        linarith
    _ = 2 * A ^ 2 * l1sum R ^ 2 + 6 * B ^ 2 * l1sum R ^ 4 := by
        rw [l1sum_eq]
        ring

theorem pl1_diff {f : (Fin K → ℝ) → ℝ} {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (h : PL1 f A B)
    (hc : Continuous f) (RG RS : Mat K) :
    |∫ z, f (Matrix.mulVec RG z) ∂(stdK K) - ∫ z, f (Matrix.mulVec RS z) ∂(stdK K)|
      ≤ (A + 2 * B * l1sum RS) * l1sum (RG - RS) + B * l1sum (RG - RS) ^ 2 := by
  set X := RG - RS with hX
  set tS := tz (colsum RS) with htS
  set tX := tz (colsum X) with htX
  have hαS := colsum_nonneg RS
  have hαX := colsum_nonneg X
  have iG := (memLp_comp hA hB h hc RG).integrable one_le_two
  have iS := (memLp_comp hA hB h hc RS).integrable one_le_two
  have iX1 : Integrable tX (stdK K) := by simpa using integrable_tz_pow hαX 1 le_rfl
  have iX2 : Integrable (fun z => tX z ^ 2) (stdK K) := integrable_tz_pow hαX 2 (by norm_num)
  have iSX : Integrable (fun z => tS z * tX z) (stdK K) := integrable_tz_mul hαS hαX
  have hb : Integrable (fun z => A * tX z + 2 * B * (tS z * tX z) + B * tX z ^ 2) (stdK K) :=
    ((iX1.const_mul A).add (iSX.const_mul (2 * B))).add (iX2.const_mul B)
  -- pointwise bound
  have hpw : ∀ z, |f (Matrix.mulVec RG z) - f (Matrix.mulVec RS z)|
      ≤ A * tX z + 2 * B * (tS z * tX z) + B * tX z ^ 2 := by
    intro z
    have h1 := h (Matrix.mulVec RG z) (Matrix.mulVec RS z)
    have hsub : Matrix.mulVec RG z - Matrix.mulVec RS z = Matrix.mulVec X z := by
      rw [hX, Matrix.sub_mulVec]
    rw [hsub] at h1
    have hlS := l1_mulVec_le RS z
    have hlX := l1_mulVec_le X z
    have hlG : l1 (Matrix.mulVec RG z) ≤ tS z + tX z := by
      have := l1_sub_le (Matrix.mulVec RG z) (Matrix.mulVec RS z)
      rw [hsub] at this
      linarith
    have hl0 := l1_nonneg (Matrix.mulVec X z)
    have hS0 := tz_nonneg hαS z
    have hX0 := tz_nonneg hαX z
    refine h1.trans ?_
    calc (A + B * (l1 (Matrix.mulVec RG z) + l1 (Matrix.mulVec RS z))) * l1 (Matrix.mulVec X z)
        ≤ (A + B * (2 * tS z + tX z)) * tX z := by
          apply mul_le_mul _ hlX hl0 (by positivity)
          have : l1 (Matrix.mulVec RG z) + l1 (Matrix.mulVec RS z) ≤ 2 * tS z + tX z := by linarith
          have := mul_le_mul_of_nonneg_left this hB
          linarith
      _ = A * tX z + 2 * B * (tS z * tX z) + B * tX z ^ 2 := by ring
  calc |∫ z, f (Matrix.mulVec RG z) ∂(stdK K) - ∫ z, f (Matrix.mulVec RS z) ∂(stdK K)|
      = |∫ z, (f (Matrix.mulVec RG z) - f (Matrix.mulVec RS z)) ∂(stdK K)| := by
        rw [integral_sub iG iS]
    _ ≤ ∫ z, |f (Matrix.mulVec RG z) - f (Matrix.mulVec RS z)| ∂(stdK K) := abs_integral_le_integral_abs
    _ ≤ ∫ z, (A * tX z + 2 * B * (tS z * tX z) + B * tX z ^ 2) ∂(stdK K) :=
        integral_mono (iG.sub iS).abs hb hpw
    _ = A * ∫ z, tX z ∂(stdK K) + 2 * B * ∫ z, tS z * tX z ∂(stdK K) + B * ∫ z, tX z ^ 2 ∂(stdK K) := by
        have hF : Integrable (fun z => A * tX z + 2 * B * (tS z * tX z)) (stdK K) :=
          (iX1.const_mul A).add (iSX.const_mul (2 * B))
        have hG : Integrable (fun z => B * tX z ^ 2) (stdK K) := iX2.const_mul B
        rw [integral_add (f := fun z => A * tX z + 2 * B * (tS z * tX z)) (g := fun z => B * tX z ^ 2) hF hG,
          integral_add (f := fun z => A * tX z) (g := fun z => 2 * B * (tS z * tX z))
            (iX1.const_mul A) (iSX.const_mul (2 * B)),
          integral_const_mul, integral_const_mul, integral_const_mul]
    _ ≤ A * l1sum X + 2 * B * (l1sum RS * l1sum X) + B * l1sum X ^ 2 := by
        have e1 : ∫ z, tX z ∂(stdK K) ≤ l1sum X := by
          rw [l1sum_eq]
          exact integral_tz_le hαX
        have e2 : ∫ z, tS z * tX z ∂(stdK K) ≤ l1sum RS * l1sum X := by
          rw [l1sum_eq RS, l1sum_eq X]
          exact integral_tz_mul_le hαS hαX
        have e3 : ∫ z, tX z ^ 2 ∂(stdK K) ≤ l1sum X ^ 2 := by
          rw [l1sum_eq]
          exact integral_tz_sq_le hαX
        have h1 := mul_le_mul_of_nonneg_left e1 hA
        have h2 := mul_le_mul_of_nonneg_left e2 (by positivity : (0 : ℝ) ≤ 2 * B)
        have h3 := mul_le_mul_of_nonneg_left e3 hB
        linarith
    _ = (A + 2 * B * l1sum RS) * l1sum X + B * l1sum X ^ 2 := by ring

end TensorEngine.RatesPair
