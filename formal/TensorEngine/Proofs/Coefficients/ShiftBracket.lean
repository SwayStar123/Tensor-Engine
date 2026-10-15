/- Pointwise ingredients for the all-step smooth readout bracket.  Both SiLU' and GELU' are
   complementary under reflection, are at least 1/2 on the nonnegative half-line, and are at
   most 5/4.  The final lemma isolates the algebra after pairing the outer Gaussian at s and
   -s: if the two inner shifted-Gaussian averages lie in [1/2, 5/4], the paired contribution
   is at least 1/8. -/
import TensorEngine.Proofs.Coefficients.ActSups
import TensorEngine.Proofs.ActLower.Gaussian

namespace TensorEngine.Coefficients

open Ops
open MeasureTheory ProbabilityTheory

lemma siluD_neg (x : ℝ) : siluVjp 1 (-x) = 1 - siluVjp 1 x := by
  rw [siluVjp_real, siluVjp_real, Real.sigmoid_neg]
  ring

lemma siluD_ge_half {x : ℝ} (hx : 0 ≤ x) : 1 / 2 ≤ siluVjp 1 x := by
  rw [siluVjp_real]
  have hs0 : 1 / 2 ≤ Real.sigmoid x := by
    simpa [Real.sigmoid_zero] using Real.sigmoid_monotone hx
  have hs1 := Real.sigmoid_lt_one x
  have hterm : 0 ≤ x * (1 - Real.sigmoid x) := mul_nonneg hx (by linarith)
  nlinarith [Real.sigmoid_pos x]

lemma siluD_le_five_quarters (x : ℝ) : siluVjp 1 x ≤ 5 / 4 :=
  le_trans (le_abs_self _) (silu_sups.2.1 x)

lemma geluD_neg (x : ℝ) : geluVjp 1 (-x) = 1 - geluVjp 1 x := by
  simp only [Gelu.geluVjp_one, Gelu.geluD_neg]

lemma geluD_ge_half {x : ℝ} (hx : 0 ≤ x) : 1 / 2 ≤ geluVjp 1 x := by
  rw [Gelu.geluVjp_one]
  unfold Gelu.geluD
  have hc : 1 / 2 ≤ normCdf x := by
    rw [← Gelu.normCdf_zero]
    exact Gelu.strictMono_normCdf.monotone hx
  nlinarith [Gelu.normPdf_nonneg x]

lemma geluD_le_five_quarters (x : ℝ) : geluVjp 1 x ≤ 5 / 4 := by
  rw [Gelu.geluVjp_one]
  exact Gelu.geluD_le x

/-- A Gaussian density centred on the nonnegative half-line puts at least as much
mass at `x` as at `-x`, for `x ≥ 0`. -/
lemma gaussianPDFReal_reflect_le {a x : ℝ} {v : NNReal} (ha : 0 ≤ a) (hx : 0 ≤ x) :
    gaussianPDFReal a v (-x) ≤ gaussianPDFReal a v x := by
  by_cases hv : v = 0
  · simp [gaussianPDFReal, hv]
  · have hvp : 0 < (v : ℝ) := NNReal.coe_pos.2 (pos_iff_ne_zero.2 hv)
    simp only [gaussianPDFReal]
    refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (by positivity)
    apply div_le_div_of_nonneg_right _ (by positivity)
    nlinarith [mul_nonneg ha hx]

/-- Algebraic core of the reflection argument.  Here `d` is the derivative at `s ≥ 0`,
`A` is the conditional average at the shift using `d`, and `C` is the one using `1 - d`.
The expression is exactly the sum of the contributions at `s` and `-s`. -/
theorem reflected_shift_pair_lower {d A C : ℝ}
    (hd0 : 1 / 2 ≤ d) (hA0 : 1 / 2 ≤ A)
    (hC0 : 1 / 2 ≤ C) (hC1 : C ≤ 5 / 4) :
    1 / 8 ≤ d * A + (1 - d) * (1 - C) := by
  rcases le_total d 1 with hd | hd
  · have hfirst : d / 2 ≤ d * A := by
      nlinarith
    have hsecond : -(1 - d) / 4 ≤ (1 - d) * (1 - C) := by
      nlinarith
    nlinarith
  · have hfirst : d / 2 ≤ d * A := by
      nlinarith
    have hsecond : (1 - d) / 2 ≤ (1 - d) * (1 - C) := by
      nlinarith
    nlinarith

end TensorEngine.Coefficients

namespace TensorEngine.Coefficients

open MeasureTheory ProbabilityTheory

theorem gaussianAverage_ge_half_zero (D : ℝ → ℝ) (a : ℝ) (v : NNReal)
    (hD : Measurable D) (hneg : ∀ x, D (-x) = 1 - D x)
    (hpos : ∀ x, 0 ≤ x → 1 / 2 ≤ D x) (M : ℝ) (hbound : ∀ x, |D x| ≤ M)
    (ha : 0 ≤ a) : 1 / 2 ≤ ∫ x, D x ∂(gaussianReal a v) := by
  by_cases hv : v = 0
  · subst v
    simpa using hpos a ha
  · rw [integral_gaussianReal_eq_integral_smul hv]
    simp only [smul_eq_mul]
    have hpdf : Integrable (gaussianPDFReal a v) := integrable_gaussianPDFReal a v
    have hDb : ∀ x, |D x - 1 / 2| ≤ M + 1 / 2 := by
      intro x
      calc
        |D x - 1 / 2| ≤ |D x| + |(1 / 2 : ℝ)| := abs_sub _ _
        _ ≤ M + 1 / 2 := by simpa using add_le_add (hbound x) (le_refl (1 / 2 : ℝ))
    have hg : Integrable (fun x => (D x - 1 / 2) * gaussianPDFReal a v x) := by
      refine Integrable.mono' (hpdf.const_mul (M + 1 / 2)) (by fun_prop) ?_
      filter_upwards with x
      rw [norm_mul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (gaussianPDFReal_nonneg a v x)]
      exact mul_le_mul_of_nonneg_right (hDb x) (gaussianPDFReal_nonneg a v x)
    have hsplit : (∫ x, (D x - 1 / 2) * gaussianPDFReal a v x) =
        (∫ x in Set.Iic 0, (D x - 1 / 2) * gaussianPDFReal a v x) +
        (∫ x in Set.Ioi 0, (D x - 1 / 2) * gaussianPDFReal a v x) := by
      calc
        _ = ∫ x in Set.Iic 0 ∪ Set.Ioi 0, (D x - 1 / 2) * gaussianPDFReal a v x := by
          rw [Set.Iic_union_Ioi, Measure.restrict_univ]
        _ = _ := by
          simpa only using setIntegral_union (μ := volume) (s := Set.Iic (0 : ℝ)) (t := Set.Ioi 0)
            (Set.Iic_disjoint_Ioi le_rfl) measurableSet_Ioi hg.integrableOn hg.integrableOn
    have hnonneg : 0 ≤ ∫ x, (D x - 1 / 2) * gaussianPDFReal a v x := by
      rw [hsplit]
      have hn := integral_comp_neg_Ioi 0 (fun x => (D x - 1 / 2) * gaussianPDFReal a v x)
      rw [neg_zero] at hn
      calc
        0 ≤ (∫ x in Set.Ioi 0, (D (-x) - 1 / 2) * gaussianPDFReal a v (-x)) +
            (∫ x in Set.Ioi 0, (D x - 1 / 2) * gaussianPDFReal a v x) := by
          rw [← integral_add (hg.comp_neg.integrableOn) hg.integrableOn]
          refine integral_nonneg_of_ae ?_
          filter_upwards [ae_restrict_mem measurableSet_Ioi] with x hx
          change (0 : ℝ) ≤ (D (-x) - 1 / 2) * gaussianPDFReal a v (-x) +
            (D x - 1 / 2) * gaussianPDFReal a v x
          have hx0 : 0 ≤ x := le_of_lt hx
          have hDp : 0 ≤ D x - 1 / 2 := sub_nonneg.mpr (hpos x hx0)
          have hp := gaussianPDFReal_reflect_le (v := v) ha hx0
          rw [hneg]
          have hprod : (0 : ℝ) ≤ (D x - 1 / 2) *
              (gaussianPDFReal a v x - gaussianPDFReal a v (-x)) :=
            mul_nonneg hDp (sub_nonneg.mpr hp)
          nlinarith
        _ = _ := by rw [hn]
    have hmass : ∫ x, gaussianPDFReal a v x = 1 := integral_gaussianPDFReal_eq_one a hv
    have hDi : Integrable (fun x => D x * gaussianPDFReal a v x) := by
      refine Integrable.mono' (hpdf.const_mul M) (by fun_prop) ?_
      filter_upwards with x
      rw [norm_mul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (gaussianPDFReal_nonneg a v x)]
      exact mul_le_mul_of_nonneg_right (hbound x) (gaussianPDFReal_nonneg a v x)
    have heq : (∫ x, D x * gaussianPDFReal a v x) - 1 / 2 =
        ∫ x, (D x - 1 / 2) * gaussianPDFReal a v x := by
      calc
        _ = (∫ x, D x * gaussianPDFReal a v x) - 1 / 2 * (∫ x, gaussianPDFReal a v x) := by rw [hmass]; ring
        _ = ∫ x, D x * gaussianPDFReal a v x - (1 / 2) * gaussianPDFReal a v x := by
          rw [integral_sub hDi (hpdf.const_mul (1 / 2)), integral_const_mul]
        _ = _ := by apply integral_congr_ae; filter_upwards with x; ring
    have hcomm : (∫ x, gaussianPDFReal a v x * D x) = ∫ x, D x * gaussianPDFReal a v x := by
      apply integral_congr_ae
      filter_upwards with x
      ring
    rw [hcomm]
    linarith

end TensorEngine.Coefficients

namespace TensorEngine.Coefficients

open MeasureTheory ProbabilityTheory

lemma shiftedGaussianAverage_ge_half (D : ℝ → ℝ) (s k : ℝ) (v : NNReal)
    (hD : Measurable D) (hneg : ∀ x, D (-x) = 1 - D x)
    (hpos : ∀ x, 0 ≤ x → 1 / 2 ≤ D x) (M : ℝ) (hbound : ∀ x, |D x| ≤ M)
    (hs : 0 ≤ s) :
    1 / 2 ≤ ∫ u, D (s - k * u) ∂(gaussianReal 0 v) := by
  let w : NNReal := .mk ((-k) ^ 2) (sq_nonneg _) * v
  have hm : (gaussianReal 0 v).map (fun u => s + (-k) * u) = gaussianReal s w := by
    rw [show (fun u : ℝ => s + (-k) * u) = (fun x => s + x) ∘ (fun u => (-k) * u) by funext u; simp]
    rw [← Measure.map_map (by fun_prop) (by fun_prop), gaussianReal_map_const_mul,
      gaussianReal_map_const_add]
    simp [w]
  have hi := integral_map (μ := gaussianReal 0 v) (φ := fun u => s + (-k) * u) (f := D)
    (by fun_prop) hD.aestronglyMeasurable
  rw [hm] at hi
  have hi' : (∫ u, D (s - k * u) ∂(gaussianReal 0 v)) = ∫ x, D x ∂(gaussianReal s w) := by
    calc
      _ = ∫ u, D (s + -k * u) ∂(gaussianReal 0 v) := by
        apply integral_congr_ae
        filter_upwards with u
        congr 1
        ring
      _ = _ := hi.symm
  rw [hi']
  exact gaussianAverage_ge_half_zero D s w hD hneg hpos M hbound hs

end TensorEngine.Coefficients
