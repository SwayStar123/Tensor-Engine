/- Pointwise ingredients for the all-step smooth readout bracket.  Both SiLU' and GELU' are
   complementary under reflection, are at least 1/2 on the nonnegative half-line, and are at
   most 5/4.  The final lemma isolates the algebra after pairing the outer Gaussian at s and
   -s: if the two inner shifted-Gaussian averages lie in [1/2, 5/4], the paired contribution
   is at least 1/8. -/
import TensorEngine.Proofs.Coefficients.ActSups
import TensorEngine.Proofs.ActLower.Gaussian
import Mathlib.MeasureTheory.Integral.Prod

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

namespace TensorEngine.Coefficients

open MeasureTheory ProbabilityTheory

private lemma shiftedAverage_integrable (D : ℝ → ℝ) (s k : ℝ) (v : NNReal)
    (hD : Measurable D) (hbound : ∀ x, |D x| ≤ 5 / 4) :
    Integrable (fun u => D (s - k * u)) (gaussianReal 0 v) := by
  refine Integrable.mono' (integrable_const (μ := gaussianReal 0 v) (c := (5 / 4 : ℝ)))
    (hD.comp (by fun_prop)).aestronglyMeasurable ?_
  filter_upwards with u
  simpa using hbound (s - k * u)

private lemma shiftedAverage_le (D : ℝ → ℝ) (s k : ℝ) (v : NNReal)
    (hD : Measurable D) (hbound : ∀ x, |D x| ≤ 5 / 4) :
    (∫ u, D (s - k * u) ∂(gaussianReal 0 v)) ≤ 5 / 4 := by
  have hc : (∫ _ : ℝ, (5 / 4 : ℝ) ∂(gaussianReal 0 v)) = 5 / 4 := by simp
  rw [← hc]
  exact integral_mono_ae (shiftedAverage_integrable D s k v hD hbound) (integrable_const _)
    (Filter.Eventually.of_forall fun u => le_trans (le_abs_self _) (hbound _))

private lemma shiftedAverage_reflect (D : ℝ → ℝ) (s k : ℝ) (v : NNReal)
    (hD : Measurable D) (hneg : ∀ x, D (-x) = 1 - D x)
    (hbound : ∀ x, |D x| ≤ 5 / 4) :
    (∫ u, D (-s - k * u) ∂(gaussianReal 0 v)) =
      1 - ∫ u, D (s + k * u) ∂(gaussianReal 0 v) := by
  have heq : (fun u : ℝ => D (-s - k * u)) = fun u => 1 - D (s + k * u) := by
    funext u
    rw [show -s - k * u = -(s + k * u) by ring, hneg]
  rw [heq]
  have hi : Integrable (fun u => D (s + k * u)) (gaussianReal 0 v) := by
    convert shiftedAverage_integrable D s (-k) v hD hbound using 1
    ring_nf
  rw [integral_sub (integrable_const 1) hi]
  simp

/-- For any derivative with the reflection and half-line bounds of the executed
SiLU and exact GELU derivatives, the two-Gaussian smooth-readout bracket is
uniformly positive at every nonnegative step size and at zero variance. -/
theorem smoothReadoutBracket_lower (D : ℝ → ℝ) (c : ℝ) (σ τ : NNReal)
    (hD : Measurable D) (hneg : ∀ x, D (-x) = 1 - D x)
    (hpos : ∀ x, 0 ≤ x → 1 / 2 ≤ D x) (hbound : ∀ x, |D x| ≤ 5 / 4) :
    1 / 16 ≤ ∫ s, D s * (∫ u, D (s - c * D s * u) ∂(gaussianReal 0 τ))
      ∂(gaussianReal 0 σ) := by
  let g : ℝ → ℝ := fun s => ∫ u, D (s - c * D s * u) ∂(gaussianReal 0 τ)
  have hg_meas : Measurable g := by
    exact ((hD.comp (by fun_prop : Measurable (fun p : ℝ × ℝ => p.1 - c * D p.1 * p.2))).stronglyMeasurable.integral_prod_right').measurable
  have hg_bound : ∀ s, |g s| ≤ 5 / 4 := by
    intro s
    rw [show |g s| = ‖∫ u, D (s - c * D s * u) ∂(gaussianReal 0 τ)‖ by rfl]
    calc
      _ ≤ ∫ u, ‖D (s - c * D s * u)‖ ∂(gaussianReal 0 τ) := norm_integral_le_integral_norm _
      _ ≤ 5 / 4 := by
        have hc : (∫ _ : ℝ, (5 / 4 : ℝ) ∂(gaussianReal 0 τ)) = 5 / 4 := by simp
        rw [← hc]
        exact integral_mono_ae
          ((shiftedAverage_integrable D s (c * D s) τ hD hbound).norm)
          (integrable_const _) (Filter.Eventually.of_forall fun u => hbound _)
  let f : ℝ → ℝ := fun s => D s * g s
  have hf_meas : Measurable f := hD.mul hg_meas
  have hf_int : Integrable f (gaussianReal 0 σ) := by
    refine Integrable.mono' (integrable_const (μ := gaussianReal 0 σ) (c := (25 / 16 : ℝ)))
      hf_meas.aestronglyMeasurable ?_
    filter_upwards with s
    rw [norm_mul, Real.norm_eq_abs, Real.norm_eq_abs]
    nlinarith [abs_nonneg (D s), abs_nonneg (g s), hbound s, hg_bound s]
  rw [show (∫ s, D s * (∫ u, D (s - c * D s * u) ∂(gaussianReal 0 τ)) ∂(gaussianReal 0 σ)) =
      ∫ s, f s ∂(gaussianReal 0 σ) by rfl,
    TensorEngine.ActLower.integral_symmetrize σ f hf_meas hf_int]
  have hpair : ∀ s, 1 / 8 ≤ f s + f (-s) := by
    intro s
    wlog hs : 0 ≤ s generalizing s
    · have := this (-s) (by linarith)
      simpa [add_comm] using this
    have hA0 : 1 / 2 ≤ g s :=
      shiftedGaussianAverage_ge_half D s (c * D s) τ hD hneg hpos (5 / 4) hbound hs
    let C := ∫ u, D (s + c * D (-s) * u) ∂(gaussianReal 0 τ)
    have hC0 : 1 / 2 ≤ C := by
      simpa [C] using shiftedGaussianAverage_ge_half D s (-c * D (-s)) τ hD hneg hpos (5 / 4) hbound hs
    have hC1 : C ≤ 5 / 4 := by
      simpa [C] using shiftedAverage_le D s (-c * D (-s)) τ hD hbound
    have hgneg : g (-s) = 1 - C := by
      exact shiftedAverage_reflect D s (c * D (-s)) τ hD hneg hbound
    change 1 / 8 ≤ D s * g s + D (-s) * g (-s)
    rw [hneg, hgneg]
    exact reflected_shift_pair_lower (hpos s hs) hA0 hC0 hC1
  have hi : 1 / 8 ≤ ∫ s, (f s + f (-s)) ∂(gaussianReal 0 σ) := by
    have hc : (∫ _ : ℝ, (1 / 8 : ℝ) ∂(gaussianReal 0 σ)) = 1 / 8 := by simp
    rw [← hc]
    exact integral_mono_ae (integrable_const _) (hf_int.add (by
      refine Integrable.mono' (integrable_const (μ := gaussianReal 0 σ) (c := (25 / 16 : ℝ)))
        (hf_meas.comp measurable_neg).aestronglyMeasurable ?_
      filter_upwards with s
      change |D (-s) * g (-s)| ≤ 25 / 16
      rw [abs_mul]
      nlinarith [abs_nonneg (D (-s)), abs_nonneg (g (-s)), hbound (-s), hg_bound (-s)])) (Filter.Eventually.of_forall hpair)
  linarith

theorem smoothReadoutBracket_prod_lower (D : ℝ → ℝ) (c : ℝ) (σ τ : NNReal)
    (hD : Measurable D) (hneg : ∀ x, D (-x) = 1 - D x)
    (hpos : ∀ x, 0 ≤ x → 1 / 2 ≤ D x) (hbound : ∀ x, |D x| ≤ 5 / 4) :
    1 / 16 ≤ ∫ p : ℝ × ℝ, D p.1 * D (p.1 - c * D p.1 * p.2)
      ∂(gaussianReal 0 σ).prod (gaussianReal 0 τ) := by
  have hi : Integrable (fun p : ℝ × ℝ => D p.1 * D (p.1 - c * D p.1 * p.2))
      ((gaussianReal 0 σ).prod (gaussianReal 0 τ)) := by
    refine Integrable.mono' (integrable_const (μ := (gaussianReal 0 σ).prod (gaussianReal 0 τ))
      (c := (25 / 16 : ℝ))) (hD.comp measurable_fst |>.mul
        (hD.comp (by fun_prop))).aestronglyMeasurable ?_
    filter_upwards with p
    rw [norm_mul, Real.norm_eq_abs, Real.norm_eq_abs]
    nlinarith [abs_nonneg (D p.1), abs_nonneg (D (p.1 - c * D p.1 * p.2)),
      hbound p.1, hbound (p.1 - c * D p.1 * p.2)]
  rw [integral_prod _ hi]
  simp_rw [integral_const_mul]
  exact smoothReadoutBracket_lower D c σ τ hD hneg hpos hbound

 theorem silu_readout_bracket_lower (c : ℝ) (σ τ : NNReal) :
    1 / 16 ≤ ∫ p : ℝ × ℝ, Ops.siluVjp 1 p.1 * Ops.siluVjp 1 (p.1 - c * Ops.siluVjp 1 p.1 * p.2)
      ∂(gaussianReal 0 σ).prod (gaussianReal 0 τ) := by
  exact smoothReadoutBracket_prod_lower _ c σ τ (by
      have heq : Ops.siluVjp 1 = fun x : ℝ => Real.sigmoid x * (1 + x * (1 - Real.sigmoid x)) := by
        funext x
        rw [Ops.siluVjp_real]
        ring
      rw [heq]
      fun_prop) siluD_neg
    (fun _ => siluD_ge_half) (fun x => silu_sups.2.1 x)

 theorem gelu_readout_bracket_lower (c : ℝ) (σ τ : NNReal) :
    1 / 16 ≤ ∫ p : ℝ × ℝ, Ops.geluVjp 1 p.1 * Ops.geluVjp 1 (p.1 - c * Ops.geluVjp 1 p.1 * p.2)
      ∂(gaussianReal 0 σ).prod (gaussianReal 0 τ) := by
  exact smoothReadoutBracket_prod_lower _ c σ τ (by
      have heq : Ops.geluVjp 1 = Gelu.geluD := by
        funext x
        rw [Gelu.geluVjp_one]
      rw [heq]
      exact Gelu.measurable_geluD) geluD_neg
    (fun _ => geluD_ge_half) (fun x => gelu_sups.2.1 x)


end TensorEngine.Coefficients
