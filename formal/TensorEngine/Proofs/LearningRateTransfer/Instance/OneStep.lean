import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.SpecialFunctions.Artanh
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Integral.IntegralEqImproper
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.Topology.Order.IntermediateValue
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.General.X.MlpTDefs

/-! One-step tanh integrals for the engine's μP SGD program; the TP-law identification remains open. -/

open MeasureTheory ProbabilityTheory
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

/-- The standard Gaussian used by the program's initialization. -/
abbrev γ : Measure ℝ := gaussianReal 0 1

/-- The actual derivative of the tanh activation. -/
def d (x : ℝ) : ℝ := 1 - Real.tanh x ^ 2

lemma tanh_sq_bounds (x : ℝ) : 0 ≤ Real.tanh x ^ 2 ∧ Real.tanh x ^ 2 ≤ 1 := by
  have h := Real.abs_tanh_lt_one x
  constructor
  · positivity
  · nlinarith [sq_abs (Real.tanh x), abs_nonneg (Real.tanh x)]

lemma d_bounds (x : ℝ) : 0 ≤ d x ∧ d x ≤ 1 := by
  obtain ⟨h0, h1⟩ := tanh_sq_bounds x
  constructor <;> dsimp [d] <;> linarith

lemma continuous_tanh : Continuous Real.tanh := by
  rw [show Real.tanh = (fun x => Real.sinh x / Real.cosh x) from
    funext Real.tanh_eq_sinh_div_cosh]
  exact
    Real.continuous_sinh.div Real.continuous_cosh (fun x => (Real.cosh_pos x).ne')

lemma continuous_d : Continuous d :=
  continuous_const.sub (continuous_tanh.pow 2)

lemma integrable_bounded {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsFiniteMeasure μ]
    {f : Ω → ℝ} (hf : AEStronglyMeasurable f μ) {B : ℝ} (hb : ∀ x, |f x| ≤ B) :
    Integrable f μ :=
  (integrable_const B).mono' hf (Filter.Eventually.of_forall fun x => by simpa using hb x)

lemma integrable_tanh_sq {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsFiniteMeasure μ]
    {h : Ω → ℝ} (hh : Measurable h) : Integrable (fun x => Real.tanh (h x) ^ 2) μ := by
  apply integrable_bounded (B := 1) ((continuous_tanh.measurable.comp hh).pow_const 2).aestronglyMeasurable
  intro x
  rw [abs_of_nonneg (sq_nonneg _)]
  exact (tanh_sq_bounds (h x)).2

lemma integrable_d_sq {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsFiniteMeasure μ]
    {h : Ω → ℝ} (hh : Measurable h) : Integrable (fun x => d (h x) ^ 2) μ := by
  apply integrable_bounded (B := 1) ((continuous_d.measurable.comp hh).pow_const 2).aestronglyMeasurable
  intro x
  have hd := d_bounds (h x)
  change |d (h x) ^ 2| ≤ 1
  rw [abs_of_nonneg (sq_nonneg _)]
  nlinarith

/-- The first hidden layer's limiting activation variance. -/
def q : ℝ := ∫ u, Real.tanh u ^ 2 ∂γ

/-- The initial second hidden preactivation. -/
def H (z : ℝ) : ℝ := Real.sqrt q * z

/-- The initial second-layer squared derivative moment. -/
def beta : ℝ := ∫ z, d (H z) ^ 2 ∂γ

/-- The initial first-layer squared derivative moment. -/
def alpha : ℝ := ∫ u, d u ^ 2 ∂γ

/-- The initial second-layer activation variance. -/
def chi : ℝ := ∫ z, Real.tanh (H z) ^ 2 ∂γ

/-- The initial tangent coefficient in the one-step law. -/
def K : ℝ := chi + beta * (q + alpha)

lemma continuous_H : Continuous H := continuous_const.mul continuous_id

lemma moment_bounds {h : ℝ → ℝ} (hh : Measurable h) :
    0 ≤ (∫ z, Real.tanh (h z) ^ 2 ∂γ) ∧ (∫ z, Real.tanh (h z) ^ 2 ∂γ) ≤ 1 := by
  constructor
  · exact integral_nonneg fun _ => sq_nonneg _
  · calc
      _ ≤ ∫ _ : ℝ, (1 : ℝ) ∂γ :=
        integral_mono (integrable_tanh_sq hh) (integrable_const 1) fun z => (tanh_sq_bounds (h z)).2
      _ = 1 := by simp

lemma combined_moment_bounds {h : ℝ → ℝ} (hh : Measurable h) :
    3 / 4 ≤ (∫ z, Real.tanh (h z) ^ 2 ∂γ) + (∫ z, d (h z) ^ 2 ∂γ) ∧
    (∫ z, Real.tanh (h z) ^ 2 ∂γ) + (∫ z, d (h z) ^ 2 ∂γ) ≤ 1 := by
  rw [← integral_add (integrable_tanh_sq hh) (integrable_d_sq hh)]
  have hi := (integrable_tanh_sq (μ := γ) hh).add (integrable_d_sq hh)
  constructor
  · calc
      (3 / 4 : ℝ) = ∫ _ : ℝ, (3 / 4 : ℝ) ∂γ := by simp
      _ ≤ _ := integral_mono (integrable_const _) hi fun z => by
        dsimp [d]
        nlinarith [sq_nonneg (Real.tanh (h z) ^ 2 - 1 / 2)]
  · calc
      _ ≤ ∫ _ : ℝ, (1 : ℝ) ∂γ := integral_mono hi (integrable_const _) fun z => by
        obtain ⟨h0, h1⟩ := tanh_sq_bounds (h z)
        dsimp [d]
        nlinarith [mul_nonneg h0 (sub_nonneg.mpr h1)]
      _ = 1 := by simp

lemma beta_jensen : (1 - chi) ^ 2 ≤ beta := by
  have ht := integrable_tanh_sq (μ := γ) continuous_H.measurable
  have hd := integrable_d_sq (μ := γ) continuous_H.measurable
  have he : ∫ z, d (H z) ∂γ = 1 - chi := by
    rw [show (fun z => d (H z)) = (fun _ => (1 : ℝ)) - (fun z => Real.tanh (H z) ^ 2) from rfl]
    change (∫ z, 1 - Real.tanh (H z) ^ 2 ∂γ) = 1 - chi
    rw [integral_sub (integrable_const _) ht]
    simp [chi]
  have hi : Integrable (fun z => d (H z)) γ := (integrable_const 1).sub ht
  have hnon := integral_nonneg (μ := γ) (f := fun z => (d (H z) - (1 - chi)) ^ 2)
    (fun z => sq_nonneg (d (H z) - (1 - chi)))
  have hexp : (∫ z, (d (H z) - (1 - chi)) ^ 2 ∂γ) =
      beta - 2 * (1 - chi) * (1 - chi) + (1 - chi) ^ 2 := by
    have hp : (fun z => (d (H z) - (1 - chi)) ^ 2) =
        (fun z => (d (H z) ^ 2 - (2 * (1 - chi)) * d (H z)) + (1 - chi) ^ 2) := by
      funext z
      ring
    rw [hp]
    rw [integral_add (f := fun z => d (H z) ^ 2 - (2 * (1 - chi)) * d (H z))
      (hd.sub (hi.const_mul _)) (integrable_const _),
      integral_sub (f := fun z => d (H z) ^ 2) hd (hi.const_mul _), integral_const_mul, he]
    simp [beta]
  rw [hexp] at hnon
  nlinarith

/-- The source's elementary bound (34), without a numerical integration certificate. -/
theorem K_bounds : 2 / 3 ≤ K ∧ K ≤ 1 := by
  have hqa := combined_moment_bounds (h := id) measurable_id
  have hcb := combined_moment_bounds continuous_H.measurable
  have hb : 0 ≤ beta := integral_nonneg fun _ => sq_nonneg _
  have hJ := beta_jensen
  change 3 / 4 ≤ q + alpha ∧ q + alpha ≤ 1 at hqa
  change 3 / 4 ≤ chi + beta ∧ chi + beta ≤ 1 at hcb
  dsimp [K]
  constructor
  · have hm := mul_le_mul_of_nonneg_left hqa.1 hb
    nlinarith [sq_nonneg (chi - 1 / 3)]
  · have hm := mul_le_mul_of_nonneg_left hqa.2 hb
    nlinarith

lemma hasDerivAt_tanh (x : ℝ) : HasDerivAt Real.tanh (d x) x := by
  have h := (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) (Real.cosh_pos x).ne'
  have hf : (Real.sinh / Real.cosh) = Real.tanh := funext fun z => by
    rw [Pi.div_apply, Real.tanh_eq_sinh_div_cosh]
  rw [hf] at h
  convert h using 1
  dsimp [d]
  rw [Real.tanh_eq_sinh_div_cosh, div_pow]
  field_simp

lemma tanh_lipschitz (x z : ℝ) : |Real.tanh x - Real.tanh z| ≤ |x - z| := by
  have hl := lipschitzWith_of_nnnorm_deriv_le (C := 1)
    (fun x => (hasDerivAt_tanh x).differentiableAt) fun x => by
      rw [(hasDerivAt_tanh x).deriv]
      change |d x| ≤ 1
      rw [abs_of_nonneg (d_bounds x).1]
      exact (d_bounds x).2
  simpa only [Real.dist_eq, NNReal.coe_one, one_mul] using hl.dist_le_mul x z

lemma d_lipschitz (x z : ℝ) : |d x - d z| ≤ 2 * |x - z| := by
  have he : d x - d z = -(Real.tanh x - Real.tanh z) * (Real.tanh x + Real.tanh z) := by
    dsimp [d]
    ring
  rw [he, abs_mul, abs_neg]
  have hb : |Real.tanh x + Real.tanh z| ≤ 2 :=
    (abs_add_le _ _).trans (by linarith [(Real.abs_tanh_lt_one x).le, (Real.abs_tanh_lt_one z).le])
  nlinarith [mul_le_mul (tanh_lipschitz x z) hb (abs_nonneg _) (abs_nonneg (x - z))]

/-- Independent column Gaussians for the initial activation and backward signal. -/
abbrev columnLaw : Measure (ℝ × ℝ) := γ.prod γ

/-- Independent row Gaussians for the forward pair and readout weight. -/
abbrev rowLaw : Measure ((ℝ × ℝ) × ℝ) := (γ.prod γ).prod γ

/-- The first-layer preactivation after the signed step s. -/
def u (s : ℝ) (w : ℝ × ℝ) : ℝ := w.1 + s * d w.1 * (Real.sqrt beta * w.2)

/-- The updated first-layer activation. -/
def X (s : ℝ) (w : ℝ × ℝ) : ℝ := Real.tanh (u s w)

/-- The old/new first-layer activation covariance. -/
def C (s : ℝ) : ℝ := ∫ w, Real.tanh w.1 * X s w ∂columnLaw

/-- The new first-layer activation variance. -/
def Q (s : ℝ) : ℝ := ∫ w, X s w ^ 2 ∂columnLaw

/-- The derivative correlation producing the transpose correction. -/
def D (s : ℝ) : ℝ := ∫ w, d w.1 * d (u s w) ∂columnLaw

/-- Both the explicit matrix update and its transpose/reuse correction. -/
def J (s : ℝ) : ℝ := s * (C s + D s)

/-- The fresh forward Gaussian in the scalar Cholesky representation. -/
def G (s : ℝ) (w : ℝ × ℝ) : ℝ :=
  C s / q * H w.1 + Real.sqrt (Q s - C s ^ 2 / q) * w.2

/-- The second-layer preactivation with the corrected update. -/
def Hplus (s : ℝ) (w : (ℝ × ℝ) × ℝ) : ℝ := G s w.1 + J s * w.2 * d (H w.1.1)

/-- Equation (3), pending identification with the engine's TP limit. -/
def F (s : ℝ) : ℝ :=
  ∫ w, (w.2 + s * Real.tanh (H w.1.1)) * Real.tanh (Hplus s w) ∂rowLaw

/-- The coefficient in the source's Stein representation (32). -/
def A (s : ℝ) : ℝ :=
  (C s + D s) * (∫ w, d (H w.1.1) * d (Hplus s w) ∂rowLaw) +
    ∫ w, Real.tanh (H w.1.1) * Real.tanh (Hplus s w) ∂rowLaw

lemma continuous_u (s : ℝ) : Continuous (u s) :=
  continuous_fst.add ((continuous_const.mul (continuous_d.comp continuous_fst)).mul
    (continuous_const.mul continuous_snd))

lemma continuous_X (s : ℝ) : Continuous (X s) := continuous_tanh.comp (continuous_u s)

lemma continuous_G (s : ℝ) : Continuous (G s) :=
  (continuous_const.mul (continuous_H.comp continuous_fst)).add (continuous_const.mul continuous_snd)

lemma continuous_Hplus (s : ℝ) : Continuous (Hplus s) :=
  ((continuous_G s).comp continuous_fst).add
    ((continuous_const.mul continuous_snd).mul
      (continuous_d.comp (continuous_H.comp (continuous_fst.comp continuous_fst))))

lemma integrable_F (s : ℝ) :
    Integrable (fun w => (w.2 + s * Real.tanh (H w.1.1)) * Real.tanh (Hplus s w)) rowLaw := by
  have hv : Integrable (fun w : (ℝ × ℝ) × ℝ => |w.2|) rowLaw :=
    ((memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two).abs.comp_snd (γ.prod γ)
  have hc : Continuous (fun w : (ℝ × ℝ) × ℝ =>
      (w.2 + s * Real.tanh (H w.1.1)) * Real.tanh (Hplus s w)) :=
    (continuous_snd.add (continuous_const.mul
      (continuous_tanh.comp (continuous_H.comp (continuous_fst.comp continuous_fst))))).mul
        (continuous_tanh.comp (continuous_Hplus s))
  apply (hv.add (integrable_const |s|)).mono' hc.measurable.aestronglyMeasurable
  refine Filter.Eventually.of_forall fun w => ?_
  change |(w.2 + s * Real.tanh (H w.1.1)) * Real.tanh (Hplus s w)| ≤ |w.2| + |s|
  rw [abs_mul]
  calc
    _ ≤ |w.2 + s * Real.tanh (H w.1.1)| :=
      mul_le_of_le_one_right (abs_nonneg _) (Real.abs_tanh_lt_one _).le
    _ ≤ |w.2| + |s * Real.tanh (H w.1.1)| := abs_add_le _ _
    _ ≤ _ := by
      rw [abs_mul]
      exact add_le_add_right (mul_le_of_le_one_right (abs_nonneg _) (Real.abs_tanh_lt_one _).le) _

lemma integrable_C (s : ℝ) : Integrable (fun w : ℝ × ℝ => Real.tanh w.1 * X s w) columnLaw := by
  apply integrable_bounded (B := 1)
    (((continuous_tanh.comp continuous_fst).mul (continuous_X s)).measurable.aestronglyMeasurable)
  intro w
  dsimp only [Pi.mul_apply, Function.comp_apply]
  rw [abs_mul]
  exact (mul_le_mul (Real.abs_tanh_lt_one w.1).le (Real.abs_tanh_lt_one (u s w)).le
    (abs_nonneg _) (by norm_num)).trans_eq (one_mul 1)

lemma integrable_D (s : ℝ) : Integrable (fun w => d w.1 * d (u s w)) columnLaw := by
  apply integrable_bounded (B := 1)
    (((continuous_d.comp continuous_fst).mul (continuous_d.comp (continuous_u s))).measurable.aestronglyMeasurable)
  intro w
  dsimp only [Pi.mul_apply, Function.comp_apply]
  rw [abs_mul, abs_of_nonneg (d_bounds _).1, abs_of_nonneg (d_bounds _).1]
  nlinarith [(d_bounds w.1).1, (d_bounds w.1).2, (d_bounds (u s w)).1, (d_bounds (u s w)).2]

lemma C_zero : C 0 = q := by
  simp only [C, X, u, zero_mul, add_zero, ← sq]
  rw [integral_fun_fst (μ := γ) (ν := γ) (fun z : ℝ => Real.tanh z ^ 2)]
  simp [q]

lemma D_zero : D 0 = alpha := by
  simp only [D, u, zero_mul, add_zero, ← sq]
  rw [integral_fun_fst (μ := γ) (ν := γ) (fun z : ℝ => d z ^ 2)]
  simp [alpha]

lemma Q_zero : Q 0 = q := by
  simp only [Q, X, u, zero_mul, add_zero]
  rw [integral_fun_fst (μ := γ) (ν := γ) (fun z : ℝ => Real.tanh z ^ 2)]
  simp [q]

lemma C_bound (s : ℝ) : |C s| ≤ 1 := by
  apply (abs_integral_le_integral_abs).trans
  calc
    _ ≤ ∫ _ : ℝ × ℝ, (1 : ℝ) ∂columnLaw :=
      integral_mono (integrable_C s).abs (integrable_const _) fun w => by
        rw [abs_mul]
        exact (mul_le_mul (Real.abs_tanh_lt_one w.1).le (Real.abs_tanh_lt_one (u s w)).le
          (abs_nonneg _) (by norm_num)).trans_eq (one_mul 1)
    _ = 1 := by simp

lemma D_bounds (s : ℝ) : 0 ≤ D s ∧ D s ≤ 1 := by
  constructor
  · exact integral_nonneg fun w => mul_nonneg (d_bounds _).1 (d_bounds _).1
  · calc
      _ ≤ ∫ _ : ℝ × ℝ, (1 : ℝ) ∂columnLaw :=
        integral_mono (integrable_D s) (integrable_const _) fun w => by
          nlinarith [(d_bounds w.1).1, (d_bounds w.1).2, (d_bounds (u s w)).1, (d_bounds (u s w)).2]
      _ = 1 := by simp

lemma Q_bounds (s : ℝ) : 0 ≤ Q s ∧ Q s ≤ 1 := by
  constructor
  · exact integral_nonneg fun _ => sq_nonneg _
  · calc
      _ ≤ ∫ _ : ℝ × ℝ, (1 : ℝ) ∂columnLaw :=
        integral_mono (integrable_tanh_sq (continuous_u s).measurable) (integrable_const _)
          fun w => (tanh_sq_bounds (u s w)).2
      _ = 1 := by simp

lemma gaussian_sq : (∫ z : ℝ, z ^ 2 ∂γ) = 1 := by
  have h := variance_of_integral_eq_zero (μ := γ) (X := fun z : ℝ => z)
    measurable_id.aemeasurable (by simp)
  simpa using h.symm

lemma gaussian_abs_le_one : (∫ z : ℝ, |z| ∂γ) ≤ 1 := by
  have hi := (memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two
  have hs : Integrable (fun z : ℝ => z ^ 2) γ := (memLp_id_gaussianReal 2).integrable_sq
  calc
    _ ≤ ∫ z : ℝ, (z ^ 2 + 1) / 2 ∂γ :=
      integral_mono hi.abs ((hs.add (integrable_const _)).div_const 2) fun z => by
        change |z| ≤ (z ^ 2 + 1) / 2
        nlinarith [sq_nonneg (|z| - 1), sq_abs z]
    _ = 1 := by
      rw [integral_div, integral_add hs (integrable_const _), gaussian_sq]
      simp

lemma sqrt_beta_bounds : 0 ≤ Real.sqrt beta ∧ Real.sqrt beta ≤ 1 := by
  have hb : beta ≤ 1 := by
    calc
      _ ≤ ∫ _ : ℝ, (1 : ℝ) ∂γ :=
        integral_mono (integrable_d_sq continuous_H.measurable) (integrable_const _) fun z => by
          nlinarith [(d_bounds (H z)).1, (d_bounds (H z)).2]
      _ = 1 := by simp
  exact ⟨Real.sqrt_nonneg _, (Real.sqrt_le_sqrt hb).trans_eq Real.sqrt_one⟩

lemma integrable_abs_B : Integrable (fun w : ℝ × ℝ => |Real.sqrt beta * w.2|) columnLaw :=
  (((memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two).const_mul _).abs.comp_snd γ

lemma mean_abs_B_le_one : (∫ w : ℝ × ℝ, |Real.sqrt beta * w.2| ∂columnLaw) ≤ 1 := by
  rw [integral_fun_snd (μ := γ) (ν := γ) (fun z : ℝ => |Real.sqrt beta * z|)]
  simp only [probReal_univ, one_smul]
  simp_rw [abs_mul, abs_of_nonneg sqrt_beta_bounds.1]
  rw [integral_const_mul]
  nlinarith [gaussian_abs_le_one, integral_nonneg (μ := γ) (f := fun z : ℝ => |z|) (fun z => abs_nonneg z),
    sqrt_beta_bounds.1, sqrt_beta_bounds.2]

lemma u_difference (s t : ℝ) (w : ℝ × ℝ) :
    |u s w - u t w| ≤ |s - t| * |Real.sqrt beta * w.2| := by
  have he : u s w - u t w = (s - t) * d w.1 * (Real.sqrt beta * w.2) := by
    dsimp [u]
    ring
  rw [he, abs_mul, abs_mul, abs_of_nonneg (d_bounds _).1]
  exact mul_le_mul_of_nonneg_right
    (mul_le_of_le_one_right (abs_nonneg _) (d_bounds _).2) (abs_nonneg _)

lemma X_difference (s t : ℝ) (w : ℝ × ℝ) :
    |X s w - X t w| ≤ |s - t| * |Real.sqrt beta * w.2| :=
  (tanh_lipschitz _ _).trans (u_difference s t w)

/-- The scalar covariance is globally 1-Lipschitz, as in (35). -/
theorem C_lipschitz (s t : ℝ) : |C s - C t| ≤ |s - t| := by
  rw [C, C, ← integral_sub (integrable_C s) (integrable_C t)]
  apply abs_integral_le_integral_abs.trans
  calc
    _ ≤ ∫ w : ℝ × ℝ, |s - t| * |Real.sqrt beta * w.2| ∂columnLaw :=
      integral_mono ((integrable_C s).sub (integrable_C t)).abs
        (integrable_abs_B.const_mul _) fun w => by
          dsimp only [Pi.sub_apply]
          rw [← mul_sub, abs_mul]
          exact (mul_le_mul_of_nonneg_right (Real.abs_tanh_lt_one w.1).le (abs_nonneg _)).trans
            (by simpa using X_difference s t w)
    _ ≤ |s - t| := by
      rw [integral_const_mul]
      exact mul_le_of_le_one_right (abs_nonneg _) mean_abs_B_le_one

/-- The derivative correlation is globally 2-Lipschitz, as in (35). -/
theorem D_lipschitz (s t : ℝ) : |D s - D t| ≤ 2 * |s - t| := by
  rw [D, D, ← integral_sub (integrable_D s) (integrable_D t)]
  apply abs_integral_le_integral_abs.trans
  calc
    _ ≤ ∫ w : ℝ × ℝ, (2 * |s - t|) * |Real.sqrt beta * w.2| ∂columnLaw :=
      integral_mono ((integrable_D s).sub (integrable_D t)).abs
        (integrable_abs_B.const_mul _) fun w => by
          dsimp only [Pi.sub_apply]
          rw [← mul_sub, abs_mul, abs_of_nonneg (d_bounds _).1]
          calc
            _ ≤ |d (u s w) - d (u t w)| :=
              mul_le_of_le_one_left (abs_nonneg _) (d_bounds _).2
            _ ≤ 2 * |u s w - u t w| := d_lipschitz _ _
            _ ≤ _ := by nlinarith [u_difference s t w]
    _ ≤ 2 * |s - t| := by
      rw [integral_const_mul]
      exact mul_le_of_le_one_right (by positivity) mean_abs_B_le_one

/-- The column coupling has the squared L² increment required by the Gaussian coupling. -/
theorem X_increment_sq (s t : ℝ) :
    (∫ w, (X s w - X t w) ^ 2 ∂columnLaw) ≤ (s - t) ^ 2 := by
  have hi : Integrable (fun w => (X s w - X t w) ^ 2) columnLaw := by
    apply integrable_bounded (B := 4)
      (((continuous_X s).sub (continuous_X t)).pow 2).measurable.aestronglyMeasurable
    intro w
    change |(X s w - X t w) ^ 2| ≤ 4
    rw [abs_of_nonneg (sq_nonneg _)]
    have hb : |X s w - X t w| ≤ 2 := by
      calc
        _ ≤ |X s w| + |X t w| := abs_sub _ _
        _ ≤ 2 := by
          change |Real.tanh (u s w)| + |Real.tanh (u t w)| ≤ 2
          linarith [(Real.abs_tanh_lt_one (u s w)).le, (Real.abs_tanh_lt_one (u t w)).le]
    nlinarith [sq_abs (X s w - X t w), abs_nonneg (X s w - X t w)]
  have hB : Integrable (fun w : ℝ × ℝ => (Real.sqrt beta * w.2) ^ 2) columnLaw := by
    have hi : Integrable (fun z : ℝ => (Real.sqrt beta * z) ^ 2) γ :=
      ((memLp_id_gaussianReal 2).const_mul _).integrable_sq
    exact hi.comp_snd γ
  have hBmean : (∫ w : ℝ × ℝ, (Real.sqrt beta * w.2) ^ 2 ∂columnLaw) ≤ 1 := by
    rw [integral_fun_snd (μ := γ) (ν := γ) (fun z : ℝ => (Real.sqrt beta * z) ^ 2)]
    simp only [probReal_univ, one_smul]
    simp_rw [mul_pow]
    rw [integral_const_mul, gaussian_sq, mul_one]
    nlinarith [sqrt_beta_bounds.1, sqrt_beta_bounds.2]
  calc
    _ ≤ ∫ w : ℝ × ℝ, (s - t) ^ 2 * (Real.sqrt beta * w.2) ^ 2 ∂columnLaw :=
      integral_mono hi (hB.const_mul _) fun w => by
        have h := (sq_le_sq₀ (abs_nonneg _) (by positivity)).mpr (X_difference s t w)
        simpa only [mul_pow, sq_abs] using h
    _ ≤ (s - t) ^ 2 := by
      rw [integral_const_mul]
      exact mul_le_of_le_one_right (sq_nonneg _) hBmean

lemma q_pos : 0 < q := by
  have hq : 0 ≤ q := (moment_bounds (h := id) measurable_id).1
  by_contra hn
  have hz : q = 0 := le_antisymm (le_of_not_gt hn) hq
  have ha := (integral_eq_zero_iff_of_nonneg (μ := γ) (fun z : ℝ => sq_nonneg (Real.tanh z))
    (integrable_tanh_sq (h := id) measurable_id)).mp hz
  have : NullSingletonClass γ := nullSingletonClass_gaussianReal (by norm_num)
  have hne : ∀ᵐ z : ℝ ∂γ, z ≠ 0 := γ.ae_ne 0
  obtain ⟨z, hz, hne⟩ := (ha.and hne).exists
  have ht : Real.tanh z = 0 := sq_eq_zero_iff.mp hz
  exact hne (Real.tanh_injective (ht.trans Real.tanh_zero.symm))

lemma sigma_sq_nonneg (s : ℝ) : 0 ≤ Q s - C s ^ 2 / q := by
  have hX : Integrable (fun w => X s w ^ 2) columnLaw :=
    integrable_tanh_sq (continuous_u s).measurable
  have hphi : Integrable (fun w : ℝ × ℝ => Real.tanh w.1 ^ 2) columnLaw :=
    integrable_tanh_sq measurable_fst
  have hnon := integral_nonneg (μ := columnLaw)
    (f := fun w => (X s w - (C s / q) * Real.tanh w.1) ^ 2) (fun w => sq_nonneg _)
  have he : (∫ w, (X s w - (C s / q) * Real.tanh w.1) ^ 2 ∂columnLaw) =
      Q s - (2 * (C s / q)) * C s + (C s / q) ^ 2 * q := by
    have hfun : (fun w : ℝ × ℝ => (X s w - (C s / q) * Real.tanh w.1) ^ 2) =
        (fun w => (X s w ^ 2 - (2 * (C s / q)) * (Real.tanh w.1 * X s w)) +
          (C s / q) ^ 2 * Real.tanh w.1 ^ 2) := by
      funext w
      ring
    rw [hfun, integral_add (f := fun w => X s w ^ 2 - (2 * (C s / q)) * (Real.tanh w.1 * X s w))
      (hX.sub ((integrable_C s).const_mul _)) (hphi.const_mul _),
      integral_sub (f := fun w => X s w ^ 2) hX ((integrable_C s).const_mul _),
      integral_const_mul, integral_const_mul,
      integral_fun_fst (μ := γ) (ν := γ) (fun z : ℝ => Real.tanh z ^ 2)]
    simp only [probReal_univ, one_smul, Q, C, q]
  rw [he] at hnon
  have heq : Q s - C s ^ 2 / q = Q s - (2 * (C s / q)) * C s + (C s / q) ^ 2 * q := by
    field_simp [q_pos.ne']
    ring
  rwa [heq]

lemma l2_inner_integral {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f g : Ω → ℝ}
    (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    inner ℝ (hf.toLp f) (hg.toLp g) = ∫ w, f w * g w ∂μ := by
  rw [L2.inner_def]
  apply integral_congr_ae
  filter_upwards [hf.coeFn_toLp, hg.coeFn_toLp] with w hw hw'
  rw [hw, hw']
  simp only [Real.inner_apply]

lemma l2_norm_sq {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f : Ω → ℝ}
    (hf : MemLp f 2 μ) : ‖hf.toLp f‖ ^ 2 = ∫ w, f w ^ 2 ∂μ := by
  rw [← real_inner_self_eq_norm_sq, l2_inner_integral]
  simp only [← sq]

lemma memLp_phi : MemLp (fun w : ℝ × ℝ => Real.tanh w.1) 2 columnLaw :=
  MemLp.of_bound (continuous_tanh.comp continuous_fst).measurable.aestronglyMeasurable 1
    (Filter.Eventually.of_forall fun w => (Real.abs_tanh_lt_one w.1).le)

lemma memLp_X (s : ℝ) : MemLp (X s) 2 columnLaw :=
  MemLp.of_bound (continuous_X s).measurable.aestronglyMeasurable 1
    (Filter.Eventually.of_forall fun w => (Real.abs_tanh_lt_one (u s w)).le)

/-- The initial column activation as a vector in the coupling's Hilbert space. -/
def phiL2 : Lp ℝ 2 columnLaw := memLp_phi.toLp (fun w => Real.tanh w.1)

/-- The updated column activation in the same Hilbert space. -/
def xL2 (s : ℝ) : Lp ℝ 2 columnLaw := (memLp_X s).toLp (X s)

/-- The column residual after projecting off the initial activation. -/
def residualL2 (s : ℝ) : Lp ℝ 2 columnLaw := xL2 s - (C s / q) • phiL2

lemma phiL2_norm_sq : ‖phiL2‖ ^ 2 = q := by
  rw [phiL2, l2_norm_sq, integral_fun_fst (μ := γ) (ν := γ) (fun z : ℝ => Real.tanh z ^ 2)]
  simp [q]

lemma xL2_norm_sq (s : ℝ) : ‖xL2 s‖ ^ 2 = Q s := l2_norm_sq (memLp_X s)

lemma phiL2_inner_xL2 (s : ℝ) : inner ℝ phiL2 (xL2 s) = C s :=
  l2_inner_integral memLp_phi (memLp_X s)

lemma projection_norm_sq {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (x e : E) (c : ℝ) (he : ‖e‖ ^ 2 = q) (hc : inner ℝ x e = c) :
    ‖x - (c / q) • e‖ ^ 2 = ‖x‖ ^ 2 - c ^ 2 / q := by
  rw [norm_sub_sq_real, inner_smul_right, hc, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, he]
  field_simp [q_pos.ne']
  ring

lemma residualL2_norm_sq (s : ℝ) : ‖residualL2 s‖ ^ 2 = Q s - C s ^ 2 / q := by
  rw [residualL2, projection_norm_sq _ _ _ phiL2_norm_sq
    (by rw [real_inner_comm, phiL2_inner_xL2]), xL2_norm_sq]

lemma residualL2_sub_norm_sq (s t : ℝ) :
    ‖residualL2 s - residualL2 t‖ ^ 2 = ‖xL2 s - xL2 t‖ ^ 2 - (C s - C t) ^ 2 / q := by
  have he : residualL2 s - residualL2 t = (xL2 s - xL2 t) - ((C s - C t) / q) • phiL2 := by
    rw [residualL2, residualL2, sub_sub_sub_comm, ← sub_smul, ← sub_div]
  rw [he, projection_norm_sq _ _ _ phiL2_norm_sq]
  rw [inner_sub_left]
  rw [show inner ℝ (xL2 s) phiL2 = C s from (real_inner_comm _ _).trans (phiL2_inner_xL2 s)]
  rw [show inner ℝ (xL2 t) phiL2 = C t from (real_inner_comm _ _).trans (phiL2_inner_xL2 t)]

lemma xL2_increment_sq (s t : ℝ) : ‖xL2 s - xL2 t‖ ^ 2 ≤ (s - t) ^ 2 := by
  have he : xL2 s - xL2 t = ((memLp_X s).sub (memLp_X t)).toLp (X s - X t) :=
    ((memLp_X s).toLp_sub (memLp_X t)).symm
  rw [he, l2_norm_sq]
  exact X_increment_sq s t

/-- The canonical two-Gaussian coupling contracts the column L² distance. -/
theorem cholesky_increment_sq (s t : ℝ) :
    (C s - C t) ^ 2 / q +
      (Real.sqrt (Q s - C s ^ 2 / q) - Real.sqrt (Q t - C t ^ 2 / q)) ^ 2 ≤ (s - t) ^ 2 := by
  have hn := abs_norm_sub_norm_le (residualL2 s) (residualL2 t)
  have hsq := (sq_le_sq₀ (abs_nonneg _) (norm_nonneg _)).mpr hn
  rw [sq_abs, residualL2_sub_norm_sq] at hsq
  have hs : Real.sqrt (Q s - C s ^ 2 / q) = ‖residualL2 s‖ := by
    rw [← residualL2_norm_sq, Real.sqrt_sq (norm_nonneg _)]
  have ht : Real.sqrt (Q t - C t ^ 2 / q) = ‖residualL2 t‖ := by
    rw [← residualL2_norm_sq, Real.sqrt_sq (norm_nonneg _)]
  rw [hs, ht]
  linarith [xL2_increment_sq s t]

lemma gaussian_linear_sq (a b : ℝ) :
    (∫ w : ℝ × ℝ, (a * w.1 + b * w.2) ^ 2 ∂columnLaw) = a ^ 2 + b ^ 2 := by
  have hx : MemLp (fun w : ℝ × ℝ => w.1) 2 columnLaw := (memLp_id_gaussianReal 2).comp_fst γ
  have hy : MemLp (fun w : ℝ × ℝ => w.2) 2 columnLaw := (memLp_id_gaussianReal 2).comp_snd γ
  have hc : Integrable (fun w : ℝ × ℝ => w.1 * w.2) columnLaw := hx.integrable_mul hy
  have he : (fun w : ℝ × ℝ => (a * w.1 + b * w.2) ^ 2) =
      (fun w => (a ^ 2 * w.1 ^ 2 + (2 * a * b) * (w.1 * w.2)) + b ^ 2 * w.2 ^ 2) := by
    funext w
    ring
  rw [he, integral_add (f := fun w => a ^ 2 * w.1 ^ 2 + (2 * a * b) * (w.1 * w.2))
    ((hx.integrable_sq.const_mul _).add (hc.const_mul _)) (hy.integrable_sq.const_mul _),
    integral_add (f := fun w => a ^ 2 * w.1 ^ 2) (hx.integrable_sq.const_mul _) (hc.const_mul _),
    integral_const_mul, integral_const_mul, integral_const_mul,
    integral_fun_fst (μ := γ) (ν := γ) (fun z : ℝ => z ^ 2),
    integral_fun_snd (μ := γ) (ν := γ) (fun z : ℝ => z ^ 2),
    integral_prod_mul (μ := γ) (ν := γ) (fun z : ℝ => z) (fun z : ℝ => z)]
  simp [gaussian_sq]

lemma memLp_G (s : ℝ) : MemLp (G s) 2 columnLaw := by
  have hx : MemLp (fun w : ℝ × ℝ => w.1) 2 columnLaw := (memLp_id_gaussianReal 2).comp_fst γ
  have hy : MemLp (fun w : ℝ × ℝ => w.2) 2 columnLaw := (memLp_id_gaussianReal 2).comp_snd γ
  convert (hx.const_mul (C s / q * Real.sqrt q)).add
    (hy.const_mul (Real.sqrt (Q s - C s ^ 2 / q))) using 1
  funext w
  dsimp [G, H]
  ring

lemma G_increment_sq (s t : ℝ) : (∫ w, (G s w - G t w) ^ 2 ∂columnLaw) ≤ (s - t) ^ 2 := by
  have he : (fun w => G s w - G t w) = fun w : ℝ × ℝ =>
      ((C s - C t) / q * Real.sqrt q) * w.1 +
        (Real.sqrt (Q s - C s ^ 2 / q) - Real.sqrt (Q t - C t ^ 2 / q)) * w.2 := by
    funext w
    dsimp [G, H]
    ring
  have hi : (∫ w, (G s w - G t w) ^ 2 ∂columnLaw) =
      ((C s - C t) / q * Real.sqrt q) ^ 2 +
        (Real.sqrt (Q s - C s ^ 2 / q) - Real.sqrt (Q t - C t ^ 2 / q)) ^ 2 := by
    calc
      _ = ∫ w : ℝ × ℝ, (((C s - C t) / q * Real.sqrt q) * w.1 +
          (Real.sqrt (Q s - C s ^ 2 / q) - Real.sqrt (Q t - C t ^ 2 / q)) * w.2) ^ 2 ∂columnLaw :=
        integral_congr_ae (Filter.Eventually.of_forall fun w => by rw [congrFun he w])
      _ = _ := gaussian_linear_sq _ _
  rw [hi]
  have ha : ((C s - C t) / q * Real.sqrt q) ^ 2 = (C s - C t) ^ 2 / q := by
    rw [mul_pow, Real.sq_sqrt q_pos.le]
    field_simp [q_pos.ne']
  rw [ha]
  exact cholesky_increment_sq s t

lemma mean_abs_sq_le {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {f : Ω → ℝ} (hf : MemLp f 2 μ) : (∫ w, |f w| ∂μ) ^ 2 ≤ ∫ w, f w ^ 2 ∂μ := by
  have h := variance_nonneg (X := fun w => |f w|) (μ := μ)
  rw [variance_eq_sub (X := fun w => |f w|) hf.abs] at h
  simpa only [Pi.pow_apply, sq_abs] using (sub_nonneg.mp h)

lemma G_increment_abs (s t : ℝ) : (∫ w, |G s w - G t w| ∂columnLaw) ≤ |s - t| := by
  have hsq := mean_abs_sq_le ((memLp_G s).sub (memLp_G t))
  have h0 : 0 ≤ ∫ w, |G s w - G t w| ∂columnLaw := integral_nonneg fun w => abs_nonneg _
  change (∫ w, |G s w - G t w| ∂columnLaw) ^ 2 ≤ ∫ w, (G s w - G t w) ^ 2 ∂columnLaw at hsq
  nlinarith [G_increment_sq s t, sq_abs (s - t), abs_nonneg (s - t)]

lemma k_bound (s : ℝ) : |C s + D s| ≤ 2 := by
  have hd : |D s| ≤ 1 := by rw [abs_of_nonneg (D_bounds s).1]; exact (D_bounds s).2
  exact (abs_add_le _ _).trans (by linarith [C_bound s])

lemma k_lipschitz (s t : ℝ) : |(C s + D s) - (C t + D t)| ≤ 3 * |s - t| := by
  have he : (C s + D s) - (C t + D t) = (C s - C t) + (D s - D t) := by ring
  rw [he]
  exact (abs_add_le _ _).trans (by linarith [C_lipschitz s t, D_lipschitz s t])

lemma J_lipschitz {R s t : ℝ} (ht : |t| ≤ R) : |J s - J t| ≤ (2 + 3 * R) * |s - t| := by
  have he : J s - J t = (s - t) * (C s + D s) + t * ((C s + D s) - (C t + D t)) := by
    dsimp [J]
    ring
  rw [he]
  calc
    _ ≤ |(s - t) * (C s + D s)| + |t * ((C s + D s) - (C t + D t))| := abs_add_le _ _
    _ ≤ |s - t| * 2 + R * (3 * |s - t|) := by
      rw [abs_mul, abs_mul]
      exact add_le_add (mul_le_mul_of_nonneg_left (k_bound s) (abs_nonneg _))
        (mul_le_mul ht (k_lipschitz s t) (abs_nonneg _) ((abs_nonneg t).trans ht))
    _ = _ := by ring

lemma Hplus_difference (s t : ℝ) (w : (ℝ × ℝ) × ℝ) :
    |Hplus s w - Hplus t w| ≤ |G s w.1 - G t w.1| + |J s - J t| * |w.2| := by
  have he : Hplus s w - Hplus t w =
      (G s w.1 - G t w.1) + (J s - J t) * w.2 * d (H w.1.1) := by
    dsimp [Hplus]
    ring
  rw [he]
  calc
    _ ≤ |G s w.1 - G t w.1| + |(J s - J t) * w.2 * d (H w.1.1)| := abs_add_le _ _
    _ ≤ _ := by
      rw [abs_mul, abs_mul, abs_of_nonneg (d_bounds _).1]
      exact add_le_add_right (mul_le_of_le_one_right (by positivity) (d_bounds _).2) _

lemma integrable_Hplus_difference (s t : ℝ) :
    Integrable (fun w => Hplus s w - Hplus t w) rowLaw := by
  have hg : Integrable (fun w : (ℝ × ℝ) × ℝ => |G s w.1 - G t w.1|) rowLaw :=
    (((memLp_G s).sub (memLp_G t)).integrable one_le_two).abs.comp_fst γ
  have hv : Integrable (fun w : (ℝ × ℝ) × ℝ => |w.2|) rowLaw :=
    ((memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two).abs.comp_snd (γ.prod γ)
  exact (hg.add (hv.const_mul _)).mono'
    (((continuous_Hplus s).sub (continuous_Hplus t)).measurable.aestronglyMeasurable)
    (Filter.Eventually.of_forall (Hplus_difference s t))

/-- The canonical row coupling proves the source's mean increment bound (36). -/
theorem Hplus_increment_abs {R s t : ℝ} (ht : |t| ≤ R) :
    (∫ w, |Hplus s w - Hplus t w| ∂rowLaw) ≤ (3 + 3 * R) * |s - t| := by
  have hg : Integrable (fun w : (ℝ × ℝ) × ℝ => |G s w.1 - G t w.1|) rowLaw :=
    (((memLp_G s).sub (memLp_G t)).integrable one_le_two).abs.comp_fst γ
  have hv : Integrable (fun w : (ℝ × ℝ) × ℝ => |w.2|) rowLaw :=
    ((memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two).abs.comp_snd (γ.prod γ)
  calc
    _ ≤ ∫ w : (ℝ × ℝ) × ℝ, |G s w.1 - G t w.1| + |J s - J t| * |w.2| ∂rowLaw :=
      integral_mono (integrable_Hplus_difference s t).abs (hg.add (hv.const_mul _))
        (Hplus_difference s t)
    _ = (∫ w, |G s w - G t w| ∂columnLaw) + |J s - J t| * (∫ z : ℝ, |z| ∂γ) := by
      rw [integral_add (f := fun w => |G s w.1 - G t w.1|)
        (g := fun w : (ℝ × ℝ) × ℝ => |J s - J t| * |w.2|) hg (hv.const_mul _),
        integral_const_mul |J s - J t| (fun w : (ℝ × ℝ) × ℝ => |w.2|),
        integral_fun_fst (μ := γ.prod γ) (ν := γ) (fun w => |G s w - G t w|),
        integral_fun_snd (μ := γ.prod γ) (ν := γ) (fun z : ℝ => |z|)]
      simp
    _ ≤ |s - t| + |J s - J t| := add_le_add (G_increment_abs s t)
      (mul_le_of_le_one_right (abs_nonneg _) gaussian_abs_le_one)
    _ ≤ _ := by nlinarith [J_lipschitz (s := s) ht]

lemma d_pair_bound (x z : ℝ) : |d x * d z| ≤ 1 := by
  rw [abs_mul, abs_of_nonneg (d_bounds x).1, abs_of_nonneg (d_bounds z).1]
  exact (mul_le_mul_of_nonneg_right (d_bounds x).2 (d_bounds z).1).trans
    (by simpa using (d_bounds z).2)

lemma tanh_pair_bound (x z : ℝ) : |Real.tanh x * Real.tanh z| ≤ 1 := by
  rw [abs_mul]
  exact (mul_le_mul_of_nonneg_right (Real.abs_tanh_lt_one x).le (abs_nonneg _)).trans
    (by simpa using (Real.abs_tanh_lt_one z).le)

/-- The row derivative correlation in the Stein coefficient. -/
def rowD (s : ℝ) : ℝ := ∫ w, d (H w.1.1) * d (Hplus s w) ∂rowLaw

/-- The row activation correlation in the Stein coefficient. -/
def rowC (s : ℝ) : ℝ := ∫ w, Real.tanh (H w.1.1) * Real.tanh (Hplus s w) ∂rowLaw

lemma integrable_rowD (s : ℝ) : Integrable (fun w => d (H w.1.1) * d (Hplus s w)) rowLaw := by
  apply integrable_bounded (B := 1)
    (((continuous_d.comp (continuous_H.comp (continuous_fst.comp continuous_fst))).mul
      (continuous_d.comp (continuous_Hplus s))).measurable.aestronglyMeasurable)
  exact fun w => d_pair_bound _ _

lemma integrable_rowC (s : ℝ) :
    Integrable (fun w => Real.tanh (H w.1.1) * Real.tanh (Hplus s w)) rowLaw := by
  apply integrable_bounded (B := 1)
    (((continuous_tanh.comp (continuous_H.comp (continuous_fst.comp continuous_fst))).mul
      (continuous_tanh.comp (continuous_Hplus s))).measurable.aestronglyMeasurable)
  exact fun w => tanh_pair_bound _ _

lemma rowD_bound (s : ℝ) : |rowD s| ≤ 1 := by
  simpa only [rowD, Real.norm_eq_abs, probReal_univ, mul_one] using
    (norm_integral_le_of_norm_le_const (μ := rowLaw) (f := fun w => d (H w.1.1) * d (Hplus s w))
      (Filter.Eventually.of_forall fun w => d_pair_bound _ _))

lemma weighted_integral_difference {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {w f g : Ω → ℝ} {act : ℝ → ℝ} {L : ℝ}
    (hw : ∀ x, |w x| ≤ 1) (ha : ∀ x z, |act x - act z| ≤ L * |x - z|)
    (hf : Integrable (fun x => w x * act (f x)) μ) (hg : Integrable (fun x => w x * act (g x)) μ)
    (hd : Integrable (fun x => f x - g x) μ) :
    |(∫ x, w x * act (f x) ∂μ) - (∫ x, w x * act (g x) ∂μ)| ≤ L * ∫ x, |f x - g x| ∂μ := by
  rw [← integral_sub hf hg, ← integral_const_mul]
  apply abs_integral_le_integral_abs.trans
  apply integral_mono (hf.sub hg).abs (hd.abs.const_mul L)
  intro x
  change |w x * act (f x) - w x * act (g x)| ≤ L * |f x - g x|
  rw [← mul_sub, abs_mul]
  exact (mul_le_of_le_one_left (abs_nonneg _) (hw x)).trans (ha _ _)

lemma rowD_difference (s t : ℝ) :
    |rowD s - rowD t| ≤ 2 * ∫ w, |Hplus s w - Hplus t w| ∂rowLaw :=
  weighted_integral_difference (fun w => by rw [abs_of_nonneg (d_bounds _).1]; exact (d_bounds _).2)
    d_lipschitz (integrable_rowD s) (integrable_rowD t) (integrable_Hplus_difference s t)

lemma rowC_difference (s t : ℝ) :
    |rowC s - rowC t| ≤ ∫ w, |Hplus s w - Hplus t w| ∂rowLaw := by
  simpa only [rowC, one_mul] using weighted_integral_difference (L := 1)
    (fun w : (ℝ × ℝ) × ℝ => (Real.abs_tanh_lt_one (H w.1.1)).le)
    (fun x z => by simpa only [one_mul] using tanh_lipschitz x z)
    (integrable_rowC s) (integrable_rowC t) (integrable_Hplus_difference s t)

/-- The source's coefficient bound (37), using the canonical two-Gaussian coupling. -/
theorem A_lipschitz (s t : ℝ) (ht : |t| ≤ 1 / 8) : |A s - A t| ≤ 20 * |s - t| := by
  have he : A s - A t = ((C s + D s) - (C t + D t)) * rowD s +
      (C t + D t) * (rowD s - rowD t) + (rowC s - rowC t) := by
    dsimp [A, rowD, rowC]
    ring
  rw [he]
  calc
    _ ≤ |((C s + D s) - (C t + D t)) * rowD s| +
        |(C t + D t) * (rowD s - rowD t)| + |rowC s - rowC t| :=
      (abs_add_le _ _).trans (add_le_add_left (abs_add_le _ _) _)
    _ ≤ 3 * |s - t| + 5 * (∫ w, |Hplus s w - Hplus t w| ∂rowLaw) := by
      rw [abs_mul, abs_mul]
      have h1 := mul_le_mul (k_lipschitz s t) (rowD_bound s) (abs_nonneg _)
        (by positivity : 0 ≤ 3 * |s - t|)
      have h2 := mul_le_mul (k_bound t) (rowD_difference s t) (abs_nonneg _) (by norm_num : (0 : ℝ) ≤ 2)
      nlinarith [rowC_difference s t]
    _ ≤ _ := by nlinarith [Hplus_increment_abs (s := s) ht, abs_nonneg (s - t)]

lemma integrable_gaussian_density {f : ℝ → ℝ} (hf : Integrable f γ) :
    Integrable (fun x => gaussianPDFReal 0 1 x * f x) := by
  rw [γ, gaussianReal_of_var_ne_zero 0 (by norm_num : (1 : NNReal) ≠ 0)] at hf
  have hi := (integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF 0 1)
    (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)).mp hf
  simpa only [toReal_gaussianPDF, smul_eq_mul] using hi

lemma gaussian_density_deriv (x : ℝ) :
    HasDerivAt (gaussianPDFReal 0 1) (-x * gaussianPDFReal 0 1 x) x := by
  have hp : gaussianPDFReal 0 1 =
      (fun y : ℝ => (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-y ^ 2 / 2)) := by
    funext y
    simp only [gaussianPDFReal, NNReal.coe_one, sub_zero, mul_one]
  simp only [hp]
  have hd := (((((hasDerivAt_id x).pow 2).neg.div_const 2).exp).const_mul
    (Real.sqrt (2 * Real.pi))⁻¹)
  convert hd using 1 <;> try simp only [Pi.neg_apply, Pi.pow_apply, id_eq,
    Nat.cast_ofNat, Nat.reduceSub, pow_one, mul_one]
  all_goals ring

/-- Gaussian integration by parts for an affine tanh argument. -/
theorem gaussian_stein_tanh (a b : ℝ) :
    (∫ v : ℝ, v * Real.tanh (a + b * v) ∂γ) = b * ∫ v : ℝ, d (a + b * v) ∂γ := by
  have hc : Continuous (fun v : ℝ => a + b * v) := continuous_const.add (continuous_const.mul continuous_id)
  have hf : Integrable (fun v : ℝ => Real.tanh (a + b * v)) γ :=
    integrable_bounded (continuous_tanh.comp hc).measurable.aestronglyMeasurable
      (fun v => (Real.abs_tanh_lt_one _).le)
  have hd : Integrable (fun v : ℝ => d (a + b * v)) γ :=
    integrable_bounded (B := 1) (continuous_d.comp hc).measurable.aestronglyMeasurable
      (fun v => by rw [abs_of_nonneg (d_bounds _).1]; exact (d_bounds _).2)
  have hxf : Integrable (fun v : ℝ => v * Real.tanh (a + b * v)) γ :=
    ((memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two).mul_bdd
      (continuous_tanh.comp hc).measurable.aestronglyMeasurable
      (Filter.Eventually.of_forall fun v => (Real.abs_tanh_lt_one _).le)
  have hφ : ∀ x : ℝ, HasDerivAt (fun v : ℝ => Real.tanh (a + b * v)) (b * d (a + b * x)) x := by
    intro x
    convert (hasDerivAt_tanh (a + b * x)).comp x
      (((hasDerivAt_id x).const_mul b).const_add a) using 1
    · funext v
      rfl
    · ring
  have huv' : Integrable (fun x : ℝ => gaussianPDFReal 0 1 x * (b * d (a + b * x))) :=
    integrable_gaussian_density (hd.const_mul b)
  have hu'v : Integrable (fun x : ℝ => (-x * gaussianPDFReal 0 1 x) * Real.tanh (a + b * x)) := by
    convert (integrable_gaussian_density hxf).neg using 1
    funext x
    dsimp only [Pi.neg_apply]
    ring
  have hibp := integral_mul_deriv_eq_deriv_mul_of_integrable
    (u := gaussianPDFReal 0 1) (u' := fun x => -x * gaussianPDFReal 0 1 x)
    (v := fun x => Real.tanh (a + b * x)) (v' := fun x => b * d (a + b * x))
    (fun x _ => gaussian_density_deriv x) (fun x _ => hφ x)
    huv' hu'v (integrable_gaussian_density hf)
  have hleft : (∫ x : ℝ, gaussianPDFReal 0 1 x * (b * d (a + b * x))) =
      b * ∫ x : ℝ, gaussianPDFReal 0 1 x * d (a + b * x) := by
    rw [← integral_const_mul]
    congr 1
    funext x
    ring
  have hright : -(∫ x : ℝ, (-x * gaussianPDFReal 0 1 x) * Real.tanh (a + b * x)) =
      ∫ x : ℝ, gaussianPDFReal 0 1 x * (x * Real.tanh (a + b * x)) := by
    rw [← integral_neg]
    congr 1
    funext x
    ring
  change (∫ x : ℝ, gaussianPDFReal 0 1 x * (b * d (a + b * x))) =
    -(∫ x : ℝ, (-x * gaussianPDFReal 0 1 x) * Real.tanh (a + b * x)) at hibp
  rw [hleft, hright] at hibp
  rw [integral_gaussianReal_eq_integral_smul (by norm_num : (1 : NNReal) ≠ 0),
    integral_gaussianReal_eq_integral_smul (by norm_num : (1 : NNReal) ≠ 0)]
  simp only [smul_eq_mul]
  exact hibp.symm

lemma Hplus_zero (w : (ℝ × ℝ) × ℝ) : Hplus 0 w = H w.1.1 := by
  have hsigma : Q 0 - C 0 ^ 2 / q = 0 := by
    rw [Q_zero, C_zero]
    field_simp [q_pos.ne']
    ring
  simp only [Hplus, J, zero_mul, add_zero]
  unfold G
  rw [hsigma, C_zero]
  simp [q_pos.ne']

lemma A_zero : A 0 = K := by
  have hd : (∫ w : (ℝ × ℝ) × ℝ, d (H w.1.1) ^ 2 ∂rowLaw) = beta := by
    rw [integral_fun_fst (μ := γ.prod γ) (ν := γ) (fun w : ℝ × ℝ => d (H w.1) ^ 2)]
    simp only [probReal_univ, one_smul]
    rw [integral_fun_fst (μ := γ) (ν := γ) (fun z : ℝ => d (H z) ^ 2)]
    simp [beta]
  have ht : (∫ w : (ℝ × ℝ) × ℝ, Real.tanh (H w.1.1) ^ 2 ∂rowLaw) = chi := by
    rw [integral_fun_fst (μ := γ.prod γ) (ν := γ) (fun w : ℝ × ℝ => Real.tanh (H w.1) ^ 2)]
    simp only [probReal_univ, one_smul]
    rw [integral_fun_fst (μ := γ) (ν := γ) (fun z : ℝ => Real.tanh (H z) ^ 2)]
    simp [chi]
  simp only [A, C_zero, D_zero, Hplus_zero, ← sq]
  rw [hd, ht]
  dsimp [K]
  ring

/-- Equation (13) identifies the original output integral with its Stein coefficient. -/
theorem F_factor (s : ℝ) : F s = s * A s := by
  have ho := (integrable_rowC s).const_mul s
  have hv : Integrable (fun w : (ℝ × ℝ) × ℝ => w.2 * Real.tanh (Hplus s w)) rowLaw := by
    convert (integrable_F s).sub ho using 1
    funext w
    dsimp only [Pi.sub_apply]
    ring
  have hpoint : ∀ w : ℝ × ℝ,
      (∫ v : ℝ, v * Real.tanh (Hplus s (w, v)) ∂γ) =
        J s * (∫ v : ℝ, d (H w.1) * d (Hplus s (w, v)) ∂γ) := by
    intro w
    have he : ∀ v : ℝ, Hplus s (w, v) = G s w + (J s * d (H w.1)) * v := by
      intro v
      dsimp [Hplus]
      ring
    simp_rw [he]
    rw [gaussian_stein_tanh, integral_const_mul]
    ring
  have he : (∫ w : (ℝ × ℝ) × ℝ, w.2 * Real.tanh (Hplus s w) ∂rowLaw) = J s * rowD s := by
    rw [integral_prod _ hv, rowD, integral_prod _ (integrable_rowD s), ← integral_const_mul]
    exact integral_congr_ae (Filter.Eventually.of_forall hpoint)
  calc
    F s = (∫ w : (ℝ × ℝ) × ℝ, w.2 * Real.tanh (Hplus s w) ∂rowLaw) + s * rowC s := by
      rw [rowC, ← integral_const_mul, ← integral_add hv ho]
      unfold F
      congr 1
      funext w
      ring
    _ = s * A s := by
      rw [he]
      dsimp [J, A, rowD, rowC]
      ring

lemma gamma_reflection : MeasurePreserving (fun z : ℝ => -z) γ γ := by
  refine ⟨measurable_neg, ?_⟩
  simpa only [neg_zero] using (gaussianReal_map_neg (μ := 0) (v := 1))

lemma column_reflection (f : ℝ × ℝ → ℝ) :
    (∫ w, f (w.1, -w.2) ∂columnLaw) = ∫ w, f w ∂columnLaw :=
  ((MeasurePreserving.id γ).prod gamma_reflection).integral_comp
    (MeasurableEmbedding.id.prodMap measurableEmbedding_neg) f

lemma row_reflection (f : (ℝ × ℝ) × ℝ → ℝ) :
    (∫ w, f (w.1, -w.2) ∂rowLaw) = ∫ w, f w ∂rowLaw :=
  ((MeasurePreserving.id (γ.prod γ)).prod gamma_reflection).integral_comp
    (MeasurableEmbedding.id.prodMap measurableEmbedding_neg) f

lemma u_neg (s : ℝ) (w : ℝ × ℝ) : u (-s) w = u s (w.1, -w.2) := by
  dsimp [u]
  ring

lemma C_even (s : ℝ) : C (-s) = C s := by
  unfold C
  rw [← column_reflection (fun w => Real.tanh w.1 * X s w)]
  apply integral_congr_ae
  exact Filter.Eventually.of_forall fun w => by simp only [X, u_neg]

lemma Q_even (s : ℝ) : Q (-s) = Q s := by
  unfold Q
  rw [← column_reflection (fun w => X s w ^ 2)]
  apply integral_congr_ae
  exact Filter.Eventually.of_forall fun w => by simp only [X, u_neg]

lemma D_even (s : ℝ) : D (-s) = D s := by
  unfold D
  rw [← column_reflection (fun w => d w.1 * d (u s w))]
  apply integral_congr_ae
  exact Filter.Eventually.of_forall fun w => by simp only [u_neg]

/-- The corrected one-step law is odd in its signed step, as in (16). -/
theorem F_odd (s : ℝ) : F (-s) = -F s := by
  rw [F, ← row_reflection
    (fun w => (w.2 + -s * Real.tanh (H w.1.1)) * Real.tanh (Hplus (-s) w))]
  rw [F, ← integral_neg]
  apply integral_congr_ae
  refine Filter.Eventually.of_forall fun w => ?_
  have hh : Hplus (-s) (w.1, -w.2) = Hplus s w := by
    simp only [Hplus, G, J, C_even, Q_even, D_even]
    ring
  change (-w.2 + -s * Real.tanh (H w.1.1)) * Real.tanh (Hplus (-s) (w.1, -w.2)) = _
  rw [hh]
  simp only [neg_mul]
  ring

/-- Elementary reduction from coefficient control to the increment estimate (38). -/
lemma coefficient_increment {B : ℝ → ℝ} {R : ℝ} (hR : 0 ≤ R)
    (hLip : ∀ s ∈ Set.Icc 0 R, ∀ t ∈ Set.Icc 0 R, |B s - B t| ≤ 20 * |s - t|)
    {s t : ℝ} (hs : s ∈ Set.Icc 0 R) (ht : t ∈ Set.Icc 0 R) (hst : s ≤ t) :
    |t * B t - s * B s - B 0 * (t - s)| ≤ 40 * R * (t - s) := by
  have h0 : (0 : ℝ) ∈ Set.Icc 0 R := ⟨le_rfl, hR⟩
  have hT := abs_le.mp (hLip t ht 0 h0)
  have hTS := abs_le.mp (hLip t ht s hs)
  rw [sub_zero, abs_of_nonneg ht.1] at hT
  rw [abs_of_nonneg (sub_nonneg.mpr hst)] at hTS
  have he : t * B t - s * B s - B 0 * (t - s) =
      (t - s) * (B t - B 0) + s * (B t - B s) := by ring
  rw [he]
  apply abs_le.mpr
  have h1 := mul_le_mul_of_nonneg_left hT.1 (sub_nonneg.mpr hst)
  have h2 := mul_le_mul_of_nonneg_left hT.2 (sub_nonneg.mpr hst)
  have h3 := mul_le_mul_of_nonneg_left hTS.1 hs.1
  have h4 := mul_le_mul_of_nonneg_left hTS.2 hs.1
  constructor <;> nlinarith [mul_nonneg (sub_nonneg.mpr ht.2) (sub_nonneg.mpr hst),
    mul_nonneg (sub_nonneg.mpr hs.2) (sub_nonneg.mpr hst)]

/-- The endpoint, unique-root and quadratic-growth consequences of coefficient control. -/
private lemma small_target_of_coefficient_control (B : ℝ → ℝ)
    (h0 : 2 / 3 ≤ B 0 ∧ B 0 ≤ 1)
    (hLip : ∀ s ∈ Set.Icc (0 : ℝ) (1 / 256), ∀ t ∈ Set.Icc (0 : ℝ) (1 / 256),
      |B s - B t| ≤ 20 * |s - t|) :
    ∃ ηStar ∈ Set.Ioo (1 / 2 : ℝ) 2,
      (ηStar / 512) * B (ηStar / 512) = 1 / 512 ∧
      ∀ η ∈ Set.Icc (1 / 2 : ℝ) 2,
        (1 / 1024 : ℝ) * |η - ηStar| ≤ |(η / 512) * B (η / 512) - 1 / 512| ∧
        (1 / 2097152 : ℝ) * (η - ηStar) ^ 2 ≤ ((η / 512) * B (η / 512) - 1 / 512) ^ 2 / 2 ∧
        (((η / 512) * B (η / 512) - 1 / 512) ^ 2 / 2 = 0 ↔ η = ηStar) := by
  have hmap : ∀ η ∈ Set.Icc (1 / 2 : ℝ) 2, η / 512 ∈ Set.Icc (0 : ℝ) (1 / 256) := by
    intro η hη
    constructor <;> linarith [hη.1, hη.2]
  have hinc : ∀ s ∈ Set.Icc (0 : ℝ) (1 / 256), ∀ t ∈ Set.Icc (0 : ℝ) (1 / 256), s ≤ t →
      (49 / 96 : ℝ) * (t - s) ≤ t * B t - s * B s := by
    intro s hs t ht hst
    have hi := (abs_le.mp (coefficient_increment (by norm_num) hLip hs ht hst)).1
    nlinarith [mul_nonneg (sub_nonneg.mpr hst) (sub_nonneg.mpr h0.1)]
  have hb : LipschitzOnWith 20 B (Set.Icc (0 : ℝ) (1 / 256)) := by
    rw [lipschitzOnWith_iff_dist_le_mul]
    simpa only [Real.dist_eq, NNReal.coe_ofNat] using hLip
  have hc : ContinuousOn (fun η : ℝ => (η / 512) * B (η / 512)) (Set.Icc (1 / 2 : ℝ) 2) :=
    (continuousOn_id.div_const 512).mul (hb.continuousOn.comp (continuousOn_id.div_const 512) hmap)
  have hend0 := abs_le.mp (hLip (1 / 1024) (by constructor <;> norm_num) 0 (by constructor <;> norm_num))
  have hend1 := abs_le.mp (hLip (1 / 256) (by constructor <;> norm_num) 0 (by constructor <;> norm_num))
  norm_num at hend0 hend1
  have hlo : ((1 / 2 : ℝ) / 512) * B ((1 / 2 : ℝ) / 512) < 1 / 512 := by
    norm_num
    linarith [h0.2]
  have hhi : (1 / 512 : ℝ) < (2 / 512 : ℝ) * B (2 / 512) := by
    norm_num
    linarith [h0.1]
  obtain ⟨ηStar, hStar, hroot⟩ := intermediate_value_Icc (by norm_num : (1 / 2 : ℝ) ≤ 2) hc
    ⟨hlo.le, hhi.le⟩
  change (ηStar / 512) * B (ηStar / 512) = 1 / 512 at hroot
  have hinterior : ηStar ∈ Set.Ioo (1 / 2 : ℝ) 2 := by
    constructor
    · exact lt_of_le_of_ne hStar.1 (fun h => by subst ηStar; linarith)
    · exact lt_of_le_of_ne hStar.2 (fun h => by subst ηStar; linarith)
  refine ⟨ηStar, hinterior, hroot, ?_⟩
  intro η hη
  have hsep : (1 / 1024 : ℝ) * |η - ηStar| ≤ |(η / 512) * B (η / 512) - 1 / 512| := by
    rcases le_total ηStar η with h | h
    · have hi := hinc _ (hmap _ hStar) _ (hmap _ hη) (by linarith)
      rw [hroot] at hi
      rw [abs_of_nonneg (sub_nonneg.mpr h)]
      calc
        _ ≤ (η / 512) * B (η / 512) - 1 / 512 := by linarith
        _ ≤ _ := le_abs_self _
    · have hi := hinc _ (hmap _ hη) _ (hmap _ hStar) (by linarith)
      rw [hroot] at hi
      rw [abs_of_nonpos (sub_nonpos.mpr h)]
      calc
        _ ≤ -((η / 512) * B (η / 512) - 1 / 512) := by linarith
        _ ≤ _ := neg_le_abs _
  refine ⟨hsep, ?_, ?_⟩
  · have hsq := (sq_le_sq₀ (by positivity) (abs_nonneg _)).mpr hsep
    rw [mul_pow, sq_abs, sq_abs] at hsq
    nlinarith
  · constructor
    · intro hz
      have he : (η / 512) * B (η / 512) - 1 / 512 = 0 := by
        nlinarith [sq_nonneg ((η / 512) * B (η / 512) - 1 / 512)]
      rw [he, abs_zero] at hsep
      have : |η - ηStar| = 0 := by linarith [abs_nonneg (η - ηStar)]
      exact sub_eq_zero.mp (abs_eq_zero.mp this)
    · rintro rfl
      rw [hroot]
      norm_num

lemma F_increment {R s t : ℝ} (hR : R ≤ 1 / 8) (hs : s ∈ Set.Icc 0 R) (ht : t ∈ Set.Icc 0 R)
    (hst : s ≤ t) : |F t - F s - K * (t - s)| ≤ 40 * R * (t - s) := by
  rw [F_factor, F_factor, ← A_zero]
  apply coefficient_increment (hs.1.trans hs.2) (fun v _ w hw => A_lipschitz v w ?_) hs ht hst
  rw [abs_of_nonneg hw.1]
  exact hw.2.trans hR

lemma F_increment_lower {s t : ℝ} (hs : s ∈ Set.Icc (0 : ℝ) (1 / 256))
    (ht : t ∈ Set.Icc (0 : ℝ) (1 / 256)) (hst : s ≤ t) :
    (49 / 96 : ℝ) * (t - s) ≤ F t - F s := by
  have hi := (abs_le.mp (F_increment (by norm_num) hs ht hst)).1
  nlinarith [mul_nonneg (sub_nonneg.mpr hst) (sub_nonneg.mpr K_bounds.1)]

lemma F_endpoints :
    F ((1 / 2 : ℝ) / 512) / (1 / 512 : ℝ) ≤ 69 / 128 ∧
    (113 / 96 : ℝ) ≤ F ((2 : ℝ) / 512) / (1 / 512 : ℝ) := by
  have h1 := abs_le.mp (A_lipschitz (1 / 1024) 0 (by norm_num))
  have h2 := abs_le.mp (A_lipschitz (1 / 256) 0 (by norm_num))
  rw [A_zero] at h1 h2
  rw [F_factor, F_factor]
  norm_num at h1 h2 ⊢
  constructor <;> nlinarith [K_bounds.1, K_bounds.2]

/-- The Gaussian one-step law has an interior unique loss minimizer with explicit quadratic growth. -/
theorem one_step_unique_minimizer :
    ∃ ηStar ∈ Set.Ioo (1 / 2 : ℝ) 2, F (ηStar / 512) = 1 / 512 ∧
      ∀ η ∈ Set.Icc (1 / 2 : ℝ) 2,
        (1 / 1024 : ℝ) * |η - ηStar| ≤ |F (η / 512) - 1 / 512| ∧
        (1 / 2097152 : ℝ) * (η - ηStar) ^ 2 ≤ (F (η / 512) - 1 / 512) ^ 2 / 2 ∧
        (F (ηStar / 512) - 1 / 512) ^ 2 / 2 ≤ (F (η / 512) - 1 / 512) ^ 2 / 2 ∧
        ((F (η / 512) - 1 / 512) ^ 2 / 2 = (F (ηStar / 512) - 1 / 512) ^ 2 / 2 → η = ηStar) := by
  have h0 : 2 / 3 ≤ A 0 ∧ A 0 ≤ 1 := by rw [A_zero]; exact K_bounds
  have hLip : ∀ s ∈ Set.Icc (0 : ℝ) (1 / 256), ∀ t ∈ Set.Icc (0 : ℝ) (1 / 256),
      |A s - A t| ≤ 20 * |s - t| := by
    intro s _ t ht
    apply A_lipschitz
    rw [abs_of_nonneg ht.1]
    linarith [ht.2]
  obtain ⟨ηStar, hStar, hroot, hrest⟩ := small_target_of_coefficient_control A h0 hLip
  have hF : F (ηStar / 512) = 1 / 512 := by rw [F_factor]; exact hroot
  have hloss : (F (ηStar / 512) - 1 / 512) ^ 2 / 2 = 0 := by rw [hF]; norm_num
  refine ⟨ηStar, hStar, hF, ?_⟩
  intro η hη
  obtain ⟨hsep, hgrowth, hzero⟩ := hrest η hη
  refine ⟨?_, ?_, ?_, ?_⟩
  · simpa only [F_factor] using hsep
  · simpa only [F_factor] using hgrowth
  · rw [hloss]
    positivity
  · rw [hloss, F_factor]
    exact hzero.mp

/-- The existing limitingOutput definition expanded using only the permitted imports. -/
def programOutput (y η : ℝ) : ℝ :=
  ∫ ξ, tPsi Real.tanh d (fun f => f - y) η 1 (outIdx 1 1)
      (fun c : Fin (outIdx 1 1) => pg (thetaStarG (tMat 1) (tTr 1) (fun _ => 1)
        (tPhi Real.tanh d (fun f => f - y) η 1) (tPsi Real.tanh d (fun f => f - y) η 1)
        (tK 1) (outIdx 1 1)) 4 c c)
      (zG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1) (outIdx 1 1)
        (thetaStarG (tMat 1) (tTr 1) (fun _ => 1) (tPhi Real.tanh d (fun f => f - y) η 1)
          (tPsi Real.tanh d (fun f => f - y) η 1) (tK 1) (outIdx 1 1)) ξ) ∂(stdPi (outIdx 1 1))

lemma one_step_layout : tK 1 = 12 ∧ fIdx 1 0 = 3 ∧ outIdx 1 0 = 4 ∧ bIdx 1 0 = 6 ∧
    pIdx 1 0 1 = 7 ∧ fIdx 1 1 = 8 ∧ outIdx 1 1 = 9 := by
  norm_num [tK, bsz, fIdx, outIdx, bIdx, pIdx]

/-- The transpose input contains the initial squared-loss residual. -/
theorem transpose_input (y η : ℝ) (m u : Fin 6 → ℝ) :
    tPhi Real.tanh d (fun f => f - y) η 1 6 m u =
      (m 4 - y) * u 1 * d (u 3) := by
  change d2F Real.tanh d (fun f => f - y) η 1 (eg u) (eg m) 0 = _
  unfold d2F
  rw [vF]
  simp only [Fin.sum_univ_zero, mul_zero, sub_zero]
  rw [h2F]
  simp only [Fin.sum_univ_zero, mul_zero, sub_zero]
  rfl

/-- The next forward query uses the actual first-layer gradient update. -/
theorem updated_forward_input (y η : ℝ) (m u : Fin 8 → ℝ) :
    tPhi Real.tanh d (fun f => f - y) η 1 8 m u =
      Real.tanh (u 0 - η * u 6 * d (u 0)) := by
  simp [tPhi, posOf, stepOf, bsz, h1F, bIdx, eg]

/-- The output moment exposes the explicit matrix update before the Z-law correction. -/
theorem updated_output_moment (y η : ℝ) (m u : Fin 9 → ℝ) :
    tPsi Real.tanh d (fun f => f - y) η 1 9 m u =
      (u 1 - η * (m 4 - y) * Real.tanh (u 3)) *
        Real.tanh (u 8 - η * m 7 * ((m 4 - y) * u 1 * d (u 3))) := by
  change vF Real.tanh d (fun f => f - y) η 1 (eg u) (eg m) 1 *
    Real.tanh (h2F Real.tanh d (fun f => f - y) η 1 (eg u) (eg m) 1) = _
  have hz : ∀ v m : ℕ → ℝ, h2F Real.tanh d (fun f => f - y) η 1 v m 0 = v 3 := by
    intro v m
    rw [h2F]
    simp only [Fin.sum_univ_zero, mul_zero, sub_zero]
    rfl
  have hv : vF Real.tanh d (fun f => f - y) η 1 (eg u) (eg m) 1 =
      u 1 - η * ((m 4 - y) * Real.tanh (u 3)) := by
    rw [vF]
    simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, add_zero, Fin.val_zero]
    rw [hz]
    rfl
  have ho : h2F Real.tanh d (fun f => f - y) η 1 (eg u) (eg m) 1 =
      u 8 - η * (m 7 * ((m 4 - y) * u 1 * d (u 3))) := by
    rw [h2F]
    simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, add_zero, Fin.val_zero]
    rw [hz]
    simp only [mul_zero, sub_zero]
    rfl
  rw [hv, ho]
  congr 2 <;> ring

end TensorEngine.LearningRateTransfer.Instance


#print axioms TensorEngine.LearningRateTransfer.Instance.K_bounds
#print axioms TensorEngine.LearningRateTransfer.Instance.C_lipschitz
#print axioms TensorEngine.LearningRateTransfer.Instance.D_lipschitz
#print axioms TensorEngine.LearningRateTransfer.Instance.X_increment_sq
#print axioms TensorEngine.LearningRateTransfer.Instance.cholesky_increment_sq
#print axioms TensorEngine.LearningRateTransfer.Instance.Hplus_increment_abs
#print axioms TensorEngine.LearningRateTransfer.Instance.A_lipschitz
#print axioms TensorEngine.LearningRateTransfer.Instance.gaussian_stein_tanh
#print axioms TensorEngine.LearningRateTransfer.Instance.F_factor
#print axioms TensorEngine.LearningRateTransfer.Instance.F_odd
#print axioms TensorEngine.LearningRateTransfer.Instance.one_step_unique_minimizer
#print axioms TensorEngine.LearningRateTransfer.Instance.transpose_input
#print axioms TensorEngine.LearningRateTransfer.Instance.updated_forward_input
#print axioms TensorEngine.LearningRateTransfer.Instance.updated_output_moment
