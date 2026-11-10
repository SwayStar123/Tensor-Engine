import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.SpecialFunctions.Artanh
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Integral.IntegralEqImproper
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.Topology.Order.IntermediateValue
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.Programs.General.X.MlpTDefs

/-! One-step tanh instance: Gaussian moments, the column/row laws and their zero-step values. -/

open MeasureTheory ProbabilityTheory
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

/-- The standard Gaussian used by the program's initialization. -/
abbrev γ : Measure ℝ := gaussianReal 0 1

/-- The actual derivative of the tanh activation. -/
abbrev d (x : ℝ) : ℝ := 1 - Real.tanh x ^ 2

lemma d_bounds (x : ℝ) : 0 ≤ d x ∧ d x ≤ 1 := by
  have h0 := sq_nonneg (Real.tanh x)
  have h1 := (Real.tanh_sq_lt_one x).le
  constructor <;> dsimp [d] <;> linarith

lemma abs_d_le (x : ℝ) : |d x| ≤ 1 := by
  rw [abs_of_nonneg (d_bounds x).1]
  exact (d_bounds x).2

lemma continuous_d : Continuous d :=
  continuous_const.sub (continuous_tanh'.pow 2)

lemma integrable_bounded {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsFiniteMeasure μ]
    {f : Ω → ℝ} (hf : AEStronglyMeasurable f μ) {B : ℝ} (hb : ∀ x, |f x| ≤ B) :
    Integrable f μ :=
  (integrable_const B).mono' hf (Filter.Eventually.of_forall fun x => by simpa using hb x)

lemma integrable_tanh_sq {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsFiniteMeasure μ]
    {h : Ω → ℝ} (hh : Measurable h) : Integrable (fun x => Real.tanh (h x) ^ 2) μ := by
  apply integrable_bounded (B := 1) ((continuous_tanh'.measurable.comp hh).pow_const 2).aestronglyMeasurable
  intro x
  rw [abs_of_nonneg (sq_nonneg _)]
  exact (Real.tanh_sq_lt_one (h x)).le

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

/-- The one-step tangent coefficient `K = A 0 = χ + β(q + α)`. -/
def K : ℝ := chi + beta * (q + alpha)

lemma continuous_H : Continuous H := continuous_const.mul continuous_id

lemma moment_bounds {h : ℝ → ℝ} (hh : Measurable h) :
    0 ≤ (∫ z, Real.tanh (h z) ^ 2 ∂γ) ∧ (∫ z, Real.tanh (h z) ^ 2 ∂γ) ≤ 1 := by
  constructor
  · exact integral_nonneg fun _ => sq_nonneg _
  · calc
      _ ≤ ∫ _ : ℝ, (1 : ℝ) ∂γ :=
        integral_mono (integrable_tanh_sq hh) (integrable_const 1) fun z => (Real.tanh_sq_lt_one (h z)).le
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
        have h0 := sq_nonneg (Real.tanh (h z))
        have h1 := (Real.tanh_sq_lt_one (h z)).le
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

/-- The elementary bound (34) of docs/research/lr_transfer_instance.md. -/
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

lemma d_lipschitz (x z : ℝ) : |d x - d z| ≤ 2 * |x - z| := by
  have he : d x - d z = -(Real.tanh x - Real.tanh z) * (Real.tanh x + Real.tanh z) := by
    dsimp [d]
    ring
  rw [he, abs_mul, abs_neg]
  have hb : |Real.tanh x + Real.tanh z| ≤ 2 :=
    (abs_add_le _ _).trans (by linarith [(Real.abs_tanh_lt_one x).le, (Real.abs_tanh_lt_one z).le])
  nlinarith [mul_le_mul (abs_tanh_sub_le x z) hb (abs_nonneg _) (abs_nonneg (x - z))]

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

/-- The one-step output law (3) of docs/research/lr_transfer_instance.md. -/
def F (s : ℝ) : ℝ :=
  ∫ w, (w.2 + s * Real.tanh (H w.1.1)) * Real.tanh (Hplus s w) ∂rowLaw

/-- The Stein coefficient (32) of docs/research/lr_transfer_instance.md. -/
def A (s : ℝ) : ℝ :=
  (C s + D s) * (∫ w, d (H w.1.1) * d (Hplus s w) ∂rowLaw) +
    ∫ w, Real.tanh (H w.1.1) * Real.tanh (Hplus s w) ∂rowLaw

lemma continuous_u (s : ℝ) : Continuous (u s) :=
  continuous_fst.add ((continuous_const.mul (continuous_d.comp continuous_fst)).mul
    (continuous_const.mul continuous_snd))

lemma continuous_X (s : ℝ) : Continuous (X s) := continuous_tanh'.comp (continuous_u s)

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
      (continuous_tanh'.comp (continuous_H.comp (continuous_fst.comp continuous_fst))))).mul
        (continuous_tanh'.comp (continuous_Hplus s))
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
    (((continuous_tanh'.comp continuous_fst).mul (continuous_X s)).measurable.aestronglyMeasurable)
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

end TensorEngine.LearningRateTransfer.Instance
