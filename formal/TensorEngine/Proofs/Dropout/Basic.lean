/- Dropout: the centred mask `m / q - 1` of a {0, 1}-mask of mean `q`: its moments, and the factorisation of
   `E[g(masks) h(data)]` through independence of the mask vector and the data. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FunProp

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.DropoutProofs

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- Independence of two random elements factors the expectation of a product of functions of them
(no integrability needed: the Bochner integral of a non-integrable function is 0 on both sides). -/
lemma factor {ι β : Type*} [MeasurableSpace β] {M : Ω → ι → ℝ} {Z : Ω → β}
    (hM : Measurable M) (hZ : Measurable Z) (hind : IndepFun M Z)
    {g : (ι → ℝ) → ℝ} {h : β → ℝ} (hg : Measurable g) (hh : Measurable h) :
    ∫ ω, g (M ω) * h (Z ω) = (∫ ω, g (M ω)) * ∫ ω, h (Z ω) :=
  (hind.comp hg hh).integral_fun_mul_eq_mul_integral (hg.comp hM).aestronglyMeasurable
    (hh.comp hZ).aestronglyMeasurable

/-- A {0, 1}-valued measurable function is integrable. -/
lemma mask_integrable {m : Ω → ℝ} (hm : Measurable m) (h01 : ∀ ω, m ω = 0 ∨ m ω = 1) :
    Integrable m (volume : Measure Ω) := by
  refine Integrable.of_bound hm.aestronglyMeasurable 1 (Filter.Eventually.of_forall fun ω => ?_)
  rcases h01 ω with h | h <;> simp [h]

/-- The mask is idempotent. -/
lemma mask_sq {m : Ω → ℝ} (h01 : ∀ ω, m ω = 0 ∨ m ω = 1) (ω : Ω) : m ω * m ω = m ω := by
  rcases h01 ω with h | h <;> simp [h]

/-- The centred mask has mean 0. -/
lemma centred_integral {m : Ω → ℝ} {q : ℝ} (hq : 0 < q) (hm : Measurable m)
    (h01 : ∀ ω, m ω = 0 ∨ m ω = 1) (hmq : ∫ ω, m ω = q) :
    ∫ ω, (m ω / q - 1) = 0 := by
  have hi := mask_integrable hm h01
  rw [integral_sub (hi.div_const q) (integrable_const _), integral_div, hmq]
  simp [hq.ne']

/-- The centred mask is in L². -/
lemma centred_memLp {m : Ω → ℝ} {q : ℝ} (hq : 0 < q) (hm : Measurable m) (h01 : ∀ ω, m ω = 0 ∨ m ω = 1) :
    MemLp (fun ω => m ω / q - 1) 2 := by
  refine MemLp.of_bound ((hm.div_const q).sub_const 1).aestronglyMeasurable (1 / q + 1)
    (Filter.Eventually.of_forall fun ω => ?_)
  have hinv : 0 ≤ 1 / q := by positivity
  rcases h01 ω with h | h
  · rw [h, zero_div, zero_sub, norm_neg, norm_one]; linarith
  · rw [h, Real.norm_eq_abs, abs_le]; constructor <;> linarith

/-- The centred mask has second moment `(1 - q) / q`. -/
lemma centred_sq_integral {m : Ω → ℝ} {q : ℝ} (hq : 0 < q) (hm : Measurable m)
    (h01 : ∀ ω, m ω = 0 ∨ m ω = 1) (hmq : ∫ ω, m ω = q) :
    ∫ ω, (m ω / q - 1) ^ 2 = (1 - q) / q := by
  have hi := mask_integrable hm h01
  have : (fun ω => (m ω / q - 1) ^ 2) = fun ω => (1 / q ^ 2 - 2 / q) * m ω + 1 := by
    funext ω
    have := mask_sq h01 ω
    field_simp
    nlinarith [this]
  rw [this, integral_add (hi.const_mul _) (integrable_const _), integral_const_mul, hmq]
  field_simp
  simp
  ring

/-- Two independent masks have uncorrelated centred values. -/
lemma centred_cross {m m' : Ω → ℝ} {q : ℝ} (hq : 0 < q) (hm : Measurable m) (hm' : Measurable m')
    (h01 : ∀ ω, m ω = 0 ∨ m ω = 1) (hmq : ∫ ω, m ω = q) (hind : IndepFun m m') :
    ∫ ω, (m ω / q - 1) * (m' ω / q - 1) = 0 := by
  have hφ : Measurable (fun t : ℝ => t / q - 1) := by fun_prop
  have := (hind.comp hφ hφ).integral_fun_mul_eq_mul_integral (hφ.comp hm).aestronglyMeasurable
    (hφ.comp hm').aestronglyMeasurable
  simp only [Function.comp] at this
  rw [this, centred_integral hq hm h01 hmq, zero_mul]

/-! ### Mask vector against data -/

variable {ι β : Type*} [Fintype ι] [MeasurableSpace β]

lemma vec_measurable {m : ι → Ω → ℝ} (hm : ∀ i, Measurable (m i)) :
    Measurable (fun ω j => m j ω) := Measurable.of_eval hm

/-- `E[(m_i / q - 1) h(Z)] = 0`. -/
lemma mix_linear {m : ι → Ω → ℝ} {Z : Ω → β} {q : ℝ} (hq : 0 < q) (hm : ∀ i, Measurable (m i))
    (hZ : Measurable Z) (h01 : ∀ i ω, m i ω = 0 ∨ m i ω = 1) (hmq : ∀ i, ∫ ω, m i ω = q)
    (hind : IndepFun (fun ω j => m j ω) Z) (i : ι) {h : β → ℝ} (hh : Measurable h) :
    ∫ ω, (m i ω / q - 1) * h (Z ω) = 0 := by
  have hg : Measurable (fun v : ι → ℝ => v i / q - 1) := by fun_prop
  have := factor (vec_measurable hm) hZ hind hg hh
  simp only at this
  rw [this, centred_integral hq (hm i) (h01 i) (hmq i), zero_mul]

/-- `E[(m_i / q - 1)(m_j / q - 1) h(Z)] = 0` for `i ≠ j` (pairwise independent masks). -/
lemma mix_cross {m : ι → Ω → ℝ} {Z : Ω → β} {q : ℝ} (hq : 0 < q) (hm : ∀ i, Measurable (m i))
    (hZ : Measurable Z) (h01 : ∀ i ω, m i ω = 0 ∨ m i ω = 1) (hmq : ∀ i, ∫ ω, m i ω = q)
    (hpair : ∀ i j, i ≠ j → IndepFun (m i) (m j))
    (hind : IndepFun (fun ω j => m j ω) Z) {i j : ι} (hij : i ≠ j) {h : β → ℝ}
    (hh : Measurable h) :
    ∫ ω, (m i ω / q - 1) * (m j ω / q - 1) * h (Z ω) = 0 := by
  have hg : Measurable (fun v : ι → ℝ => (v i / q - 1) * (v j / q - 1)) := by fun_prop
  have := factor (vec_measurable hm) hZ hind hg hh
  simp only at this
  rw [this, centred_cross hq (hm i) (hm j) (h01 i) (hmq i) (hpair i j hij),
    zero_mul]

/-- `E[(m_i / q - 1)^2 h(Z)] = (1 - q) / q E[h(Z)]`. -/
lemma mix_sq {m : ι → Ω → ℝ} {Z : Ω → β} {q : ℝ} (hq : 0 < q) (hm : ∀ i, Measurable (m i))
    (hZ : Measurable Z) (h01 : ∀ i ω, m i ω = 0 ∨ m i ω = 1) (hmq : ∀ i, ∫ ω, m i ω = q)
    (hind : IndepFun (fun ω j => m j ω) Z) (i : ι) {h : β → ℝ} (hh : Measurable h) :
    ∫ ω, (m i ω / q - 1) ^ 2 * h (Z ω) = (1 - q) / q * ∫ ω, h (Z ω) := by
  have hg : Measurable (fun v : ι → ℝ => (v i / q - 1) ^ 2) := by fun_prop
  have := factor (vec_measurable hm) hZ hind hg hh
  simp only at this
  rw [this, centred_sq_integral hq (hm i) (h01 i) (hmq i)]

end TensorEngine.DropoutProofs
