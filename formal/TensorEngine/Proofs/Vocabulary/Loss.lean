/-
Cross-entropy at init: `ln V + mean z - z_y ≤ -ln p_y ≤ ln V + max z - z_y`, and `E[-ln p_y] ≤ ln V + σ²/2`
under a moment-generating envelope and a centred target logit (`softmax_init_loss_identity`).
-/
import TensorEngine.Generated.Vocabulary
import Mathlib.Analysis.Convex.Jensen
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic

open MeasureTheory

namespace TensorEngine.Vocabulary

variable {V : ℕ}

lemma sum_exp_pos (z : Fin V → ℝ) (y : Fin V) : 0 < ∑ k, Real.exp (z k) :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨y, Finset.mem_univ y⟩

/-- The cross-entropy is the log-partition minus the target logit. -/
lemma neg_log_softmax (z : Fin V → ℝ) (y : Fin V) :
    -Real.log (Real.exp (z y) / ∑ k, Real.exp (z k)) = Real.log (∑ k, Real.exp (z k)) - z y := by
  rw [Real.log_div (Real.exp_ne_zero _) (sum_exp_pos z y).ne', Real.log_exp]
  ring

lemma log_sum_exp_le (z : Fin V → ℝ) (y : Fin V) (Z : ℝ) (hz : ∀ k, z k ≤ Z) :
    Real.log (∑ k, Real.exp (z k)) ≤ Real.log V + Z := by
  have hV : (0 : ℝ) < V := by exact_mod_cast y.pos
  have h : ∑ k, Real.exp (z k) ≤ V * Real.exp Z := by
    simpa using Finset.sum_le_sum (s := Finset.univ) fun k _ => Real.exp_le_exp.2 (hz k)
  have := Real.log_le_log (sum_exp_pos z y) h
  rwa [Real.log_mul hV.ne' (Real.exp_ne_zero _), Real.log_exp] at this

/-- Jensen for `exp` with uniform weights. -/
lemma le_log_sum_exp (z : Fin V → ℝ) (y : Fin V) :
    Real.log V + (∑ k, z k) / V ≤ Real.log (∑ k, Real.exp (z k)) := by
  have hV : (0 : ℝ) < V := by exact_mod_cast y.pos
  have h := convexOn_exp.map_sum_le (t := Finset.univ) (w := fun _ : Fin V => (V : ℝ)⁻¹) (p := z)
    (fun _ _ => by positivity) (by simp [hV.ne']) (fun _ _ => Set.mem_univ _)
  simp only [smul_eq_mul, ← Finset.mul_sum] at h
  have h' : V * Real.exp ((∑ k, z k) / V) ≤ ∑ k, Real.exp (z k) := by
    rw [div_eq_inv_mul]
    exact (le_inv_mul_iff₀ hV).1 h
  have := Real.log_le_log (by positivity) h'
  rwa [Real.log_mul hV.ne' (Real.exp_ne_zero _), Real.log_exp] at this

/-- The expected cross-entropy is at most `ln V + σ²/2`. -/
lemma integral_neg_log_softmax_le {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    (z : Ω → Fin V → ℝ) (y : Fin V) (σ : ℝ) (hz : ∀ k, Integrable (fun ω => z ω k) μ)
    (he : ∀ k, Integrable (fun ω => Real.exp (z ω k)) μ)
    (hmgf : ∀ k, ∫ ω, Real.exp (z ω k) ∂μ ≤ Real.exp (σ ^ 2 / 2)) (hy : ∫ ω, z ω y ∂μ = 0) :
    ∫ ω, -Real.log (Real.exp (z ω y) / ∑ k, Real.exp (z ω k)) ∂μ ≤ Real.log V + σ ^ 2 / 2 := by
  have hV : (0 : ℝ) < V := by exact_mod_cast y.pos
  set S : Ω → ℝ := fun ω => ∑ k, Real.exp (z ω k) with hS
  have hSpos : ∀ ω, 0 < S ω := fun ω => sum_exp_pos (z ω) y
  have hSint : Integrable S μ := integrable_finsetSum _ fun k _ => he k
  set c := ∫ ω, S ω ∂μ with hc
  have hcsum : c = ∑ k, ∫ ω, Real.exp (z ω k) ∂μ := integral_finsetSum _ fun k _ => he k
  have hcpos : 0 < c := by
    rw [hcsum]
    exact Finset.sum_pos (fun k _ => integral_exp_pos (he k)) ⟨y, Finset.mem_univ y⟩
  have hcle : c ≤ V * Real.exp (σ ^ 2 / 2) := by
    rw [hcsum]
    simpa using Finset.sum_le_sum (s := Finset.univ) fun k _ => hmgf k
  -- `z_y ≤ log S ≤ S` makes `log S` integrable
  have hLint : Integrable (fun ω => Real.log (S ω)) μ := by
    refine Integrable.mono' ((hz y).abs.add hSint)
      (Real.measurable_log.comp_aemeasurable hSint.aemeasurable).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => ?_)
    have hlo : z ω y ≤ Real.log (S ω) := by
      have h := Finset.single_le_sum (f := fun k => Real.exp (z ω k)) (fun k _ => (Real.exp_pos _).le)
        (Finset.mem_univ y)
      simpa using Real.log_le_log (Real.exp_pos _) h
    have hhi : Real.log (S ω) ≤ S ω := Real.log_le_self (hSpos ω).le
    rw [Real.norm_eq_abs, abs_le, Pi.add_apply]
    constructor
    · linarith [neg_abs_le (z ω y), hSpos ω]
    · linarith [abs_nonneg (z ω y)]
  -- tangent line of `log` at `c`
  have htan : ∀ ω, Real.log (S ω) ≤ Real.log c - 1 + S ω / c := fun ω => by
    have h := Real.log_le_sub_one_of_pos (div_pos (hSpos ω) hcpos)
    rw [Real.log_div (hSpos ω).ne' hcpos.ne'] at h
    linarith
  have hlog : ∫ ω, Real.log (S ω) ∂μ ≤ Real.log c := by
    have hg : Integrable (fun ω => Real.log c - 1 + S ω / c) μ :=
      (integrable_const _).add (hSint.div_const c)
    refine (integral_mono hLint hg htan).trans_eq ?_
    rw [integral_add (integrable_const _) (hSint.div_const c), integral_div, ← hc, div_self hcpos.ne']
    simp
  have hfun : (fun ω => -Real.log (Real.exp (z ω y) / ∑ k, Real.exp (z ω k)))
      = fun ω => Real.log (S ω) - z ω y := funext fun ω => neg_log_softmax (z ω) y
  rw [hfun, integral_sub hLint (hz y), hy, sub_zero]
  have := Real.log_le_log hcpos hcle
  rw [Real.log_mul hV.ne' (Real.exp_ne_zero _), Real.log_exp] at this
  exact hlog.trans this

theorem softmax_init_loss : softmax_init_loss_identity := by
  refine ⟨fun V z y Z hz => ?_, ?_⟩
  · rw [neg_log_softmax]
    exact ⟨sub_le_sub_right (log_sum_exp_le z y Z hz) _, sub_le_sub_right (le_log_sum_exp z y) _⟩
  · intro Ω _ _ V z y σ hint hmgf hy
    exact integral_neg_log_softmax_le z y σ hint.1 hint.2 hmgf hy

end TensorEngine.Vocabulary
