/- Measurability of the embedded program from measurable block nonlinearities (the hypothesis of the exact
   resampling law: no regularity beyond measurability). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Blocks.PL

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX

/-- Measurability of a function of (moments, row) in the form used by `momF` / `xM`. -/
def JointMeas (f : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) : Prop :=
  ∀ a, Measurable (fun p : (Fin a → ℝ) × (Fin a → ℝ) => f a p.1 p.2)

variable {D : ℕ} (S : Spec D)

lemma measurable_rd {N : ℕ} (e : ℕ) : Measurable (fun v : Fin N → ℝ => rd v e) := by
  unfold rd
  by_cases h : e < N
  · simp only [dif_pos h]
    exact measurable_pi_apply _
  · simp only [dif_neg h]
    exact measurable_const

lemma measurable_asmRow {N : ℕ} (t : ℕ) : Measurable (fun v : Fin N → ℝ => asmRow D v t) := by
  refine measurable_pi_iff.2 fun a => ?_
  exact Finset.measurable_sum _ fun b _ => measurable_rd _

lemma measurable_mrect {N : ℕ} (k : ℕ) : Measurable (fun v : Fin N → ℝ => mrect D v k) :=
  measurable_pi_iff.2 fun t => measurable_rd _

lemma jointMeas_eφ (h : BlockMeas S) : JointMeas (eφ S) := by
  intro a
  by_cases hv : (S.sub a).1.val < S.outD (a / (D * D)) ∧ (S.sub a).2.val < S.inD (a / (D * D))
  · simp only [eφ, if_pos hv]
    exact ((h (a / (D * D))).1 (S.sub a).2).comp
      (((measurable_mrect (D := D) _).comp measurable_fst).prodMk
        (measurable_pi_iff.2 fun t => (measurable_asmRow (D := D) _).comp measurable_snd))
  · simp only [eφ, if_neg hv]
    exact measurable_const

lemma jointMeas_eψ (h : BlockMeas S) : JointMeas (eψ S) := by
  intro a
  by_cases hv : a % (D * D) = 0
  · simp only [eψ, if_pos hv]
    exact (h (a / (D * D))).2.comp
      (((measurable_mrect (D := D) _).comp measurable_fst).prodMk
        (measurable_pi_iff.2 fun t => (measurable_asmRow (D := D) _).comp measurable_snd))
  · simp only [eψ, if_neg hv]
    exact measurable_const

lemma meas_emb (h : BlockMeas S) : Meas (xM (eσ S) (eφ S) (eψ S)) :=
  meas_xM_of_meas _ (jointMeas_eφ S h) (jointMeas_eψ S h)

end TensorEngine.Blocks
