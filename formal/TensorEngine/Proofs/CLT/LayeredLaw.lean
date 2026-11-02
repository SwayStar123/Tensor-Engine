/- Measurability of a layer's input energy and of its executed preactivations. -/
import Mathlib.MeasureTheory.Constructions.BorelSpace.Basic
import TensorEngine.OpsReal

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.CLT

open Limits Programs

lemma measurable_meanSquare_comp {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}
    {h : Ω → Fin n → ℝ} (hh : Measurable h) :
    Measurable (fun ω => Ops.meanSquare n (h ω)) := by
  have he : (fun ω => Ops.meanSquare n (h ω)) = fun ω => (∑ i, h ω i ^ 2) / n :=
    funext fun ω => Ops.meanSquare_eq _ _
  rw [he]
  exact (Finset.measurable_sum _ fun i _ =>
    ((measurable_pi_apply i).comp hh).pow_const 2).div_const _

lemma measurable_linear_step {Ω : Type*} [MeasurableSpace Ω] {n d : ℕ}
    {a : Ω → Fin d → ℝ} (ha : Measurable a) (σ : ℝ) :
    Measurable (fun p : Ω × (Fin n → Fin d → ℝ) =>
      Ops.linear (σ / Real.sqrt d) p.2 (a p.1)) := by
  refine measurable_pi_iff.2 fun i => ?_
  simp only [Ops.linear_apply]
  exact (Finset.measurable_sum _ fun j _ =>
    ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp measurable_snd)).mul
      ((measurable_pi_apply j).comp (ha.comp measurable_fst))).mul_const _

end TensorEngine.CLT
