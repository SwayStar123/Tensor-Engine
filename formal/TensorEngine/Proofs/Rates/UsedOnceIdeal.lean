import TensorEngine.Proofs.Rates.UsedOnceDefs
import TensorEngine.Proofs.Rates.Gaussian
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.K4

/-! The ideal (limit-scale) program in ξ-space: the rows of the columns Ξ_0, ..., Ξ_(k-1) are iid `stdPi k`, so the
mean square of x*_i = ψ(√v ⊙ row_i) is an iid average (`xi_rms_dev`), and the identity functional
Σ_j a_j √v_j Ξ_j i has mean square within 2Q/n of Q = Σ a_j² v_j (`xi_linear_rms_dev`). -/

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Rates

open Limits Programs

/-! ### Rows of ξ-space -/

instance xiLaw_isProbabilityMeasure (n k : ℕ) : IsProbabilityMeasure (xiLaw n k) := by
  induction k with
  | zero => exact (inferInstance : IsProbabilityMeasure (Measure.dirac ()))
  | succ k ih => exact (inferInstance : IsProbabilityMeasure ((xiLaw n k).prod (stdPi n)))

/-- Row i of the n × k array of columns: `xiRow n k Ξ i j = Ξ_j i`. -/
def xiRow (n : ℕ) : (k : ℕ) → XSpace n k → Fin n → Fin k → ℝ
  | 0 => fun _ _ j => j.elim0
  | k + 1 => fun ω => snocCol (xiRow n k ω.1, ω.2)

lemma measurable_xiRow (n : ℕ) : ∀ k, Measurable (xiRow n k)
  | 0 => measurable_const
  | k + 1 => (measurable_snocCol n k).comp (((measurable_xiRow n k).comp measurable_fst).prodMk measurable_snd)

/-- The rows of ξ-space are iid `stdPi k`: the array of columns has the law `weightLaw n k`. -/
theorem xiLaw_map_xiRow (n : ℕ) : ∀ k, (xiLaw n k).map (xiRow n k) = weightLaw n k
  | 0 => by
      have hq : IsProbabilityMeasure (weightLaw n 0) := by
        unfold weightLaw
        infer_instance
      ext s hs
      rcases s.eq_empty_or_nonempty with rfl | ⟨x, hx⟩
      · simp
      · have : s = Set.univ := Set.eq_univ_of_forall fun y => by
          have : y = x := funext fun i => funext fun j => j.elim0
          rwa [this]
        rw [this, measure_univ, measure_univ]
  | k + 1 => by
      calc (xiLaw n (k + 1)).map (xiRow n (k + 1))
          = ((xiLaw n k).prod (stdPi n)).map (snocCol ∘ Prod.map (xiRow n k) id) := rfl
        _ = (((xiLaw n k).prod (stdPi n)).map (Prod.map (xiRow n k) id)).map snocCol :=
            (Measure.map_map (measurable_snocCol n k) ((measurable_xiRow n k).prodMap measurable_id)).symm
        _ = weightLaw n (k + 1) := by
            rw [← Measure.map_prod_map _ _ (measurable_xiRow n k) measurable_id, xiLaw_map_xiRow n k,
              Measure.map_id]
            exact (weightLaw_eq_snocCol n k).symm

/-! ### An iid average over the rows -/

/-- E ((1/n) Σ_i f(row_i) − c)² = Var f / n + (E f − c)² (lower integral: no integrability side condition). -/
lemma xi_avg_sq_dev {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (hL2 : MemLp f 2 (stdPi k)) {n : ℕ}
    (hn : 0 < n) (c : ℝ) :
    ∫⁻ Ξ, ENNReal.ofReal (((∑ i, f (xiRow n k Ξ i)) / n - c) ^ 2) ∂(xiLaw n k)
      = ENNReal.ofReal (Var[f; stdPi k] / n + (∫ x, f x ∂(stdPi k) - c) ^ 2) := by
  set ν := (stdPi k).map f
  have hmem : MemLp id 2 ν := (memLp_map_measure_iff aestronglyMeasurable_id hf.aemeasurable).2 hL2
  have h := pi_avg_sq_dev ν hmem hn c
  have hpi : Measure.pi (fun _ : Fin n => ν)
      = (Measure.pi fun _ : Fin n => stdPi k).map (fun y i => f (y i)) :=
    (Measure.pi_map_pi (fun _ => hf.aemeasurable)).symm
  have hF : Measurable (fun y : Fin n → Fin k → ℝ => fun i => f (y i)) :=
    measurable_pi_iff.2 fun i => hf.comp (measurable_pi_apply i)
  have hG : Measurable (fun y : Fin n → ℝ => ENNReal.ofReal (((∑ i, id (y i)) / n - c) ^ 2)) := by
    fun_prop
  rw [hpi, lintegral_map hG hF, variance_map aemeasurable_id hf.aemeasurable,
    integral_map hf.aemeasurable aestronglyMeasurable_id] at h
  have hG' : Measurable (fun y : Fin n → Fin k → ℝ => ENNReal.ofReal (((∑ i, f (y i)) / n - c) ^ 2)) := by
    fun_prop
  rw [← lintegral_map hG' (measurable_xiRow n k), xiLaw_map_xiRow]
  exact h
