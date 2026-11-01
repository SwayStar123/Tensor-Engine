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

lemma xiRow_succ_apply (n k : ℕ) (ω : XSpace n (k + 1)) (i : Fin n) (j : Fin k) :
    xiRow n (k + 1) ω i j.castSucc = xiRow n k ω.1 i j := by
  simp [xiRow, snocCol]

lemma xiRow_succ_last (n k : ℕ) (ω : XSpace n (k + 1)) (i : Fin n) :
    xiRow n (k + 1) ω i (Fin.last k) = ω.2 i := by
  simp [xiRow, snocCol]

/-- The rows of ξ-space are iid `stdPi k`: the array of columns has the law `weightLaw n k`. -/
theorem xiLaw_map_xiRow (n : ℕ) : ∀ k, (xiLaw n k).map (xiRow n k) = weightLaw n k
  | 0 => by
      have hp : IsProbabilityMeasure ((xiLaw n 0).map (xiRow n 0)) :=
        Measure.isProbabilityMeasure_map (measurable_xiRow n 0).aemeasurable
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
      have hcomp : xiRow n (k + 1) = snocCol ∘ Prod.map (xiRow n k) id := rfl
      show ((xiLaw n k).prod (stdPi n)).map (xiRow n (k + 1)) = _
      rw [hcomp, ← Measure.map_map (measurable_snocCol n k)
        ((measurable_xiRow n k).prodMap measurable_id)]
      have h : ((xiLaw n k).prod (stdPi n)).map (Prod.map (xiRow n k) id)
          = ((xiLaw n k).map (xiRow n k)).prod ((stdPi n).map id) :=
        (Measure.map_prod_map _ _ (measurable_xiRow n k) measurable_id).symm
      rw [h, xiLaw_map_xiRow n k, Measure.map_id]
      exact (weightLaw_eq_snocCol n k).symm
