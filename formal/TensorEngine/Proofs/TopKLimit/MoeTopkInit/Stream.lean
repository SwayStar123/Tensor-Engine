/- The empirical Gram entering the router and the expert layers. -/
import TensorEngine.Proofs.TopKLimit.Defs
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.OpsReal

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.TopKLimit

variable {B N n d : ℕ}

instance weightLaw_isProbability (m d : ℕ) : IsProbabilityMeasure (Limits.weightLaw m d) := by
  unfold Limits.weightLaw
  infer_instance

instance moeLaw_isProbability (N n : ℕ) : IsProbabilityMeasure (moeLaw N n) := by
  unfold moeLaw
  infer_instance

private instance : ENNReal.HolderTriple 4 4 2 := ⟨by
  rw [show (4 : ENNReal) = 2 * 2 by norm_num, ENNReal.mul_inv (by simp) (by simp), ← two_mul,
    ← mul_assoc, ENNReal.mul_inv_cancel (by simp) (by simp), one_mul]⟩

/-- A Lipschitz activation of a linear Gaussian read has finite fourth moment. -/
lemma memLp_four_act_read {act : ℝ → ℝ} {L : NNReal} (hact : LipschitzWith L act)
    (x : Fin d → ℝ) :
    MemLp (fun z : Fin d → ℝ => act (∑ l, z l * x l)) 4 (Programs.stdPi d) := by
  let f (z : Fin d → ℝ) := ∑ l, z l * x l
  have hf : Continuous f := by
    unfold f
    fun_prop
  have hg (l : Fin d) : MemLp (fun z : Fin d → ℝ => z l) 4 (Programs.stdPi d) :=
    (memLp_id_gaussianReal (μ := 0) (v := 1) 4).comp_measurePreserving
      (measurePreserving_eval (fun _ => gaussianReal 0 1) l)
  have hlin : MemLp f 4 (Programs.stdPi d) :=
    memLp_finsetSum (f := fun i (z : Fin d → ℝ) => z i * x i) Finset.univ
      fun i _ => (hg i).mul_const (x i)
  have hb : MemLp (fun z => |act 0| + (L : ℝ) * ‖f z‖) 4 (Programs.stdPi d) :=
    (memLp_const (μ := Programs.stdPi d) |act 0|).add (hlin.norm.const_mul _)
  refine hb.mono' (hact.continuous.comp hf).aestronglyMeasurable
    (Filter.Eventually.of_forall fun z => ?_)
  have hz : |act (f z) - act 0| ≤ (L : ℝ) * |f z| := by
    simpa [Real.dist_eq] using hact.dist_le_mul (f z) 0
  rw [Real.norm_eq_abs]
  calc
    |act (f z)| = |(act (f z) - act 0) + act 0| := by ring_nf
    _ ≤ |act (f z) - act 0| + |act 0| := abs_add_le _ _
    _ ≤ |act 0| + (L : ℝ) * ‖f z‖ := by simpa [Real.norm_eq_abs, add_comm] using add_le_add_right hz |act 0|

/-- The stream is continuous in the initial weights. -/
lemma continuous_moeH {act : ℝ → ℝ} (hact : Continuous act) (x : Fin 2 → ℝ) :
    Continuous (fun θ : MoeW N n => moeH act θ x) := by
  unfold moeH moeH1 Ops.linear wU
  simp only [Ops.dot_eq, mul_one]
  fun_prop

/-- The stream Gram as a statistic of the first Gaussian matrix alone. -/
theorem streamGram_input_inProb {act : ℝ → ℝ} {L : NNReal} (hact : LipschitzWith L act)
    (xs : Fin B → Fin 2 → ℝ) (b b' : Fin B) :
    InProbTo (fun n => Limits.weightLaw n 2)
      (fun n U => (1 / (n : ℝ)) * ∑ i,
        act (∑ l, U i l * xs b l) * act (∑ l, U i l * xs b' l))
      (streamKer act xs b b') := by
  let ψ (z : Fin 2 → ℝ) := act (∑ l, z l * xs b l) * act (∑ l, z l * xs b' l)
  have hψ : MemLp ψ 2 (Programs.stdPi 2) :=
    (memLp_four_act_read hact (xs b)).mul (memLp_four_act_read hact (xs b'))
  simpa only [Programs.CvP, InProbTo, Programs.stdPi, Limits.weightLaw, ψ, div_eq_inv_mul, one_mul, mul_one, streamKer] using
    Programs.CvP.pi_mean (Programs.stdPi 2) hψ

/-- The first Gaussian matrix has iid rows, so its activated Gram obeys the weak LLN. -/
theorem streamGram_inProb {act : ℝ → ℝ} {L : NNReal} (hact : LipschitzWith L act)
    (xs : Fin B → Fin 2 → ℝ) (b b' : Fin B) :
    InProbTo (moeLaw N)
      (fun n θ => (1 / (n : ℝ)) * ∑ i, moeH act θ (xs b) i * moeH act θ (xs b') i)
      (streamKer act xs b b') := by
  have ht := Programs.CvP.transport (μ' := moeLaw N) (f := fun _ θ => wU θ)
    (fun _ => measurable_fst) (fun n => by
      unfold wU moeLaw
      rw [Measure.map_fst_prod, measure_univ, one_smul]) (streamGram_input_inProb hact xs b b')
  exact Programs.CvP.congr (fun n θ => by
    simp [moeH, moeH1, Ops.linear]) ht

end TensorEngine.TopKLimit
