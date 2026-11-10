/- Witness for `attention_linearized_moment`: Rademacher rows (`n = m = 1`, `d = 2`, σ² = 2) for the query, key and
   value maps from disjoint coins, the inputs `gramInputs` (T = 3, C = [[1,0,1],[0,1,0],[1,0,1]]), base scores 0
   (uniform causal weights 1/3 at the last position), factor c = 1/2 (λ = 1): m = P = 5/9, A = 16/81, so
   E o² = 2 (5/9 + 16/81) = 122/81, strictly between σv² (m + λP)/(1 + 2λ) = 20/27 and σv² (m + λP) = 20/9.
   With the causal mask: the same inputs at query position 1 attend keys 0 and 1 only (key 2 = key 0 is masked):
   weights (1/2, 1/2, 0), m = P = 1/2, A = 1/4, E o² = 2 (1/2 + 1/4) = 3/2, between 2/3 and 2. -/
import TensorEngine.Proofs.AttentionScale.Moment
import TensorEngine.Proofs.Recurrence.SharedProjectionWitness

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.AttentionScale

open TensorEngine.Ops TensorEngine.DeltaMemory

lemma signRow_mean (k : Slot) (i : Fin 1) (a : Fin 2) : ∫ ω, signRow k ω i a ∂coins 2 = 0 := by
  simp only [signRow]
  rw [integral_coins_eval (a, k) coinSign]
  simp [coinSign]

lemma signQuery_indep_signKeys : IndepFun (signRow .beta) (signRow .key) (coins 2) :=
  signRow_indep .beta (fun f _ a => f (a, .key)) _ rfl (by fun_prop) fun f f' h => by funext _ a; exact h _ (by simp)

lemma signValues_indep : IndepFun (signRow .value) (fun ω => (signRow .beta ω, signRow .key ω)) (coins 2) :=
  signRow_indep .value (fun f => (fun _ a => f (a, .beta), fun _ a => f (a, .key))) _ rfl (by fun_prop)
    fun f f' h => by
      ext _ a
      exacts [h _ (by simp), h _ (by simp)]

lemma uniform_weights : causalSoftmaxRow (2 : Fin 3) (fun _ => (0 : ℝ)) = fun _ => 1 / 3 := funext fun k => by
  rw [causalSoftmaxRow_const]
  fin_cases k <;> norm_num

/-- `m = 5/9`, `A = 16/81`, `P = 5/9` for `gramInputs` under uniform weights: `A ≠ P`. -/
lemma witness_statistics :
    meanSq gramInputs (fun _ => 1 / 3) = 5 / 9 ∧ linCoef gramInputs (fun _ => 1 / 3) = 16 / 81 ∧
      gramQuad gramInputs (fun _ => 1 / 3) = 5 / 9 := by
  refine ⟨?_, ?_, ?_⟩ <;>
    simp [meanSq, linCoef, gramW, gram, gramQuad, gramInputs, Fin.sum_univ_three, Fin.sum_univ_two] <;> norm_num

/-- Witness: E o² = 122/81 for the linearised output, against σv² (m + λP) = 20/9 and its 1/(1 + 2λ) floor 20/27. -/
theorem attention_linearized_witness :
    ∫ ω, (attend (causalSoftmaxRow 2 (fun _ => 0)) (fun s => linear 1 (signRow .value ω) (gramInputs s) 0)
        + attend (causalSoftmaxBackRow 2 (fun _ => 0)
            (contract (1 / 2) (fun t => linear 1 (signRow .beta ω) (gramInputs t))
              (fun s => linear 1 (signRow .key ω) (gramInputs s)) 2))
          (fun s => linear 1 (signRow .value ω) (gramInputs s) 0)) ^ 2 ∂coins 2 = 122 / 81 ∧
      2 * (meanSq gramInputs (fun _ => 1 / 3) + 1 * gramQuad gramInputs (fun _ => 1 / 3)) = 20 / 9 := by
  obtain ⟨hm, hA, hP⟩ := witness_statistics
  refine ⟨?_, by rw [hm, hP]; norm_num⟩
  rw [attention_linearized_moment (signRow .beta) (signRow .key) (signRow .value) signQuery_indep_signKeys
    signValues_indep (signRow_L2 .beta) (signRow_L2 .key) (Real.sqrt 2) (Real.sqrt 2) (Real.sqrt 2) 0
    (signRow_L2 .value 0) (fun i i' a b => by rw [signRow_cov]; simp [Subsingleton.elim i i'])
    (fun i => signRow_cov .key i i) (signRow_mean .key) (signRow_cov .value 0 0) gramInputs (1 / 2) (fun _ => 0) 2,
    uniform_weights, hm, hA, Real.sq_sqrt (by norm_num)]
  have hg : gram gramInputs 2 2 = 1 := by simp [gram, gramInputs, Fin.sum_univ_two]
  rw [hg]
  norm_num

lemma masked_weights : causalSoftmaxRow (1 : Fin 3) (fun _ => (0 : ℝ)) = ![1 / 2, 1 / 2, 0] := funext fun k => by
  rw [causalSoftmaxRow_const]
  fin_cases k <;> norm_num

/-- `m = 1/2`, `A = 1/4`, `P = 1/2` for `gramInputs` under the masked weights `(1/2, 1/2, 0)`. -/
lemma witness_statistics_masked :
    meanSq gramInputs ![1 / 2, 1 / 2, 0] = 1 / 2 ∧ linCoef gramInputs ![1 / 2, 1 / 2, 0] = 1 / 4 ∧
      gramQuad gramInputs ![1 / 2, 1 / 2, 0] = 1 / 2 := by
  refine ⟨?_, ?_, ?_⟩ <;>
    simp [meanSq, linCoef, gramW, gram, gramQuad, gramInputs, Fin.sum_univ_three, Fin.sum_univ_two] <;> norm_num

/-- Masked witness: query position 1 of `gramInputs` (key 2 masked, weight 0) has E o² = 3/2 for the linearised
    output, against σv² (m + λP) = 2 and its 1/(1 + 2λ) floor 2/3. -/
theorem attention_linearized_witness_masked :
    causalSoftmaxRow (1 : Fin 3) (fun _ => (0 : ℝ)) 2 = 0 ∧
      ∫ ω, (attend (causalSoftmaxRow 1 (fun _ => 0)) (fun s => linear 1 (signRow .value ω) (gramInputs s) 0)
        + attend (causalSoftmaxBackRow 1 (fun _ => 0)
            (contract (1 / 2) (fun t => linear 1 (signRow .beta ω) (gramInputs t))
              (fun s => linear 1 (signRow .key ω) (gramInputs s)) 1))
          (fun s => linear 1 (signRow .value ω) (gramInputs s) 0)) ^ 2 ∂coins 2 = 3 / 2 ∧
      2 * (meanSq gramInputs ![1 / 2, 1 / 2, 0] + 1 * gramQuad gramInputs ![1 / 2, 1 / 2, 0]) = 2 := by
  obtain ⟨hm, hA, hP⟩ := witness_statistics_masked
  refine ⟨by rw [masked_weights]; rfl, ?_, by rw [hm, hP]; norm_num⟩
  rw [attention_linearized_moment (signRow .beta) (signRow .key) (signRow .value) signQuery_indep_signKeys
    signValues_indep (signRow_L2 .beta) (signRow_L2 .key) (Real.sqrt 2) (Real.sqrt 2) (Real.sqrt 2) 0
    (signRow_L2 .value 0) (fun i i' a b => by rw [signRow_cov]; simp [Subsingleton.elim i i'])
    (fun i => signRow_cov .key i i) (signRow_mean .key) (signRow_cov .value 0 0) gramInputs (1 / 2) (fun _ => 0) 1,
    masked_weights, hm, hA, Real.sq_sqrt (by norm_num)]
  have hg : gram gramInputs 1 1 = 1 := by simp [gram, gramInputs, Fin.sum_univ_two]
  rw [hg]
  norm_num

end TensorEngine.AttentionScale
