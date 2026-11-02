import TensorEngine.Proofs.CLT.NetworkMlp

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Programs Programs.GenX

/-- The input and hidden weights jointly have iid standard Gaussian entries at every width. -/
theorem init_weights_gaussian (n : ℕ) :
    (matsLaw 3 n).map (fun W => Sum.elim
      (fun p : Fin n × Fin 2 => initU W p.1 p.2)
      (fun p : Fin n × Fin n => blk W 2 p.1 p.2)) =
      stdG ((Fin n × Fin 2) ⊕ (Fin n × Fin n)) := by
  let C : ((Fin n × Fin 2) ⊕ (Fin n × Fin n)) → Idx 3 n → ℝ := fun i a =>
    Sum.elim
      (fun p : Fin n × Fin 2 => if a.1 = p.2.castSucc ∧ a.2.1 = p.1 then 1 / Real.sqrt n else 0)
      (fun p : Fin n × Fin n => if a = (2, p.1, p.2) then 1 else 0) i
  have hC : ∀ i j, ∑ a, C i a * C j a = if i = j then 1 else 0 := by
    intro i j
    rcases i with ⟨i, u⟩ | ⟨i, u⟩ <;> rcases j with ⟨j, v⟩ | ⟨j, v⟩
    all_goals have hn : 0 < n := Nat.zero_lt_of_lt i.isLt
    · by_cases hi : i = j
      · subst j
        by_cases hu : u = v
        · subst v
          simp [C, Fintype.sum_prod_type, ite_and, ← sq, Real.sq_sqrt (Nat.cast_nonneg n)]
          rw [Finset.sum_comm]
          simp [Nat.cast_ne_zero.mpr hn.ne']
        · simp [C, Fintype.sum_prod_type, ite_and, mul_ite, ite_mul, hu, Ne.symm hu]
      · simp [C, Fintype.sum_prod_type, ite_and, mul_ite, ite_mul, hi, Ne.symm hi]
    · have hu : u.castSucc ≠ (2 : Fin 3) := by fin_cases u <;> decide
      simp [C, ite_and, mul_ite, Ne.symm hu]
    · have hv : v.castSucc ≠ (2 : Fin 3) := by fin_cases v <;> decide
      simp [C, Fintype.sum_prod_type, ite_and, mul_ite, ite_mul, hv]
    · simp [C, ite_and, mul_ite, eq_comm]
  have h := Blocks.map_orth_family C hC
  have heq : (fun W : Idx 3 n → ℝ => fun i => ∑ a, C i a * W a) =
      fun W => Sum.elim (fun p : Fin n × Fin 2 => initU W p.1 p.2)
        (fun p : Fin n × Fin n => blk W 2 p.1 p.2) := by
    funext W i
    rcases i with ⟨i, u⟩ | ⟨i, u⟩
    · fin_cases u <;> simp [C, Fintype.sum_prod_type, ite_and, initU,
        Ops.linear_apply, blk, Finset.mul_sum, mul_comm]
      all_goals rw [Finset.sum_comm]
      all_goals simp
    · simp [C, blk]
  simpa only [stdG_idx, heq] using h

#print axioms init_weights_gaussian

end TensorEngine.CLT
