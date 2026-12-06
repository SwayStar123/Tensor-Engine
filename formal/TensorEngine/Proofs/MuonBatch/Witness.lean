/- Non-vacuity of `muon_batch_pivots`: for every number of steps T and every batch size B ≥ 1 there is a configuration
   (the B standard basis vectors of ℝ^B as inputs: Gram matrix = identity) whose Gram matrix is nonsingular, and tanh
   with the logistic loss satisfies the activation hypotheses (round 2's `tanh_logistic_hyps`, `tanh_logistic_T_hyps`);
   for its RidgeSep branch, d = 1 and the inputs x_b = (b + 1) for every B (`depCfg`). -/
import TensorEngine.Proofs.AdamBatch.Ridge
import TensorEngine.Proofs.SpanBatch.Cfg

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open SpanBatch

/-- T steps, batch size B, inputs e_0, .., e_(B−1) ∈ ℝ^B. -/
def witnessCfg (T B : ℕ) : Cfg := ⟨T, B, B, fun b k => if (k : ℕ) = b then 1 else 0⟩

theorem witness_gram_det {T B : ℕ} :
    (Matrix.of fun a b : Fin B => (witnessCfg T B).ker a b).det ≠ 0 := by
  have hK : (Matrix.of fun a b : Fin B => (witnessCfg T B).ker a b) = 1 := by
    ext a b
    simp only [Cfg.ker, witnessCfg, Matrix.of_apply, Matrix.one_apply]
    rw [Finset.sum_eq_single a]
    · by_cases h : a = b
      · subst h; simp
      · have : (a : ℕ) ≠ b := fun h' => h (Fin.ext h')
        simp [h, this]
    · intro k _ hk
      have : (k : ℕ) ≠ a := fun h => hk (Fin.ext h)
      simp [this]
    · intro h
      exact absurd (Finset.mem_univ a) h
  rw [hK, Matrix.det_one]
  exact one_ne_zero

/-- T steps, batch size B, d = 1, inputs x_b = (b + 1): nonzero, pairwise distinct up to sign, Gram matrix singular
    for B ≥ 2 (`AdamBatch.dep_witness`). -/
def depCfg (T B : ℕ) : Cfg := ⟨T, B, 1, AdamBatch.depXs⟩

end TensorEngine.Programs.GenX.MuonBatch
