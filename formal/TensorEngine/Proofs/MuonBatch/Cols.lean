/- The row functions at the columns p = t B + b of step t and sample b < B: h1 changes from step to step by the
   weighted δx1 of the samples of that step; h2 and v read the earlier steps only. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.MuonBatch.Rows
import TensorEngine.Proofs.MuonBatch.Sums

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

section Cols

variable (C : Cfg) (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam : ℝ)

/-- δx1 of column q = t B + a in terms of the G-vars and moments (the weight of sample a of step t in h1). -/
def dx1B (u m : ℕ → ℝ) (t a : ℕ) : ℝ :=
  (u (C.lay.bIdx (t * C.B + a)) - lam * ∑ w' : Fin t, ∑ r : Fin ((w' + 1) * C.B),
      (∑ s : Fin ((w' + 1) * C.B), coreB C μ ks nz m w' s r * m (C.lay.qIdx s (t * C.B + a)))
        * act (h1B C μ ks nz act dact η lam u m r))

/-- h1 at the columns of step t: base − (η/B) Σ_(w < t) Σ_a ⟨x_a, x_b⟩ δx1_(w,a) act'(h1_(wB + a)). -/
lemma h1B_col (u m : ℕ → ℝ) (t : ℕ) {b : ℕ} (hb : b < C.B) :
    h1B C μ ks nz act dact η lam u m (t * C.B + b) = (∑ k : Fin C.d, C.x b k * u k)
      - η / C.B * ∑ w : Fin t, ∑ a : Fin C.B, C.ker a b *
        (dx1B C μ ks nz act dact η lam u m w a * dact (h1B C μ ks nz act dact η lam u m (w * C.B + a))) := by
  rw [h1B_eq, col_div hb, col_mod hb]
  rfl

lemma h1B_col_succ (u m : ℕ → ℝ) (t : ℕ) {b : ℕ} (hb : b < C.B) :
    h1B C μ ks nz act dact η lam u m ((t + 1) * C.B + b) = h1B C μ ks nz act dact η lam u m (t * C.B + b)
      - η / C.B * ∑ a : Fin C.B, C.ker a b *
        (dx1B C μ ks nz act dact η lam u m t a * dact (h1B C μ ks nz act dact η lam u m (t * C.B + a))) := by
  rw [h1B_col C μ ks nz act dact η lam u m (t + 1) hb, h1B_col C μ ks nz act dact η lam u m t hb,
    Fin.sum_univ_castSucc]
  simp only [Fin.val_castSucc, Fin.val_last]
  ring

lemma h2B_col (u m : ℕ → ℝ) (t : ℕ) {b : ℕ} (hb : b < C.B) :
    h2B C μ ks nz act dact dl η lam u m (t * C.B + b) = u (C.lay.fIdx (t * C.B + b)) - lam * ∑ w : Fin t,
      ∑ s : Fin ((w + 1) * C.B), (∑ r : Fin ((w + 1) * C.B), coreB C μ ks nz m w s r * m (C.lay.pIdx r (t * C.B + b)))
        * d2B C μ ks nz act dact dl η lam u m s := by
  rw [h2B_eq, col_div hb]

lemma vB_col (u m : ℕ → ℝ) (t : ℕ) {b : ℕ} (hb : b < C.B) :
    vB C μ ks nz act dact dl η lam u m (t * C.B + b) = vB C μ ks nz act dact dl η lam u m (t * C.B) := by
  have hB : 0 < C.B := lt_of_le_of_lt (Nat.zero_le b) hb
  unfold vB
  rw [col_div hb, Nat.mul_div_cancel _ hB]

lemma vB_blocks (u m : ℕ → ℝ) (t : ℕ) :
    vB C μ ks nz act dact dl η lam u m ((t + 1) * C.B)
      = vB C μ ks nz act dact dl η lam u m (t * C.B)
        - η / C.B * ∑ a : Fin C.B, dl a (m (C.lay.outIdx (t * C.B + a)))
            * act (h2B C μ ks nz act dact dl η lam u m (t * C.B + a)) := by
  rcases Nat.eq_zero_or_pos C.B with h0 | hB
  · simp [vB, h0]
  unfold vB
  rw [Nat.mul_div_cancel _ hB, Nat.mul_div_cancel _ hB,
    sum_fin_succ_blocks (fun q => dl (q % C.B) (m (C.lay.outIdx q)) * act (h2B C μ ks nz act dact dl η lam u m q))
      C.B t,
    sum_fin_blocks (fun q => dl (q % C.B) (m (C.lay.outIdx q)) * act (h2B C μ ks nz act dact dl η lam u m q)) C.B t]
  simp only [Nat.mul_add_mod_of_lt (Fin.isLt _)]
  ring

end Cols

end TensorEngine.Programs.GenX.MuonBatch
