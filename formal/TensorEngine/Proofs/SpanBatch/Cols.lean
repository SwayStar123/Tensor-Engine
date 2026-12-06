import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.SpanBatch.Rows
import TensorEngine.Proofs.SpanBatch.Sums

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.SpanBatch

open MuonBatch

section Cols

variable (C : Cfg) (c : ℕ → ℝ) (K : Core C.B) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam : ℝ)

/-- δx1 of column q = t B + a in terms of the G-vars and moments (the weight of sample a of step t in h1). -/
def dx1 (u m : ℕ → ℝ) (t a : ℕ) : ℝ :=
  (decay c 0 t * u (C.lay.bIdx (t * C.B + a)) - lam * ∑ w' : Fin t, decay c (w' + 1) t * ∑ r : Fin ((w' + 1) * C.B),
      (∑ s : Fin ((w' + 1) * C.B), K m w' s r * m (C.lay.qIdx s (t * C.B + a)))
        * act (h1 C c K act dact η lam u m r))

/-- h1 at the columns of step t: base − (η/B) Σ_(w < t) Σ_a ⟨x_a, x_b⟩ δx1_(w,a) act'(h1_(wB + a)). -/
lemma h1_col (u m : ℕ → ℝ) (t : ℕ) {b : ℕ} (hb : b < C.B) :
    h1 C c K act dact η lam u m (t * C.B + b) = (∑ k : Fin C.d, C.x b k * u k)
      - η / C.B * ∑ w : Fin t, ∑ a : Fin C.B, C.ker a b *
        (dx1 C c K act dact η lam u m w a * dact (h1 C c K act dact η lam u m (w * C.B + a))) := by
  rw [h1, col_div hb, col_mod hb]
  rfl

lemma h1_col_succ (u m : ℕ → ℝ) (t : ℕ) {b : ℕ} (hb : b < C.B) :
    h1 C c K act dact η lam u m ((t + 1) * C.B + b) = h1 C c K act dact η lam u m (t * C.B + b)
      - η / C.B * ∑ a : Fin C.B, C.ker a b *
        (dx1 C c K act dact η lam u m t a * dact (h1 C c K act dact η lam u m (t * C.B + a))) := by
  rw [h1_col C c K act dact η lam u m (t + 1) hb, h1_col C c K act dact η lam u m t hb,
    Fin.sum_univ_castSucc]
  simp only [Fin.val_castSucc, Fin.val_last]
  ring

lemma h2_col (u m : ℕ → ℝ) (t : ℕ) {b : ℕ} (hb : b < C.B) :
    h2 C c K act dact dl η lam u m (t * C.B + b) = decay c 0 t * u (C.lay.fIdx (t * C.B + b)) - lam * ∑ w : Fin t,
      decay c (w + 1) t * ∑ s : Fin ((w + 1) * C.B), (∑ r : Fin ((w + 1) * C.B), K m w s r * m (C.lay.pIdx r (t * C.B + b)))
        * delta C c K act dact dl η lam u m s := by
  rw [h2_eq_delta, col_div hb]

lemma readout_col (u m : ℕ → ℝ) (t : ℕ) {b : ℕ} (hb : b < C.B) :
    readout C c K act dact dl η lam u m (t * C.B + b) = readout C c K act dact dl η lam u m (t * C.B) := by
  have hB : 0 < C.B := lt_of_le_of_lt (Nat.zero_le b) hb
  unfold readout
  rw [col_div hb, Nat.mul_div_cancel _ hB]

lemma readout_blocks (u m : ℕ → ℝ) (t : ℕ) :
    readout C c K act dact dl η lam u m ((t + 1) * C.B)
      = readout C c K act dact dl η lam u m (t * C.B)
        - η / C.B * ∑ a : Fin C.B, dl a (m (C.lay.outIdx (t * C.B + a)))
            * act (h2 C c K act dact dl η lam u m (t * C.B + a)) := by
  rcases Nat.eq_zero_or_pos C.B with h0 | hB
  · simp [readout, h0]
  unfold readout
  rw [Nat.mul_div_cancel _ hB, Nat.mul_div_cancel _ hB,
    sum_fin_succ_blocks (fun q => dl (q % C.B) (m (C.lay.outIdx q)) * act (h2 C c K act dact dl η lam u m q))
      C.B t,
    sum_fin_blocks (fun q => dl (q % C.B) (m (C.lay.outIdx q)) * act (h2 C c K act dact dl η lam u m q)) C.B t]
  simp only [Nat.mul_add_mod_of_lt (Fin.isLt _)]
  ring

end Cols

end TensorEngine.Programs.GenX.SpanBatch
