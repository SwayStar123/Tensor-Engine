/- Init positivity of the step-0 gradient Grams of the transformer in the frozen limit at zero lr (plan §3.4 E):
   0 < Σ_pq E[L_p L_q] E[R_p R_q] for the gradient factors L, R of W_O, W_down (every layer and head), the embedding
   (some column), the readout and the final gain. This is Align's criterion for a nonzero step-1 own update
   (`AdamNet.Net.exists_ownVec_sq_pos`).

   Route (`AdamNet.gram_pos_of_corr`): the left factors (stream gradients, dz) correlate with a readout row's init,
   E[L_p ξ_(R_o)] = b_p ≠ 0 (`integral_rd_mul_dx`), so the Gram is at least E[(Σ_p b_p R_p)²]; this is positive since
   Σ_p b_p R_p moves with the coordinate of its last use: W_O: Σ_p b_p A_p = Σ_r d_r V_r with d = Pᵀ b ≠ 0 (causal
   softmax, lower triangular with a positive diagonal) and the W_V pivots nonzero (`pivot_v`); W_down:
   Σ_p b_p act(h_p) with the W_up pivots nonzero (`pivot_up`) and act nonconstant; the vector parameters through
   Gram(x_L) ⪰ I and the orthonormal tokens. -/
import TensorEngine.Proofs.Transformer.InitGram

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet GenX Ops
open Limits (PseudoLipschitz)

variable {c : Cfg} (T : ℕ) (hc : Reg c) (hz : ∀ g, c.lr g = 0)

/-- The Gram criterion of the step-0 gradient factors fl, fr. -/
abbrev GramPos (fl fr : Fin c.S → RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)) : Prop :=
  0 < ∑ p, ∑ q, (∫ ξ, (tfNet c).rowsAt T ((tfNet c).Ostar T) 0 fl ξ p * (tfNet c).rowsAt T ((tfNet c).Ostar T) 0 fl ξ q
      ∂(stdPi ((tfNet c).K T))) *
    ∫ ξ, (tfNet c).rowsAt T ((tfNet c).Ostar T) 0 fr ξ p * (tfNet c).rowsAt T ((tfNet c).Ostar T) 0 fr ξ q
      ∂(stdPi ((tfNet c).K T))

include hc

/-- **Gram positivity from a correlation with g** (g a readout init or 1): with b_p = E[L_p g], it suffices that
    E[(Σ_p b_p R_p)²] > 0. -/
lemma gramPos_of {fl fr : Fin c.S → RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (hfl : ∀ p, (fl p).Reg (tfNet c).Bdd) (hfr : ∀ p, (fr p).Reg (tfNet c).Bdd) {gf : (Fin ((tfNet c).K T) → ℝ) → ℝ} (hgm : Measurable gf)
    (hgL : MemLp gf 2 (stdPi ((tfNet c).K T))) (hg1 : ∫ ξ, gf ξ * gf ξ ∂(stdPi ((tfNet c).K T)) = 1)
    (hpos : 0 < ∫ ξ, (∑ p, (∫ ξ', row0 c T (fl p) ξ' * gf ξ' ∂(stdPi ((tfNet c).K T))) * row0 c T (fr p) ξ) ^ 2
      ∂(stdPi ((tfNet c).K T))) : GramPos T fl fr := by
  have hreg := tfNet_reg hc
  exact gram_pos_of_corr (Net.l2Vec_rows hreg (Net.outerPL_star T hreg) 0 hfl)
    (Net.l2Vec_rows hreg (Net.outerPL_star T hreg) 0 hfr) hgm hgL hg1 hpos

end TensorEngine.Programs.Transformer
