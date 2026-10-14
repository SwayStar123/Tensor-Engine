/- The witness transformer of `TfWitness.lean` with the alpha = 1/2 branch multiplier N^-1/2: every hypothesis of
   `tf_trained_half_cross` on the network and its schedules holds, for every gradient family and decay 0 ≤ c w ≤ 2,
   so the theorem applies to it; the cross bound and the own sums stay hypotheses on the draw. -/
import TensorEngine.Proofs.TrainedStack.TfWitness
import TensorEngine.Proofs.TrainedStack.HalfTf

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep.TfWitness

open TensorEngine.Rules Exp
open TensorEngine.Rules.TrainedDeep.Witness (A r d0 Lb r_nonneg upper_kres_half)

variable (H : ℕ) (b1 b2 ε : ℝ) (t : ℕ) (c w : ℝ)

/-- The witness transformer with branch multiplier N^-1/2. -/
noncomputable def netHalf (qk : Option ℝ) (φ : ℝ → ℝ) (g : Grad H) : PNTf (Om H) d0 (nW H) (nW H) H Dh :=
  { net H b1 b2 ε t c w qk φ g with kres := fun N => N ^ (-(1 / 2 : ℝ)) }

variable {b1 b2 ε t}

theorem netHalf_adam (hH : 0 < H) (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 < ε) (ht : 1 ≤ t)
    (hcw : 0 ≤ c * w ∧ c * w ≤ 2) {qk : Option ℝ} (hqk : ∀ e, qk = some e → 0 < e) {φ : ℝ → ℝ} {Lφ : ℝ}
    (hφ : ActOK φ Lφ) (g : Grad H) :
    PTAdamW (netHalf H b1 b2 ε t c w qk φ g) Lb A r (PreNorm.width (-1)) (PreNorm.depth (-1/2)) 0 :=
  have h := net_adam H c w hH hb1 hb hb2 hε ht hcw hqk hφ g
  { attn := h.attn
    mlp := { pos := h.mlp.pos, hd0 := h.mlp.hd0, hn := h.mlp.hn, hm := h.mlp.hm, blk := h.mlp.blk, kE := h.mlp.kE,
             ku := h.mlp.ku, kd := h.mlp.kd, sE := h.mlp.sE, su := h.mlp.su, sd := h.mlp.sd, adam := h.mlp.adam }
    pos := h.pos, hL := h.hL, kres := upper_kres_half, heps := h.heps, act := h.act }

/-- **The hypotheses of `tf_trained_half_cross` on the network are satisfiable** for every gradient family and decay
    0 ≤ c w ≤ 2: on the Gaussian operator-norm event, for all Cx, c2, b ≥ 0 there is S bounding the displacement of the
    alpha = 1/2 witness at every draw where its own sums are at most c2 and its prop channel obeys the cross bound. -/
theorem tf_half_hypotheses_satisfiable (hH : 0 < H) (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 < ε)
    (ht : 1 ≤ t) (hcw : 0 ≤ c * w ∧ c * w ≤ 2) {qk : Option ℝ} (hqk : ∀ e, qk = some e → 0 < e) {φ : ℝ → ℝ}
    {Lφ : ℝ} (hφ : ActOK φ Lφ) (g : Grad H) (Cx c2 b : ℝ) (hb0 : 0 ≤ b) :
    let Mt := netHalf H b1 b2 ε t c w qk φ g
    ∃ S : ℝ, ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ PTEvent Lb (zs H) N, ∀ (T : ℕ) (X : Fin T → Fin (d0 N) → ℝ),
      (∀ i, ms (d0 N) (X i) ≤ Cx) →
      (∀ j ≤ 2 * Lb N, Mt.kres N ^ 2 * mxs T (nW H N) (subsum (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X)
          (Mt.s0 N ω X) j 0)
        + Mt.kres N ^ 2 * mxs T (nW H N) (subsum (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X) (Mt.s0 N ω X) j 1)
        ≤ c2) →
      (∀ J ≤ 2 * Lb N, ∀ i, ∑ j ∈ range J, crossN (fun c => ∑ l ∈ range j, Mt.kres N * Mt.prop N ω X l i c)
          (fun c => Mt.kres N * Mt.prop N ω X j i c)
        ≤ b / ((2 * Lb N : ℕ) : ℝ) * ∑ j ∈ range J, Real.sqrt (mxs T (nW H N) (Mt.chg N ω X j))
          * Real.sqrt (ms (nW H N) (fun c => ∑ l ∈ range j, Mt.kres N * Mt.prop N ω X l i c))) →
      ∀ j ≤ 2 * Lb N, mxs T (nW H N) (fun i a => Mt.fwd true N ω X j i a - Mt.fwd false N ω X j i a) ≤ S :=
  tf_trained_half_cross r_nonneg (by rw [Witness.val_width, Witness.val_width]; norm_num)
    (netHalf_adam H c w hH hb1 hb hb2 hε ht hcw hqk hφ g) (ptHop_of_gauss (net_gauss H b1 b2 ε t c w qk φ g)) Cx c2 b hb0

end TensorEngine.Rules.TrainedDeep.TfWitness
