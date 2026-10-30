/- The iid network law for T executed μP Adam steps of the relu MLP on a batch, from the limit of
   `adam_batch_relu_limit_disjoint` (`NetLaw/AdamBatch.lean`, `adam_batch_out_netLaw_of`): the relu' = heav of the
   program is measurable, not Lipschitz, so the measurability hypotheses of the `_of` forms are used. -/
import TensorEngine.Proofs.AdamBatch.ReluLimit
import TensorEngine.Proofs.NetLaw.AdamBatch

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX GenX.NonSmooth Limits InProb

variable {d : ℕ} {c : Cfg d} {T : ℕ}

/-- **iid network law, relu, disjoint supports**: the executed output on every training input after t ≤ T batch Adam
    steps converges in probability to E[v*_t relu(h2*_(t,b))]. -/
theorem adam_batch_relu_out_netLaw (R : ReluDisj c) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => netLawD d n {θ | ε ≤ |BatchLimit.netOut c.act (run c (networkStateD θ) t).W
        (run c (networkStateD θ) t).U (run c (networkStateD θ) t).v (c.xs b)
      - ∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t b)
          ∂(stdPi (K c.B d T))|}) atTop (𝓝 0) :=
  adam_batch_out_netLaw_of (R.act ▸ (Lip.continuous lip_relu).measurable) (R.dact ▸ measurable_heav)
    (fun b hb => (Lip.continuous (R.dl b hb)).measurable) ((adam_batch_relu_limit_disjoint R).1 t ht b hb)

/-- **iid network law, relu, disjoint supports**: every degree-1 pseudo-Lipschitz average of the trained quantities
    converges in probability. -/
theorem adam_batch_relu_avg_netLaw (R : ReluDisj c) {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ)
    (hsel : ∀ e, (sel e).2.1 ≤ T) (hselB : ∀ e, (sel e).2.2 < c.B) {f : (Fin D → ℝ) → ℝ} {L : ℝ}
    (hf : PseudoLipschitz f L 1) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD d n {θ | ε ≤ |(∑ i, f fun e =>
        netQState c (run c (networkStateD θ) (sel e).2.1) (sel e).1 (sel e).2.2 i) / n
      - ∫ ξ, f (fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K c.B d T))|}) atTop (𝓝 0) :=
  adam_batch_avg_netLaw_of (R.act ▸ (Lip.continuous lip_relu).measurable) (R.dact ▸ measurable_heav)
    (fun b hb => (Lip.continuous (R.dl b hb)).measurable) sel hselB hf
    ((adam_batch_relu_limit_disjoint R).2 sel hsel hselB _ L hf)

end TensorEngine.Programs.AdamBatch
