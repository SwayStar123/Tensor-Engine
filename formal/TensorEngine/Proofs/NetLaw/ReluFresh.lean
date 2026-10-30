/- The relu batch network law with the no-atom hypothesis `KinksOK` replaced by nonzero inputs and the freshness
   conditions of `BatchLimit/ReluFresh.lean` (`batch_relu_kinksOK`); the proof is that of
   `batch_relu_mlp_t_steps_network_law_identity_holds`. -/
import TensorEngine.Proofs.BatchLimit.ReluFreshLimit
import TensorEngine.Proofs.NetLaw.Batch

open Filter Topology

noncomputable section

namespace TensorEngine.BatchLimit.Cfg

open TensorEngine.Programs
open TensorEngine.Programs.GenX (Lip)
open TensorEngine.Programs.GenX.NonSmooth (heav)

/-- **The relu batch network law from nonzero inputs and fresh directions**: from the network's iid N(0, 1)
    initialization, the executed output on every batch or evaluation input converges in probability to its limit and the
    averages of Lipschitz φ of the trained first layer, second layer and readout weights to their Gaussian limits. -/
theorem relu_network_law_fresh {c : Cfg} (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    (hX : 0 < c.T → ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0) (hF : c.FwdFresh) (hB : c.BwdFresh) {t : ℕ}
    (ht : t ≤ c.T) {b : ℕ} (hb : b < c.P) :
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |netOut c.act (c.netRun θ t).2.1 (c.netRun θ t).1
        (c.netRun θ t).2.2 (c.inp b) - c.momLim (c.outIdx (t * c.P + b))|}) atTop (𝓝 0)) ∧
    ∀ φ : ℝ → ℝ, Lip φ →
      (∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |(∑ i, φ (netH1 (c.netRun θ t).1 (c.inp b) i)) / n
        - ∫ ξ, φ (c.h1F (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) ∧
      (∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |(∑ i, φ (netH2 c.act (c.netRun θ t).2.1
          (c.netRun θ t).1 (c.inp b) i)) / n
        - ∫ ξ, φ (c.h2F (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) ∧
      (∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |(∑ i, φ ((c.netRun θ t).2.2 i)) / n
        - ∫ ξ, φ (c.vF (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) := by
  obtain ⟨ha, hd⟩ := relu_measurable hact hdact
  have hm := fun b => (hl b).continuous.measurable
  exact ⟨out_netLawD ha hd hm ((relu_limit_fresh hact hdact hl hX hF hB).2.2 t ht b hb),
    fun φ hφ => avg_netLawD ha hd hm hφ.continuous.measurable
      (relu_trained_avg_fresh hact hdact hl hX hF hB ht hb hφ)⟩

/-- **The relu batch network law after one step from nonzero inputs alone**: the conclusions of
    `relu_network_law_fresh` with no freshness hypothesis. -/
theorem relu_network_law_one_step {c : Cfg} (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav)
    (hl : ∀ b, Lip (c.dl b)) (hX : ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0) {t : ℕ}
    (ht : t ≤ c.T) {b : ℕ} (hb : b < c.P) :
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |netOut c.act (c.netRun θ t).2.1 (c.netRun θ t).1
        (c.netRun θ t).2.2 (c.inp b) - c.momLim (c.outIdx (t * c.P + b))|}) atTop (𝓝 0)) ∧
    ∀ φ : ℝ → ℝ, Lip φ →
      (∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |(∑ i, φ (netH1 (c.netRun θ t).1 (c.inp b) i)) / n
        - ∫ ξ, φ (c.h1F (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) ∧
      (∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |(∑ i, φ (netH2 c.act (c.netRun θ t).2.1
          (c.netRun θ t).1 (c.inp b) i)) / n
        - ∫ ξ, φ (c.h2F (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) ∧
      (∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |(∑ i, φ ((c.netRun θ t).2.2 i)) / n
        - ∫ ξ, φ (c.vF (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) := by
  obtain ⟨ha, hd⟩ := relu_measurable hact hdact
  have hm := fun b => (hl b).continuous.measurable
  exact ⟨out_netLawD ha hd hm ((relu_limit_one_step hT hact hdact hl hX).2.2 t ht b hb),
    fun φ hφ => avg_netLawD ha hd hm hφ.continuous.measurable
      (relu_trained_avg_one_step hT hact hdact hl hX ht hb hφ)⟩

end TensorEngine.BatchLimit.Cfg
