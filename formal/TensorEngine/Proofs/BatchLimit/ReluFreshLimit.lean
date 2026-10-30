/- The relu batch limits of `Relu.lean` with the no-atom hypothesis `KinksOK` replaced by nonzero inputs and the
   freshness conditions of `ReluFresh.lean` (`batch_relu_kinksOK`), and, for one step, by nonzero inputs alone
   (`kinksOK_one_step`). -/
import TensorEngine.Proofs.BatchLimit.Relu
import TensorEngine.Proofs.BatchLimit.ReluKinksOK
import TensorEngine.Proofs.BatchLimit.ReluOneStep

open Filter Topology

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (Lip momF)
open TensorEngine.Programs.GenX.NonSmooth (heav)
open Limits (PseudoLipschitz)

namespace Cfg

variable {c : Cfg}

/-- **T batch SGD steps of a relu MLP at infinite width from nonzero inputs and fresh forward and backward
    directions** (no pivot hypothesis, no atom hypothesis): degree-1 pseudo-Lipschitz averages, every moment and the
    executed outputs converge. -/
theorem relu_limit_fresh (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    (hX : 0 < c.T → ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0) (hF : c.FwdFresh) (hB : c.BwdFresh) :
    (∀ (f : (Fin c.K → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |c.avgEmp Ws f - c.avgLim f|}) atTop (𝓝 0)) ∧
    (∀ b ≤ c.K, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n
      {Ws | ε ≤ |momF c.tPsi (c.tG Ws) b - c.momLim b|}) atTop (𝓝 0)) ∧
    (∀ t ≤ c.T, ∀ b : ℕ, b < c.P → ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |netOut c.act
        (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b)
      - c.momLim (c.outIdx (t * c.P + b))|}) atTop (𝓝 0)) :=
  relu_limit hact hdact hl (batch_relu_kinksOK hact hdact hl hX hF hB)

/-- **The empirical distribution of the trained first layer, second layer and readout weights of the executed relu
    network converges** (nonzero inputs and fresh directions in place of the no-atom hypothesis). -/
theorem relu_trained_avg_fresh (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    (hX : 0 < c.T → ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0) (hF : c.FwdFresh) (hB : c.BwdFresh) {t : ℕ}
    (ht : t ≤ c.T) {b : ℕ} (hb : b < c.P) {φ : ℝ → ℝ} (hφ : Lip φ) :
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ (netH1 (c.tState Ws t).1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h1F (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) ∧
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ (netH2 c.act (c.tState Ws t).2.1
        (c.tState Ws t).1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h2F (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) ∧
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ ((c.tState Ws t).2.2 i)) / n
      - ∫ ξ, φ (c.vF (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) :=
  relu_trained_avg hact hdact hl (batch_relu_kinksOK hact hdact hl hX hF hB) ht hb hφ

/-- **One batch SGD step of a relu MLP at infinite width from nonzero inputs** (no pivot, atom or freshness
    hypothesis): the conclusions of `relu_limit`. -/
theorem relu_limit_one_step (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav)
    (hl : ∀ b, Lip (c.dl b)) (hX : ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0) :
    (∀ (f : (Fin c.K → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |c.avgEmp Ws f - c.avgLim f|}) atTop (𝓝 0)) ∧
    (∀ b ≤ c.K, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n
      {Ws | ε ≤ |momF c.tPsi (c.tG Ws) b - c.momLim b|}) atTop (𝓝 0)) ∧
    (∀ t ≤ c.T, ∀ b : ℕ, b < c.P → ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |netOut c.act
        (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b)
      - c.momLim (c.outIdx (t * c.P + b))|}) atTop (𝓝 0)) :=
  relu_limit hact hdact hl (c.kinksOK_one_step hT hact hdact hl hX)

/-- **The trained first layer, second layer and readout weights after one batch SGD step converge** (nonzero inputs
    alone): the conclusions of `relu_trained_avg`. -/
theorem relu_trained_avg_one_step (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav)
    (hl : ∀ b, Lip (c.dl b)) (hX : ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0) {t : ℕ}
    (ht : t ≤ c.T) {b : ℕ} (hb : b < c.P) {φ : ℝ → ℝ} (hφ : Lip φ) :
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ (netH1 (c.tState Ws t).1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h1F (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) ∧
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ (netH2 c.act (c.tState Ws t).2.1
        (c.tState Ws t).1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h2F (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) ∧
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ ((c.tState Ws t).2.2 i)) / n
      - ∫ ξ, φ (c.vF (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) :=
  relu_trained_avg hact hdact hl (c.kinksOK_one_step hT hact hdact hl hX) ht hb hφ

end Cfg

end TensorEngine.BatchLimit
