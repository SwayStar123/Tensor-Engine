/- The probabilistic side for the iid network law `netLawD 2`: the initialization event of p8 (1.5) holds with
   probability → 1 (p8 Lemma 1, from UniformInTime's event pieces via the law of the coordinates), the initial
   output → 0, and the fixed-time Adam limit (`adam_out_limit_netLaw` at horizon T = t) for the squared loss. -/
import TensorEngine.Proofs.UniformInTime.Adam.Update
import TensorEngine.Proofs.UniformInTime.OrderOneEvent

open MeasureTheory Filter
open scoped Topology Matrix.Norms.L2Operator

noncomputable section

namespace TensorEngine.UniformInTime.Adam

open TensorEngine.UniformInTime.Tanh TensorEngine.Programs TensorEngine.Programs.GenX

/-- The fixed-time Adam limit of the executed output at step t (`adam_out_limit_netLaw` at horizon T = t). -/
def adamLimit (c : AdamMlp.Cfg) (t : ℕ) : ℝ :=
  ∫ ξ, AdamMlp.vv c (AdamMlp.uStar c t (AdamMlp.Fstar c t) (AdamMlp.Gstar c t) ξ)
      (AdamMlp.zStar c t (AdamMlp.Fstar c t) (AdamMlp.Gstar c t) ξ) t
    * c.act (AdamMlp.h2 c (AdamMlp.uStar c t (AdamMlp.Fstar c t) (AdamMlp.Gstar c t) ξ)
      (AdamMlp.zStar c t (AdamMlp.Fstar c t) (AdamMlp.Gstar c t) ξ) t) ∂(stdPi (AdamMlp.K t))

/-- The squared loss satisfies the regularity of the fixed-time Adam limit. -/
lemma reg_cfg {η β₁ β₂ ε y : ℝ} (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) : AdamMlp.Reg (cfg η β₁ β₂ ε y) := by
  sorry

/-- The executed output converges to `adamLimit` at every fixed step. -/
theorem fixed_time {η β₁ β₂ ε y : ℝ} (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (t : ℕ) :
    CvP (fun n => netLawD 2 n) (fun n θ₀ => out (traj η β₁ β₂ ε y θ₀ t)) (adamLimit (cfg η β₁ β₂ ε y) t) := by
  sorry

/-- p8 Lemma 1: the initialization event fails with probability → 0. -/
theorem event_bad_tendsto {ε Y : ℝ} (hε : 0 < ε) (hY : 1 ≤ Y) (η β₁ β₂ y : ℝ) :
    Tendsto (fun n => netLawD 2 n {θ₀ | ¬ InitEvent ε Y (traj η β₁ β₂ ε y θ₀ 0)}) atTop (𝓝 0) := by
  sorry

/-- The initial output converges to 0 in probability. -/
theorem out0_tendsto (η β₁ β₂ ε y : ℝ) {β : ℝ} (hβ : 0 < β) :
    Tendsto (fun n => netLawD 2 n {θ₀ | β ≤ |out (traj η β₁ β₂ ε y θ₀ 0)|}) atTop (𝓝 0) := by
  sorry

end TensorEngine.UniformInTime.Adam
