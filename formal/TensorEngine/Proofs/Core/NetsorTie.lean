/- The point-to-network tie (O34): at every LP point `y`, the network the engine's rules describe there (each weight
   its base constant times n^(σ_y + α_y + its fixed factor)) is `compile`'s program at x* run with its base constants
   moved by `gaugeGain` (`compile_sound`, `CompileSound` at `y`), the program `ub_lift` lifts (`gaugeGain_bwdClass`). -/
import TensorEngine.Proofs.Core.NetsorTermPasses

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Solver TensorEngine.Rules TensorEngine.Core.Cert

variable {c : Cert} {p : Prog}

/-- The move `gaugeGain` is the abc rescaling with draws unscaled (τ = 1) and rates kept (η' = η) in `BwdClass`, the
    class `ub_lift` lifts over, and its model is `CompileSound`'s (`modelAt`). -/
theorem gaugeGain_bwdClass (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) :
    BwdClass μ (fun n => (modelAt c p μ y n).κ) (fun _ => μ.η) (fun _ _ => 1) (gaugeGain c p y) where
  pos n q := Real.rpow_pos_of_pos (by exact_mod_cast Nat.lt_of_lt_of_le one_pos (le_max_right n 1)) _
  κ _ _ := mul_one _
  η _ _ := by simp [modelAt]

end TensorEngine.Core.Netsor
