/- The point-to-network tie (O34): at every LP point `y`, the network the engine's rules describe there (each weight
   its base constant times n^(σ_y + α_y + its fixed factor)) is `compile`'s program at x* run with its base constants
   moved by `gaugeGain` (`network_at`, `compile_sound` at `y`), the program `ub_lift` lifts (`gaugeGain_bwdClass`). -/
import TensorEngine.Proofs.Core.NetsorTermPasses

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Solver TensorEngine.Rules TensorEngine.Core.Cert

variable {c : Cert} {p : Prog}

/-- The move `gaugeGain` is the abc rescaling with draws unscaled (τ = 1) and rates kept (η' = η) in `BwdClass`, the
    class `ub_lift` lifts over, and its model is `network_at`'s (`modelAt`). -/
theorem gaugeGain_bwdClass (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) :
    BwdClass μ (fun n => (modelAt c p μ y n).κ) (fun _ => μ.η) (fun _ _ => 1) (gaugeGain c p y) where
  pos n q := Real.rpow_pos_of_pos (by exact_mod_cast Nat.lt_of_lt_of_le one_pos (le_max_right n 1)) _
  κ _ _ := mul_one _
  η _ _ := by simp [modelAt]

/-- **The point-to-network tie.** At every LP point `y`, width and draw, the init forward and backward pass of the
    network the engine's rules describe at `y` (`envOf`: each parameter its base constant times n^(σ_y), each factor
    n^(α_y + its fixed part)) is `compile`'s program run at `modelAt` (base constants moved by `gaugeGain`, rates kept
    at x*), as `compile_sound` states at `y`. Verifies that the rescaled program `ub_lift` lifts (`gaugeGain_bwdClass`)
    is the engine's network at every point, not only at x*. -/
theorem network_at (hc : compile c = .ok p) (μ : Model) (y : ℕ → ℝ) {n : ℕ} (hn : 0 < n)
    (W : Idx (p.matrices μ) n → ℝ) :
    (∀ g ∈ c.ops, ∀ i : Fin n, (p.rows.any fun r => r.tensor == g.out && !r.backward) = true →
      ∃ t, termOf g = some t ∧
        p.val (modelAt c p μ y n) W g.out false i = t.eval (envOf c p μ y W g t) (outCoord c g t i)) ∧
    ∃ g₀ q₀, readoutOf c g₀ q₀ ∧ gauge c g₀ q₀ = .ok readoutGauge ∧ (∀ g ∈ c.ops, Guarded g) ∧
      (∀ g ∈ c.ops, g = g₀ ∨ (p.rows.any fun r => r.tensor == g.out && !r.backward) = true ∨ ZeroBias g g₀) ∧
      (∀ g ∈ c.ops, g.loss = true → g = g₀ ∨ ZeroBias g g₀) ∧
      (∃ t₀ u₀, termOf g₀ = some t₀ ∧ g₀.ins = [u₀] ∧ ∀ r, yOf c p μ y W g₀ t₀ r =
        p.readoutAt (modelAt c p μ y n) W (p.weight c (modelAt c p μ y n) n g₀ q₀) u₀ r) ∧
      ∀ u, (p.rows.any fun r => r.tensor == u && r.backward) = true → ∀ i : Fin n,
        p.val (modelAt c p μ y n) W u true i = ((c.ops.filter (·.ins.contains u)).map fun g =>
          vjpOf c p μ y W g u (gaugeAt c g₀ q₀) i).sum :=
  compile_sound hc μ y n hn W

end TensorEngine.Core.Netsor
