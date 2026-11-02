/- The executed Adam run in normalized coordinates (p8 Lemma 2) and the orientation symmetry (p8 Lemma 3).

   `cfg`: tanh, its derivative, the squared-loss derivative f − y. `traj θ₀ t`: the coordinates (u, A = W/√n, a) after
   t steps of `AdamMlp.run` from iid weights θ₀ with zero moments; bias correction turns the EMA moments into the
   π-weighted averages of `upd`, and the μP epsilons ε/n, ε/(n√n) cancel the gradients' width factors. -/
import TensorEngine.Proofs.UniformInTime.Adam.Defs
import TensorEngine.Proofs.NetLaw.Adam

open Finset

noncomputable section

namespace TensorEngine.UniformInTime.Adam

open TensorEngine.UniformInTime.Tanh TensorEngine.Programs TensorEngine.Programs.GenX

variable {n : ℕ}

/-- tanh, its derivative 1 − tanh², the squared loss ℓ(f) = (f − y)²/2. -/
def cfg (η β₁ β₂ ε y : ℝ) : AdamMlp.Cfg := ⟨Real.tanh, fun x => 1 - Real.tanh x ^ 2, fun f => f - y, η, β₁, β₂, ε⟩

/-- The executed weights of a network state. -/
def weightsOf (S : AdamMlp.Net n) : Weights n := ⟨S.U, S.W, S.v⟩

/-- The coordinates after t executed Adam steps from the weights θ₀ and zero moments. -/
def traj (η β₁ β₂ ε y : ℝ) (θ₀ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (t : ℕ) : State n :=
  coordinates (weightsOf (AdamMlp.run (cfg η β₁ β₂ ε y) (AdamMlp.networkState θ₀) t))

theorem traj_out (hn : 0 < n) (η β₁ β₂ ε y : ℝ) (θ₀ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ))
    (t : ℕ) :
    out (traj η β₁ β₂ ε y θ₀ t) =
      netOut Real.tanh (AdamMlp.run (cfg η β₁ β₂ ε y) (AdamMlp.networkState θ₀) t).W
        (AdamMlp.run (cfg η β₁ β₂ ε y) (AdamMlp.networkState θ₀) t).U
        (AdamMlp.run (cfg η β₁ β₂ ε y) (AdamMlp.networkState θ₀) t).v AdamMlp.x0 := by
  sorry

/-- p8 Lemma 2: the executed run is the normalized Adam recursion (3.6)–(3.7). -/
theorem traj_isTraj (hn : 0 < n) {η β₁ β₂ ε y : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1)
    (θ₀ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :
    IsTraj η β₁ β₂ ε y (traj η β₁ β₂ ε y θ₀) := by
  sorry

/-- Negate the readout block. -/
def flipA (θ : State n) : State n := sorry

lemma flipA_coords (θ : State n) :
    u (flipA θ) = u θ ∧ A (flipA θ) = A θ ∧ a (flipA θ) = -a θ ∧ z (flipA θ) = z θ ∧ out (flipA θ) = -out θ := by
  sorry

lemma initEvent_flipA {ε Y : ℝ} {θ : State n} (h : InitEvent ε Y θ) : InitEvent ε Y (flipA θ) := by
  sorry

/-- p8 Lemma 3: (a, y, f) ↦ (−a, −y, −f) preserves the executed dynamics. -/
theorem isTraj_flipA {η β₁ β₂ ε y : ℝ} {θ : ℕ → State n} (h : IsTraj η β₁ β₂ ε y θ) :
    IsTraj η β₁ β₂ ε (-y) (fun t => flipA (θ t)) := by
  sorry

end TensorEngine.UniformInTime.Adam
