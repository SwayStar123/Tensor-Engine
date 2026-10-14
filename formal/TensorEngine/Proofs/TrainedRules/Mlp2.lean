/- The 2-hidden-layer ReLU MLP with Adam, for the TRAINED network: the engine's exponents (`Mlp2.vals`, computed by the
   kernel) bound every tensor's expected mean square and each channel's change, with the changes taken on the event E
   on which the init matrices have their operator-norm bound, for ANY training history: the trained quantities (the
   grown parts, steps, bias steps) and everything computed from them enter only through the actions hypotheses and
   the vanishing off E, never through an independence from the init weights (no gradient independence). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.Node

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-! ### The changes vanish off E when the trained quantities do -/

section Vanish

variable {m nn : ℝ → ℕ}

theorem linear_zero_matrix {k : ℝ} {a b : ℕ} (v : Fin b → ℝ) :
    Ops.linear k (fun (_ : Fin a) (_ : Fin b) => (0 : ℝ)) v = fun _ => 0 := by
  funext i; simp [Ops.linear_apply]

theorem linear_zero_vector {k : ℝ} {a b : ℕ} (W : Fin a → Fin b → ℝ) :
    Ops.linear k W (fun _ => (0 : ℝ)) = fun _ => 0 := by
  funext i; simp [Ops.linear_apply]

/-- A linear layer whose grown part and step vanish at a draw, fed vanishing changes, has vanishing change there. -/
theorem linear_chg_zero (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) (N : ℝ) (ω : Ω N) (hG : L.G N ω = fun _ _ => 0)
    (hΔ : L.ΔW N ω = fun _ _ => 0) (hD : ∀ c, DX c N ω = 0) (c : Fin 3) : L.chg X DX c N ω = 0 := by
  have hD' : ∀ c, DX c N ω = fun _ => 0 := hD
  unfold LinLayer.chg linearChange linRV
  funext i
  fin_cases c <;> simp [hG, hΔ, hD', linear_zero_matrix, linear_zero_vector]

theorem bias_chg_zero {n : ℝ → ℕ} (X B ΔB : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ)
    (N : ℝ) (ω : Ω N) (hΔ : ΔB N ω = 0) (hD : ∀ c, DX c N ω = 0) (c : Fin 3) :
    Mlp2Net.biasChg X B ΔB DX c N ω = 0 := by
  unfold Mlp2Net.biasChg
  funext i
  fin_cases c <;> simp [stepIn, hΔ, hD, Ops.biasAdd]

theorem relu_chg_zero {n : ℝ → ℕ} (X : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ)
    (N : ℝ) (ω : Ω N) (hD : ∀ c, DX c N ω = 0) (c : Fin 3) : Mlp2Net.reluChg X DX c N ω = 0 := by
  unfold Mlp2Net.reluChg
  funext i
  simp [hD]

end Vanish



section Mlp2

variable {d0 n1 n2 n3 : ℝ → ℕ} (M : Mlp2Net Ω d0 n1 n2 n3)

/-- The trained quantities of layers 1 and 2 and their bias steps vanish at the draw ω of width N. -/
def Mlp2Vanish (N : ℝ) (ω : Ω N) : Prop :=
  M.L1.G N ω = (fun _ _ => 0) ∧ M.L1.ΔW N ω = (fun _ _ => 0) ∧ M.ΔB1 N ω = 0 ∧
  M.L2.G N ω = (fun _ _ => 0) ∧ M.L2.ΔW N ω = (fun _ _ => 0) ∧ M.ΔB2 N ω = 0

theorem mlp2_dh1_zero {N : ℝ} {ω : Ω N} (h : Mlp2Vanish M N ω) (c : Fin 3) : M.dh1 c N ω = 0 := by
  obtain ⟨hG1, hW1, hB1, -, -, -⟩ := h
  have hnc : ∀ c : Fin 3, (noChange : Fin 3 → ∀ N, Ω N → Fin (d0 N) → ℝ) c N ω = 0 := fun _ => rfl
  have h1 : ∀ c, M.dy1 c N ω = 0 := fun c => linear_chg_zero M.L1 M.X0 noChange N ω hG1 hW1 hnc c
  have h2 : ∀ c, M.dz1 c N ω = 0 := fun c => bias_chg_zero M.y1 M.B1 M.ΔB1 M.dy1 N ω hB1 h1 c
  exact relu_chg_zero M.z1 M.dz1 N ω h2 c

theorem mlp2_dh2_zero {N : ℝ} {ω : Ω N} (h : Mlp2Vanish M N ω) (c : Fin 3) : M.dh2 c N ω = 0 := by
  have h1 : ∀ c, M.dh1 c N ω = 0 := mlp2_dh1_zero M h
  obtain ⟨-, -, -, hG2, hW2, hB2⟩ := h
  have h2 : ∀ c, M.dy2 c N ω = 0 := fun c => linear_chg_zero M.L2 M.h1 M.dh1 N ω hG2 hW2 h1 c
  have h3 : ∀ c, M.dz2 c N ω = 0 := fun c => bias_chg_zero M.y2 M.B2 M.ΔB2 M.dy2 N ω hB2 h2 c
  exact relu_chg_zero M.z2 M.dz2 N ω h3 c



end Mlp2

end TensorEngine.Rules.Trained
