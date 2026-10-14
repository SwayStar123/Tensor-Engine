/- Non-vacuity witness, part 6: every hypothesis of `mlp2_relu_adam_trained_natural` holds for the witness network, so the
   theorem has instances on a growing ray (Θ(N) hidden widths, independent Gaussian init at the engine's scales,
   trivial training history: every step is zero). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.Trunc
import TensorEngine.Proofs.TrainedRules.WitnessNet2

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

open Exp TensorEngine.Rules

/-- The witness truncated to the operator-norm event (the trained quantities are zero anyway). -/
noncomputable def Tn : Mlp2Net Om d0 n1 n2 n3 := mlp2Trunc (Mlp2Event Z1 Z2 Z3) net

theorem tn_vanish (N : ℝ) (ω : Om N) : Mlp2Vanish Tn N ω := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · funext i j; simp [Tn, mlp2Trunc, trLayer, net, lay1]
  · funext i j; simp [Tn, mlp2Trunc, trLayer, net, lay1]
  · funext i; simp [Tn, mlp2Trunc, net]
  · funext i j; simp [Tn, mlp2Trunc, trLayer, net, lay2]
  · funext i j; simp [Tn, mlp2Trunc, trLayer, net, lay2]
  · funext i; simp [Tn, mlp2Trunc, net]

theorem tn_zero (N : ℝ) (ω : Om N) (c : Fin 3) :
    Tn.dy1 c N ω = 0 ∧ Tn.dz1 c N ω = 0 ∧ Tn.dh1 c N ω = 0 ∧ Tn.dy2 c N ω = 0 ∧ Tn.dz2 c N ω = 0 ∧
      Tn.dh2 c N ω = 0 ∧ Tn.dy3 c N ω = 0 ∧ Tn.dz3 c N ω = 0 := by
  obtain ⟨hG1, hW1, hB1, hG2, hW2, hB2⟩ := tn_vanish N ω
  have hnc : ∀ c : Fin 3, (noChange : Fin 3 → ∀ N, Om N → Fin (d0 N) → ℝ) c N ω = 0 := fun _ => rfl
  have a1 : ∀ c, Tn.dy1 c N ω = 0 := fun c => linear_chg_zero Tn.L1 Tn.X0 noChange N ω hG1 hW1 hnc c
  have a2 : ∀ c, Tn.dz1 c N ω = 0 := fun c => bias_chg_zero Tn.y1 Tn.B1 Tn.ΔB1 Tn.dy1 N ω hB1 a1 c
  have a3 : ∀ c, Tn.dh1 c N ω = 0 := fun c => relu_chg_zero Tn.z1 Tn.dz1 N ω a2 c
  have a4 : ∀ c, Tn.dy2 c N ω = 0 := fun c => linear_chg_zero Tn.L2 Tn.h1 Tn.dh1 N ω hG2 hW2 a3 c
  have a5 : ∀ c, Tn.dz2 c N ω = 0 := fun c => bias_chg_zero Tn.y2 Tn.B2 Tn.ΔB2 Tn.dy2 N ω hB2 a4 c
  have a6 : ∀ c, Tn.dh2 c N ω = 0 := fun c => relu_chg_zero Tn.z2 Tn.dz2 N ω a5 c
  have hG3 : Tn.L3.G N ω = fun _ _ => 0 := by funext i j; simp [Tn, mlp2Trunc, trLayer, net, lay3]
  have hW3 : Tn.L3.ΔW N ω = fun _ _ => 0 := by funext i j; simp [Tn, mlp2Trunc, trLayer, net, lay3]
  have hB3 : Tn.ΔB3 N ω = 0 := by funext i; simp [Tn, mlp2Trunc, net]
  have a7 : ∀ c, Tn.dy3 c N ω = 0 := fun c => linear_chg_zero Tn.L3 Tn.h2 Tn.dh2 N ω hG3 hW3 a6 c
  have a8 : ∀ c, Tn.dz3 c N ω = 0 := fun c => bias_chg_zero Tn.y3 Tn.B3 Tn.ΔB3 Tn.dy3 N ω hB3 a7 c
  exact ⟨a1 c, a2 c, a3 c, a4 c, a5 c, a6 c, a7 c, a8 c⟩

theorem msInt_of_zero (n : ℝ → ℕ) (X : ∀ N, Om N → Fin (n N) → ℝ) (h : ∀ N ω, X N ω = 0) : MsInt Om n X :=
  fun N => by
    have : ∀ ω, X N ω = fun _ => 0 := fun ω => h N ω
    simp [this, ms_zero]

theorem memLp_of_zero {n : ℕ} (N : ℝ) (X : Om N → Fin n → ℝ) (h : ∀ ω, X ω = 0) (j : Fin n) :
    MemLp (fun ω => X ω j) 2 := by
  have : (fun ω => X ω j) = fun _ => 0 := funext fun ω => by simp [h ω]
  rw [this]; exact MemLp.zero

theorem upper_one_const (c : ℝ) (hc : 0 ≤ c) (q : ℝ → ℝ) (h : ∀ N, q N ≤ c) : Upper A r q Exp.one :=
  ⟨c, fun N _ => by simpa [val_one] using h N⟩

end TensorEngine.Rules.Trained.Witness
