/- Truncating the trained quantities to an event E: `mlp2Trunc E M` is the network M with its grown parts, steps and
   bias steps replaced by zero off E (the init weights, biases at the base point and the input unchanged). On E it IS
   M: every tensor and every channel's change agrees with M's (`mlp2Trunc_agree`); off E the changes vanish
   (`mlp2Trunc_vanish`). So E[ms] of the truncated network's change is E[1_E ms] of M's own change, which is
   P(E) times the conditional expectation given E. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.Gauss

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

open Classical in
/-- A layer with its grown part and step truncated to E. -/
noncomputable def trLayer {m nn : ℝ → ℕ} (E : ∀ N, Set (Ω N)) (L : LinLayer Ω m nn) : LinLayer Ω m nn :=
  { L with
    G := fun N ω i j => if ω ∈ E N then L.G N ω i j else 0
    ΔW := fun N ω i j => if ω ∈ E N then L.ΔW N ω i j else 0 }

section Mlp2

variable {d0 n1 n2 n3 : ℝ → ℕ}

open Classical in
/-- The network with the trained quantities (the three layers' grown parts and steps, the bias steps) zero off E. -/
noncomputable def mlp2Trunc (E : ∀ N, Set (Ω N)) (M : Mlp2Net Ω d0 n1 n2 n3) : Mlp2Net Ω d0 n1 n2 n3 :=
  { M with
    L1 := trLayer E M.L1, L2 := trLayer E M.L2, L3 := trLayer E M.L3
    ΔB1 := fun N ω i => if ω ∈ E N then M.ΔB1 N ω i else 0
    ΔB2 := fun N ω i => if ω ∈ E N then M.ΔB2 N ω i else 0
    ΔB3 := fun N ω i => if ω ∈ E N then M.ΔB3 N ω i else 0 }

theorem mlp2Trunc_vanish (E : ∀ N, Set (Ω N)) (M : Mlp2Net Ω d0 n1 n2 n3) (N : ℝ) (ω : Ω N) (hω : ω ∉ E N) :
    Mlp2Vanish (mlp2Trunc E M) N ω := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> funext <;> simp [mlp2Trunc, trLayer, hω]



end Mlp2

/-- Pointwise congruence of a bias's change in its arguments at a draw. -/
theorem biasChg_congr {n : ℝ → ℕ} (X B ΔB X' B' ΔB' : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX DX' : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) (N : ℝ) (ω : Ω N) (hX : X N ω = X' N ω) (hB : B N ω = B' N ω)
    (hΔ : ΔB N ω = ΔB' N ω) (hD : ∀ c, DX c N ω = DX' c N ω) (c : Fin 3) :
    Mlp2Net.biasChg X B ΔB DX c N ω = Mlp2Net.biasChg X' B' ΔB' DX' c N ω := by
  unfold Mlp2Net.biasChg
  funext i
  have hX' := congrFun hX i
  have hB' := congrFun hB i
  have hΔ' := congrFun hΔ i
  have hD' := fun c => congrFun (hD c) i
  fin_cases c <;> simp [stepIn, hX', hB', hΔ', hD']

theorem reluChg_congr {n : ℝ → ℕ} (X X' : ∀ N, Ω N → Fin (n N) → ℝ) (DX DX' : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ)
    (N : ℝ) (ω : Ω N) (hX : X N ω = X' N ω) (hD : ∀ c, DX c N ω = DX' c N ω) (c : Fin 3) :
    Mlp2Net.reluChg X DX c N ω = Mlp2Net.reluChg X' DX' c N ω := by
  unfold Mlp2Net.reluChg
  funext i
  have hX' := congrFun hX i
  have hD' := fun c => congrFun (hD c) i
  simp [hX', hD']

/-- On E a truncated layer has the change of the layer itself (given inputs agreeing at the draw). -/
theorem chg_trLayer {m nn : ℝ → ℕ} (E : ∀ N, Set (Ω N)) (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX DX' : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) (N : ℝ) (ω : Ω N) (hω : ω ∈ E N)
    (hD : ∀ c, DX c N ω = DX' c N ω) (c : Fin 3) : (trLayer E L).chg X DX c N ω = L.chg X DX' c N ω := by
  unfold LinLayer.chg linearChange linRV
  have hG : (trLayer E L).G N ω = L.G N ω := by funext i j; simp [trLayer, hω]
  have hW : (trLayer E L).ΔW N ω = L.ΔW N ω := by funext i j; simp [trLayer, hω]
  fin_cases c <;> simp [hG, hW, hD]
  all_goals rfl

section Mlp2Agree

variable {d0 n1 n2 n3 : ℝ → ℕ}

/-- The two networks have the same change tensors, in every channel, at the draw ω. -/
def Mlp2Agree (M T : Mlp2Net Ω d0 n1 n2 n3) (N : ℝ) (ω : Ω N) : Prop :=
  ∀ c, T.dy1 c N ω = M.dy1 c N ω ∧ T.dz1 c N ω = M.dz1 c N ω ∧ T.dh1 c N ω = M.dh1 c N ω ∧
    T.dy2 c N ω = M.dy2 c N ω ∧ T.dz2 c N ω = M.dz2 c N ω ∧ T.dh2 c N ω = M.dh2 c N ω ∧
    T.dy3 c N ω = M.dy3 c N ω ∧ T.dz3 c N ω = M.dz3 c N ω

/-- On E, the truncated network's change tensors are the network's own. -/
theorem mlp2Trunc_agree (E : ∀ N, Set (Ω N)) (M : Mlp2Net Ω d0 n1 n2 n3) (N : ℝ) (ω : Ω N) (hω : ω ∈ E N) :
    Mlp2Agree M (mlp2Trunc E M) N ω := by
  classical
  set T := mlp2Trunc E M with hT
  have f1 : T.y1 = M.y1 := rfl
  have f2 : T.z1 = M.z1 := rfl
  have f3 : T.h1 = M.h1 := rfl
  have f4 : T.y2 = M.y2 := rfl
  have f5 : T.z2 = M.z2 := rfl
  have f6 : T.h2 = M.h2 := rfl
  have f7 : T.y3 = M.y3 := rfl
  have hB1 : T.ΔB1 N ω = M.ΔB1 N ω := by funext i; simp [hT, mlp2Trunc, hω]
  have hB2 : T.ΔB2 N ω = M.ΔB2 N ω := by funext i; simp [hT, mlp2Trunc, hω]
  have hB3 : T.ΔB3 N ω = M.ΔB3 N ω := by funext i; simp [hT, mlp2Trunc, hω]
  have a1 : ∀ c, T.dy1 c N ω = M.dy1 c N ω := fun c =>
    chg_trLayer E M.L1 M.X0 noChange noChange N ω hω (fun _ => rfl) c
  have a2 : ∀ c, T.dz1 c N ω = M.dz1 c N ω := fun c =>
    biasChg_congr T.y1 T.B1 T.ΔB1 M.y1 M.B1 M.ΔB1 T.dy1 M.dy1 N ω (by rw [f1]) rfl hB1 a1 c
  have a3 : ∀ c, T.dh1 c N ω = M.dh1 c N ω := fun c =>
    reluChg_congr T.z1 M.z1 T.dz1 M.dz1 N ω (by rw [f2]) a2 c
  have a4 : ∀ c, T.dy2 c N ω = M.dy2 c N ω := fun c =>
    chg_trLayer E M.L2 M.h1 T.dh1 M.dh1 N ω hω a3 c
  have a5 : ∀ c, T.dz2 c N ω = M.dz2 c N ω := fun c =>
    biasChg_congr T.y2 T.B2 T.ΔB2 M.y2 M.B2 M.ΔB2 T.dy2 M.dy2 N ω (by rw [f4]) rfl hB2 a4 c
  have a6 : ∀ c, T.dh2 c N ω = M.dh2 c N ω := fun c =>
    reluChg_congr T.z2 M.z2 T.dz2 M.dz2 N ω (by rw [f5]) a5 c
  have a7 : ∀ c, T.dy3 c N ω = M.dy3 c N ω := fun c =>
    chg_trLayer E M.L3 M.h2 T.dh2 M.dh2 N ω hω a6 c
  have a8 : ∀ c, T.dz3 c N ω = M.dz3 c N ω := fun c =>
    biasChg_congr T.y3 T.B3 T.ΔB3 M.y3 M.B3 M.ΔB3 T.dy3 M.dy3 N ω (by rw [f7]) rfl hB3 a7 c
  exact fun c => ⟨a1 c, a2 c, a3 c, a4 c, a5 c, a6 c, a7 c, a8 c⟩

end Mlp2Agree

end TensorEngine.Rules.Trained
