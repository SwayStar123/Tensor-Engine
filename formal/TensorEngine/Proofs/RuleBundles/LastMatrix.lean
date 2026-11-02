/- The residual's orthogonality hypotheses from branches ending in a random matrix (`cross_zero_of_last_matrix`):
   block l's branch B_l = W_l w_l, its last matrix W_l mean zero and independent of the start and of every earlier
   block's branch, each paired with the block's own input w_l to W_l, gives the forward orthogonality of
   `ResidualBase`; the same for the propagated changes ΔB_l = W_l Δw_l gives the prop channel's orthogonality. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleBundles.Deep
import TensorEngine.Proofs.RuleBundles.Orth

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp

/-- A family y_l = W_l u_l whose matrix W_l is mean zero and independent of every earlier member paired with u_l:
    the members are pairwise orthogonal, E cross(y_l, y_l') = 0 for l ≠ l'. -/
theorem cross_zero_of_last_matrices {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {L n m : ℕ} (y : Fin L → Ω → Fin n → ℝ) (W : Fin L → Ω → Fin n → Fin m → ℝ) (u : Fin L → Ω → Fin m → ℝ)
    (hy : ∀ l ω i, y l ω i = ∑ c, W l ω i c * u l ω c) (hy2 : ∀ l i, MemLp (fun ω => y l ω i) 2)
    (hu2 : ∀ l c, MemLp (fun ω => u l ω c) 2) (hW2 : ∀ l i c, MemLp (fun ω => W l ω i c) 2)
    (hW0 : ∀ l i c, ∫ ω, W l ω i c = 0) (hind : ∀ l l', l' < l → IndepFun (W l) (fun ω => (y l' ω, u l ω)))
    (l l' : Fin L) (h : l ≠ l') : ∫ ω, cross (fun i => y l ω i) (fun i => y l' ω i) = 0 := by
  have key : ∀ a b : Fin L, b < a → ∫ ω, cross (fun i => y b ω i) (fun i => y a ω i) = 0 := fun a b hab => by
    have e : ∀ ω, (fun i => y a ω i) = fun i => (∑ c, W a ω i c * u a ω c) * 1 := fun ω =>
      funext fun i => by rw [hy, mul_one]
    simp_rw [e]
    exact cross_zero_of_last_matrix (fun i ω => y b ω i) (fun c ω => u a ω c) (fun i c ω => W a ω i c)
      (hy2 b) (hu2 a) (hW2 a) (hind a b hab) (hW0 a) 1
  rcases lt_or_gt_of_ne h with h' | h'
  · exact key l' l h'
  · rw [← key l l' h']
    exact integral_congr_ae (ae_of_all _ fun ω => cross_comm _ _)

/-- **`ResidualBase` from branches ending in a random matrix**: B_l = W_l w_l, W_l with L² mean-zero entries,
    independent of (start, w_l) and of (B_l', w_l) for every earlier block l' < l. -/
def ResidualBase.ofLastMatrix {A : Finset String} {r : String → ℝ} {k d : Exp} {Ω : ℝ → Type}
    [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {n Lb m : ℝ → ℕ}
    (D : ResData Ω n Lb) (hL : SizeTheta A r Lb d) (hk2 : Upper A r (fun N => D.kf N ^ 2) k)
    (hX2 : ∀ N i, MemLp (fun ω => D.X N ω i) 2) (hB2 : ∀ N l i, MemLp (fun ω => D.B N l ω i) 2)
    (hDX2 : ∀ c N i, MemLp (fun ω => D.DX c N ω i) 2) (hDB2 : ∀ c N l i, MemLp (fun ω => D.DB c N l ω i) 2)
    (W : ∀ N, Fin (Lb N) → Ω N → Fin (n N) → Fin (m N) → ℝ) (w : ∀ N, Fin (Lb N) → Ω N → Fin (m N) → ℝ)
    (hB : ∀ N l ω i, D.B N l ω i = ∑ c, W N l ω i c * w N l ω c)
    (hW2 : ∀ N l i c, MemLp (fun ω => W N l ω i c) 2) (hw2 : ∀ N l c, MemLp (fun ω => w N l ω c) 2)
    (hW0 : ∀ N l i c, ∫ ω, W N l ω i c = 0)
    (hindX : ∀ N l, IndepFun (W N l) (fun ω => (D.X N ω, w N l ω)))
    (hindB : ∀ N l l', l' < l → IndepFun (W N l) (fun ω => (D.B N l' ω, w N l ω))) :
    ResidualBase A r k d Ω n Lb where
  D := D
  hL := hL
  hk2 := hk2
  hX2 := hX2
  hB2 := hB2
  hDX2 := hDX2
  hDB2 := hDB2
  horthX := fun N l => by
    have e : ∀ ω, (fun i => D.B N l ω i) = fun i => (∑ c, W N l ω i c * w N l ω c) * 1 := fun ω =>
      funext fun i => by rw [hB, mul_one]
    simp_rw [e]
    exact cross_zero_of_last_matrix (fun i ω => D.X N ω i) (fun c ω => w N l ω c) (fun i c ω => W N l ω i c)
      (hX2 N) (hw2 N l) (hW2 N l) (hindX N l) (hW0 N l) 1
  horthB := fun N l l' h =>
    cross_zero_of_last_matrices (D.B N) (W N) (w N) (hB N) (hB2 N) (hw2 N) (hW2 N) (hW0 N) (hindB N) l l' h

end TensorEngine.Rules.Bundles
