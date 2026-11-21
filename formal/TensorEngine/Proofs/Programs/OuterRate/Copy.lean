import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import TensorEngine.Proofs.Programs.Outer.Lang
import TensorEngine.Proofs.Programs.OuterRate.Complete

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterRate

/-- The one common uniform draw in P74 §8. -/
def uniformCopyLaw : Measure ℝ := volume.restrict (Set.Ioc 0 1)

def rareScalar (n : ℕ) (u : ℝ) : ℝ := if u ≤ 1 / (n : ℝ) then 1 else 0

/-- The globally Lipschitz scalar projection, used as an order-zero register then averaged. -/
def copyReadout (n : ℕ) (t : ℝ) : ℝ :=
  let ψ : Outer.Kern (fun _ => 0) := fun _ _ _ => t
  (∑ i : Fin n, Outer.reg (fun _ => 0) ψ (fun _ : Fin n => (0 : Fin 0 → ℝ)) 0 i) / n

theorem copyReadout_eq {n : ℕ} (hn : 0 < n) (t : ℝ) : copyReadout n t = t := by
  let ψ : Outer.Kern (fun _ => 0) := fun _ _ _ => t
  let G : Fin n → Fin 0 → ℝ := fun _ => 0
  have hreg (i : Fin n) : Outer.reg (fun _ => 0) ψ G 0 i = t := by
    rw [Outer.reg_of_le _ _ _ le_rfl]
    simp [ψ]
  change (∑ i, Outer.reg (fun _ => 0) ψ G 0 i) / n = t
  simp_rw [hreg]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_div_cancel_left₀ t (Nat.cast_ne_zero.mpr hn.ne')]

/-- The nested exceptional intervals leave each positive sample point after finitely many widths. -/
theorem rareScalar_ae_rate :
    ∀ᵐ u ∂uniformCopyLaw, ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n : ℕ => (n : ℝ) ^ ((1 / 2 : ℝ) - ε) * rareScalar n u) atTop (𝓝 0) := by
  sorry

/-- At positive widths the copy output equals one on an interval of length exactly 1/n. -/
theorem copyReadout_fails_complete :
    ¬ RootRate (fun _ => uniformCopyLaw) (fun n u => copyReadout n (rareScalar n u)) := by
  sorry

/-- P74 Prop 8.1 refutes coupling-free strengthening of TP4b Thm 2.6.10 [TP4b:1219-1239] under Def 1.2.5 [TP4b:433]. -/
theorem nexort_as_init_counterexample :
    (∀ᵐ u ∂uniformCopyLaw, ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n : ℕ => (n : ℝ) ^ ((1 / 2 : ℝ) - ε) * rareScalar n u) atTop (𝓝 0)) ∧
    ¬ RootRate (fun _ => uniformCopyLaw) (fun n u => copyReadout n (rareScalar n u)) :=
  ⟨rareScalar_ae_rate, copyReadout_fails_complete⟩

end TensorEngine.Programs.OuterRate
