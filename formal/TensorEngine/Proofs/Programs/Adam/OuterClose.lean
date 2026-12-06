/- The Adam outer forms QF, QG satisfy the Lipschitz-type bound `InProb.OuterLipT` of `InProb.close_outer`
   (`QF_lipT`, `QG_lipT`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Adam.OuterDefs
import TensorEngine.Proofs.Programs.UpdateMap.Outer

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open Stab InProb

/-! ### The Adam forms -/

section Forms

variable {c : Cfg} [Plan c]

lemma adam_lipT {t D : ℕ} (U : (Fin t → ℝ) → ℝ) {BU LU : ℝ} (hLU : 0 ≤ LU) (hBU : 0 ≤ BU)
    (hUB : ∀ x, |U x| ≤ BU) (hUL : ∀ x y, |U x - U y| ≤ LU * ‖x - y‖) (a b : Fin t → Fin D) (cc : Fin D) :
    OuterLipT (fun u w => U (fun s => u (a s) * w (b s)) * w cc) LU BU :=
  Outer.lipT_of_pair U hLU hBU hUB hUL _ (Outer.norm_prod_sub_le a b) (Outer.norm_prod_sub_le' a b) cc

lemma QF_lipT (hc : EntryRegA c) (t : ℕ) : ∃ L B, 0 ≤ L ∧ 0 ≤ B ∧ OuterLipT (QF c t) L B := by
  obtain ⟨B, hB0, hB⟩ := Uf_bound hc t
  obtain ⟨L, hL0, hL⟩ := Uf_lip hc t
  exact ⟨L, B, hL0, hB0, adam_lipT (Uf c t) hL0 hB0 hB hL (iA t) (iB t) (iC t)⟩

lemma QG_lipT (hc : EntryRegA c) (t : ℕ) : ∃ L B, 0 ≤ L ∧ 0 ≤ B ∧ OuterLipT (QG c t) L B := by
  obtain ⟨B, hB0, hB⟩ := Uf_bound hc t
  obtain ⟨L, hL0, hL⟩ := Uf_lip hc t
  have h := adam_lipT (Uf c t) hL0 hB0 hB hL (iB t) (iA t) (iC t)
  refine ⟨L, B, hL0, hB0, fun u u' w w' => ?_⟩
  have e : ∀ u w : Fin (t + t + 1) → ℝ, QG c t u w = Uf c t (fun s => u (iB t s) * w (iA t s)) * w (iC t) := by
    intro u w; unfold QG; congr 2; funext s; ring
  rw [e, e]
  exact h u u' w w'

end Forms

end TensorEngine.Programs.AdamMlp
