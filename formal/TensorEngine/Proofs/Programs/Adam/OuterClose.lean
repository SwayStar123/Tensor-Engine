/- The Adam outer forms QF, QG satisfy the Lipschitz-type bound `InProb.OuterLipT` of `InProb.close_outer`
   (`QF_lipT`, `QG_lipT`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Adam.OuterDefs
import TensorEngine.Proofs.Programs.InProb.Outer

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open Stab InProb

/-! ### The Adam forms -/

section Forms

variable {c : Cfg}

lemma norm_prod_le {t D : ℕ} (a b : Fin t → Fin D) (u u' w w' : Fin D → ℝ) :
    ‖(fun s => u (a s) * w (b s)) - (fun s => u' (a s) * w' (b s))‖ ≤ ‖u - u'‖ * ‖w‖ + ‖u'‖ * ‖w - w'‖ := by
  have h1 := Outer.norm_prod_sub_le a b u u' w
  have h2 := Outer.norm_prod_sub_le' a b u' w w'
  have h3 := norm_sub_le_norm_sub_add_norm_sub (fun s => u (a s) * w (b s)) (fun s => u' (a s) * w (b s))
    (fun s => u' (a s) * w' (b s))
  linarith

lemma adam_lipT {t D : ℕ} (U : (Fin t → ℝ) → ℝ) {BU LU : ℝ} (hLU : 0 ≤ LU) (hBU : 0 ≤ BU)
    (hUB : ∀ x, |U x| ≤ BU) (hUL : ∀ x y, |U x - U y| ≤ LU * ‖x - y‖) (a b : Fin t → Fin D) (cc : Fin D) :
    OuterLipT (fun u w => U (fun s => u (a s) * w (b s)) * w cc) LU BU := by
  intro u u' w w'
  have hwc : |w cc| ≤ ‖w‖ := by rw [← Real.norm_eq_abs]; exact norm_le_pi_norm w cc
  have hdc : |w cc - w' cc| ≤ ‖w - w'‖ := by
    rw [← Real.norm_eq_abs, ← Pi.sub_apply]; exact norm_le_pi_norm (w - w') cc
  have hsplit : U (fun s => u (a s) * w (b s)) * w cc - U (fun s => u' (a s) * w' (b s)) * w' cc
      = (U (fun s => u (a s) * w (b s)) - U (fun s => u' (a s) * w' (b s))) * w cc
        + U (fun s => u' (a s) * w' (b s)) * (w cc - w' cc) := by ring
  have h1 := (hUL _ _).trans (mul_le_mul_of_nonneg_left (norm_prod_le a b u u' w w') hLU)
  rw [hsplit]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul]
  have hn := norm_nonneg w
  calc _ ≤ LU * (‖u - u'‖ * ‖w‖ + ‖u'‖ * ‖w - w'‖) * ‖w‖ + BU * ‖w - w'‖ :=
        add_le_add (mul_le_mul h1 hwc (abs_nonneg _) (by positivity)) (mul_le_mul (hUB _) hdc (abs_nonneg _) hBU)
    _ = _ := by ring

lemma QF_lipT (hc : RegA c) (t : ℕ) : ∃ L B, 0 ≤ L ∧ 0 ≤ B ∧ OuterLipT (QF c t) L B := by
  obtain ⟨B, hB0, hB⟩ := Uf_bound hc t
  obtain ⟨L, hL0, hL⟩ := Uf_lip hc t
  exact ⟨L, B, hL0, hB0, adam_lipT (Uf c t) hL0 hB0 hB hL (iA t) (iB t) (iC t)⟩

lemma QG_lipT (hc : RegA c) (t : ℕ) : ∃ L B, 0 ≤ L ∧ 0 ≤ B ∧ OuterLipT (QG c t) L B := by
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
