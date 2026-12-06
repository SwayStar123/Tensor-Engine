import TensorEngine.Proofs.Programs.UpdateMap.History
import TensorEngine.Proofs.Programs.UpdateMap.Action
import TensorEngine.Proofs.Programs.Outer.Basic
import TensorEngine.Proofs.Programs.InProb.Outer

open MeasureTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.Outer

open Limits (PseudoLipschitz)

section Pair

variable {K t : ℕ}

/-- The Lipschitz-type bound `InProb.OuterLipT` of the same forms. -/
lemma lipT_of_pair (U : (Fin t → ℝ) → ℝ) {BU LU : ℝ} (hLU : 0 ≤ LU) (hBU : 0 ≤ BU) (hUB : ∀ x, |U x| ≤ BU)
    (hUL : ∀ x y, |U x - U y| ≤ LU * ‖x - y‖) (P : (Fin K → ℝ) → (Fin K → ℝ) → Fin t → ℝ)
    (hP1 : ∀ u u' w, ‖P u w - P u' w‖ ≤ ‖u - u'‖ * ‖w‖) (hP2 : ∀ u w w', ‖P u w - P u w'‖ ≤ ‖u‖ * ‖w - w'‖)
    (cc : Fin K) : InProb.OuterLipT (fun u w => U (P u w) * w cc) LU BU := by
  intro u u' w w'
  have hwc : |w cc| ≤ ‖w‖ := by
    rw [← Real.norm_eq_abs]
    exact norm_le_pi_norm w cc
  have hdc : |w cc - w' cc| ≤ ‖w - w'‖ := by
    rw [← Real.norm_eq_abs, ← Pi.sub_apply]
    exact norm_le_pi_norm (w - w') cc
  have hsplit : U (P u w) * w cc - U (P u' w') * w' cc
      = (U (P u w) - U (P u' w')) * w cc + U (P u' w') * (w cc - w' cc) := by ring
  have hP : ‖P u w - P u' w'‖ ≤ ‖u - u'‖ * ‖w‖ + ‖u'‖ * ‖w - w'‖ := by
    have h3 := norm_sub_le_norm_sub_add_norm_sub (P u w) (P u' w) (P u' w')
    have := hP1 u u' w
    have := hP2 u' w w'
    linarith
  have h1 := (hUL _ _).trans (mul_le_mul_of_nonneg_left hP hLU)
  rw [hsplit]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul]
  have hn := norm_nonneg w
  calc _ ≤ LU * (‖u - u'‖ * ‖w‖ + ‖u'‖ * ‖w - w'‖) * ‖w‖ + BU * ‖w - w'‖ :=
        add_le_add (mul_le_mul h1 hwc (abs_nonneg _) (by positivity)) (mul_le_mul (hUB _) hdc (abs_nonneg _) hBU)
    _ = _ := by ring

end Pair

/-- The outer kernel of a finite run of entry-form updates. -/
def entryKernel {F : MatMap} (a : F.EntryForm) {K t : ℕ}
    (P : (Fin K → ℝ) → (Fin K → ℝ) → Fin t → ℝ) (coord : Fin K) (u w : Fin K → ℝ) : ℝ :=
  historyAccum a.c a.U t (P u w) * w coord

theorem entryKernel_regular {F : MatMap} (a : F.EntryForm) (h : BddLip a.U) {K t : ℕ}
    (P : (Fin K → ℝ) → (Fin K → ℝ) → Fin t → ℝ)
    (hP1 : ∀ u u' w, ‖P u w - P u' w‖ ≤ ‖u - u'‖ * ‖w‖)
    (hP2 : ∀ u w w', ‖P u w - P u w'‖ ≤ ‖u‖ * ‖w - w'‖)
    (coord : Fin K) : ∃ B L, 0 ≤ B ∧ 0 ≤ L ∧
      Regular (entryKernel a P coord) B L ∧ InProb.OuterLipT (entryKernel a P coord) L B := by
  obtain ⟨B, L, hB0, hL0, hB, hL⟩ := h.accumulate a.c t
  exact ⟨B, L, hB0, hL0, regular_of_pair _ hL0 hB hL P hP1 hP2 coord, lipT_of_pair _ hL0 hB0 hB hL P hP1 hP2 coord⟩

/-- The non-initial term of a trained matrix use is exactly its empirical outer kernel. -/
theorem entryKernel_linear {F : MatMap} (a : F.EntryForm) {K t n : ℕ}
    (P : (Fin K → ℝ) → (Fin K → ℝ) → Fin t → ℝ) (coord : Fin K) (R : Fin n → Fin K → ℝ)
    (W : Fin n → Fin n → ℝ) (G : ℕ → Fin n → Fin n → ℝ)
    (hG : ∀ r : Fin t, ∀ i j, G r i j = P (R i) (R j) r) (i : Fin n) :
    let x := fun j => R j coord
    Ops.linear (1 / Real.sqrt n) (F.run W G t) x i =
      a.c ^ t * Ops.linear (1 / Real.sqrt n) W x i + (∑ j, entryKernel a P coord (R i) (R j)) / n := by
  dsimp only
  have hw (i j : Fin n) : F.run W G t i j =
      (fun i j => a.c ^ t * W i j) i j - (-1 : ℝ) / Real.sqrt n *
        (fun i j => historyAccum a.c a.U t (P (R i) (R j))) i j := by
    rw [a.run_eq, show (fun r : Fin t => G r i j) = P (R i) (R j) from funext fun r => hG r i j]
    ring
  simp only [Ops.linear_apply]
  rw [act_of_entry (-1) hw]
  simp only [entryKernel]
  simp_rw [mul_assoc, ← mul_sum]
  ring

/-- The non-initial term of a trained transposed matrix use is exactly its empirical outer kernel. -/
theorem entryKernel_linearT {F : MatMap} (a : F.EntryForm) {K t n : ℕ}
    (P : (Fin K → ℝ) → (Fin K → ℝ) → Fin t → ℝ) (coord : Fin K) (R : Fin n → Fin K → ℝ)
    (W : Fin n → Fin n → ℝ) (G : ℕ → Fin n → Fin n → ℝ)
    (hG : ∀ r : Fin t, ∀ i j, G r i j = P (R j) (R i) r) (i : Fin n) :
    let x := fun j => R j coord
    Ops.linearT (1 / Real.sqrt n) (F.run W G t) x i =
      a.c ^ t * Ops.linearT (1 / Real.sqrt n) W x i + (∑ j, entryKernel a P coord (R i) (R j)) / n := by
  dsimp only
  have hw (i j : Fin n) : F.run W G t i j =
      (fun i j => a.c ^ t * W i j) i j - (-1 : ℝ) / Real.sqrt n *
        (fun i j => historyAccum a.c a.U t (P (R j) (R i))) i j := by
    rw [a.run_eq, show (fun r : Fin t => G r i j) = P (R j) (R i) from funext fun r => hG r i j]
    ring
  simp only [Ops.linearT_apply]
  rw [actT_of_entry (-1) hw]
  simp only [entryKernel]
  rw [show (∑ j, R j coord * (a.c ^ t * W j i)) = a.c ^ t * ∑ j, R j coord * W j i by
    rw [mul_sum]
    exact sum_congr rfl fun j _ => by ring]
  ring

/-- An entry-form update's empirical outer term converges under the row LLN. -/
theorem entryKernel_lln {F : MatMap} (a : F.EntryForm) (h : BddLip a.U) {K t M : ℕ}
    (P : (Fin K → ℝ) → (Fin K → ℝ) → Fin t → ℝ)
    (hP1 : ∀ u u' w, ‖P u w - P u' w‖ ≤ ‖u - u'‖ * ‖w‖)
    (hP2 : ∀ u w w', ‖P u w - P u w'‖ ≤ ‖u‖ * ‖w - w'‖)
    (coord : Fin K) {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) (Φ : Ω → Fin K → ℝ)
    (hΦ : AEMeasurable Φ ν) (hmom : Integrable (fun ξ => (1 + ‖Φ ξ‖) ^ 2) ν)
    (R : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin K → ℝ)
    (hR : ∀ (f : (Fin K → ℝ) → ℝ) (Lf : ℝ), PseudoLipschitz f Lf 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (R n Ws i)) / n - ∫ ξ, f (Φ ξ) ∂ν|})
        atTop (nhds 0)) :
    Stab.MsToZero (fun n Ws i =>
      (∑ j, entryKernel a P coord (R n Ws i) (R n Ws j)) / n -
        outerLim ν Φ (entryKernel a P coord) (R n Ws i)) := by
  obtain ⟨B, L, -, -, hq, -⟩ := entryKernel_regular a h P hP1 hP2 coord
  exact outer_lln ν Φ hΦ hmom R hR _ hq

end TensorEngine.Programs.Outer
