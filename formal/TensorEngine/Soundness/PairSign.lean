/- Sign lemmas of the oddness step: the monotone odd activation and step direction against symmetric pairs. -/
import TensorEngine.Soundness.Resp

noncomputable section

namespace TensorEngine.Soundness

variable {k d : ℕ} (S : Setup k d)

lemma phi_nonneg_of (hS : Hyp S) {x : ℝ} (hx : 0 ≤ x) : 0 ≤ S.φ x := by
  simpa [hS.odd.map_zero] using hS.mono.monotone hx

lemma phi_nonpos_of (hS : Hyp S) {x : ℝ} (hx : x ≤ 0) : S.φ x ≤ 0 := by
  simpa [hS.odd.map_zero] using hS.mono.monotone hx

lemma dn_nonneg_of (hS : Hyp S) {x : ℝ} (hx : 0 ≤ x) : 0 ≤ S.dnK x := by
  simpa [(dnK_odd S).map_zero] using (dnK_strictMono S hS).monotone hx

lemma dn_nonpos_of (hS : Hyp S) {x : ℝ} (hx : x ≤ 0) : S.dnK x ≤ 0 := by
  simpa [(dnK_odd S).map_zero] using (dnK_strictMono S hS).monotone hx

/-- φ(h + u) + φ(h - u) has the sign of h. -/
lemma pair_nonneg (hS : Hyp S) {h : ℝ} (hh : 0 ≤ h) (u : ℝ) : 0 ≤ S.φ (h + u) + S.φ (h - u) := by
  have e : S.φ (h - u) = -S.φ (u - h) := by
    rw [← hS.odd (u - h), neg_sub]
  rw [e, ← sub_eq_add_neg, sub_nonneg]
  exact hS.mono.monotone (by linarith)

lemma pair_nonpos (hS : Hyp S) {h : ℝ} (hh : h ≤ 0) (u : ℝ) : S.φ (h + u) + S.φ (h - u) ≤ 0 := by
  have := pair_nonneg S hS (neg_nonneg.2 hh) u
  have e1 : S.φ (-h + u) = -S.φ (h - u) := by
    rw [← hS.odd (h - u)]
    ring_nf
  have e2 : S.φ (-h - u) = -S.φ (h + u) := by
    rw [← hS.odd (h + u)]
    ring_nf
  rw [e1, e2] at this
  linarith

lemma phi_mul_pair (hS : Hyp S) (h u : ℝ) : 0 ≤ S.φ h * (S.φ (h - u) + S.φ (h + u)) := by
  rw [add_comm]
  rcases le_total 0 h with hh | hh
  · exact mul_nonneg (phi_nonneg_of S hS hh) (pair_nonneg S hS hh u)
  · exact mul_nonneg_of_nonpos_of_nonpos (phi_nonpos_of S hS hh) (pair_nonpos S hS hh u)

lemma mul_dn_nonneg (hS : Hyp S) (a : ℝ) {p : ℝ} (hp : 0 ≤ p) : 0 ≤ a * S.dnK (a * p) := by
  rcases lt_trichotomy a 0 with ha | ha | ha
  · exact mul_nonneg_of_nonpos_of_nonpos ha.le (dn_nonpos_of S hS (by nlinarith))
  · simp [ha]
  · exact mul_nonneg ha.le (dn_nonneg_of S hS (mul_nonneg ha.le hp))

lemma mul_dn_nonpos (hS : Hyp S) (a : ℝ) {p : ℝ} (hp : p ≤ 0) : a * S.dnK (a * p) ≤ 0 := by
  rcases lt_trichotomy a 0 with ha | ha | ha
  · exact mul_nonpos_of_nonpos_of_nonneg ha.le (dn_nonneg_of S hS (by nlinarith))
  · simp [ha]
  · exact mul_nonpos_of_nonneg_of_nonpos ha.le (dn_nonpos_of S hS (by nlinarith))

/-- A scaled step direction against a symmetric pair of new activations. -/
lemma a_dn_pair (hS : Hyp S) (a h u : ℝ) : 0 ≤ a * S.dnK (a * S.φ h) * (S.φ (h - u) + S.φ (h + u)) := by
  rw [add_comm]
  rcases le_total 0 h with hh | hh
  · exact mul_nonneg (mul_dn_nonneg S hS a (phi_nonneg_of S hS hh)) (pair_nonneg S hS hh u)
  · exact mul_nonneg_of_nonpos_of_nonpos (mul_dn_nonpos S hS a (phi_nonpos_of S hS hh)) (pair_nonpos S hS hh u)

/-- The readout's update direction against a symmetric pair whose centre has the sign of g. -/
lemma dn_pair_alpha (hS : Hyp S) {α b : ℝ} (hα : 0 ≤ α) (hb : 0 < b) (g B : ℝ) :
    0 ≤ S.dnK (S.φ g * b) * (S.φ (α * g + B) + S.φ (α * g - B)) := by
  rcases le_total 0 g with hg | hg
  · exact mul_nonneg (dn_nonneg_of S hS (mul_nonneg (phi_nonneg_of S hS hg) hb.le))
      (pair_nonneg S hS (mul_nonneg hα hg) B)
  · exact mul_nonneg_of_nonpos_of_nonpos
      (dn_nonpos_of S hS (mul_nonpos_of_nonpos_of_nonneg (phi_nonpos_of S hS hg) hb.le))
      (pair_nonpos S hS (mul_nonpos_of_nonneg_of_nonpos hα hg) B)

/-- σ z (φ(P + B) - φ(P - B)) < 0 when σ B z < 0. -/
lemma pair_final (hS : Hyp S) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {P B z : ℝ} (hz : z ≠ 0) (hB : σ * B * z < 0) :
    σ * (z * (S.φ (P + B) - S.φ (P - B))) < 0 := by
  have hpos : 0 < B → 0 < S.φ (P + B) - S.φ (P - B) := fun h => sub_pos.2 (hS.mono (by linarith))
  have hneg : B < 0 → S.φ (P + B) - S.φ (P - B) < 0 := fun h => sub_neg.2 (hS.mono (by linarith))
  have hB0 : B ≠ 0 := by
    rintro rfl
    simp at hB
  rcases lt_or_gt_of_ne hB0 with hB' | hB'
  · have hD := hneg hB'
    rcases hσ with rfl | rfl <;> rcases lt_or_gt_of_ne hz with hz' | hz'
    all_goals nlinarith
  · have hD := hpos hB'
    rcases hσ with rfl | rfl <;> rcases lt_or_gt_of_ne hz with hz' | hz'
    all_goals nlinarith

end TensorEngine.Soundness
