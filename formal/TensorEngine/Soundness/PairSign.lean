/- Sign lemmas of the pairing step: the monotone activation (odd or one-signed) and the step direction against
   symmetric pairs. -/
import TensorEngine.Soundness.Resp

noncomputable section

namespace TensorEngine.Soundness

variable {k d : ℕ} (S : Setup k d)

lemma dn_nonneg_of (hS : Hyp S) {x : ℝ} (hx : 0 ≤ x) : 0 ≤ S.dnK x := by
  simpa [(dnK_odd S).map_zero] using (dnK_strictMono S hS).monotone hx

lemma dn_nonpos_of (hS : Hyp S) {x : ℝ} (hx : x ≤ 0) : S.dnK x ≤ 0 := by
  simpa [(dnK_odd S).map_zero] using (dnK_strictMono S hS).monotone hx

/-- For odd φ, φ(h + u) + φ(h - u) has the sign of h. -/
private lemma pair_nonneg (hS : Hyp S) (ho : Function.Odd S.φ) {h : ℝ} (hh : 0 ≤ h) (u : ℝ) :
    0 ≤ S.φ (h + u) + S.φ (h - u) := by
  rw [show S.φ (h - u) = -S.φ (u - h) by rw [← ho (u - h), neg_sub], ← sub_eq_add_neg, sub_nonneg]
  exact hS.mono.monotone (by linarith)

/-- ψ(φ g) (φ(α g + B) + φ(α g - B)) ≥ 0 for α ≥ 0 and ψ with the sign of its argument: for odd φ both factors have
    the sign of g, for one-signed φ both have φ's sign. -/
lemma sign_mul_pair (hS : Hyp S) {ψ : ℝ → ℝ} (hψ : ∀ y, 0 ≤ y → 0 ≤ ψ y) (hψ' : ∀ y, y ≤ 0 → ψ y ≤ 0) {α : ℝ}
    (hα : 0 ≤ α) (g B : ℝ) : 0 ≤ ψ (S.φ g) * (S.φ (α * g + B) + S.φ (α * g - B)) := by
  rcases hS.oddOrOneSigned with ho | hp | hn
  · rcases le_total 0 g with hg | hg
    · refine mul_nonneg (hψ _ ?_) (pair_nonneg S hS ho (mul_nonneg hα hg) B)
      simpa [ho.map_zero] using hS.mono.monotone hg
    · refine mul_nonneg_of_nonpos_of_nonpos (hψ' _ ?_) ?_
      · simpa [ho.map_zero] using hS.mono.monotone hg
      · have h := pair_nonneg S hS ho (neg_nonneg.2 (mul_nonpos_of_nonneg_of_nonpos hα hg)) B
        rw [show -(α * g) + B = -(α * g - B) by ring, show -(α * g) - B = -(α * g + B) by ring, ho, ho] at h
        linarith
  · exact mul_nonneg (hψ _ (hp g)) (add_nonneg (hp _) (hp _))
  · exact mul_nonneg_of_nonpos_of_nonpos (hψ' _ (hn g)) (add_nonpos (hn _) (hn _))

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

/-- φ(g) (φ(α g + B) + φ(α g - B)) ≥ 0 for α ≥ 0. -/
lemma phi_mul_pair_alpha (hS : Hyp S) {α : ℝ} (hα : 0 ≤ α) (g B : ℝ) :
    0 ≤ S.φ g * (S.φ (α * g + B) + S.φ (α * g - B)) :=
  sign_mul_pair S hS (fun _ h => h) (fun _ h => h) hα g B

/-- A scaled step direction against a symmetric pair centred at α g, α ≥ 0. -/
lemma a_dn_pair_alpha (hS : Hyp S) {α : ℝ} (hα : 0 ≤ α) (a g B : ℝ) :
    0 ≤ a * S.dnK (a * S.φ g) * (S.φ (α * g + B) + S.φ (α * g - B)) :=
  sign_mul_pair S hS (fun _ h => mul_dn_nonneg S hS a h) (fun _ h => mul_dn_nonpos S hS a h) hα g B

/-- The readout's update direction against a symmetric pair centred at α g, α ≥ 0. -/
lemma dn_pair_alpha (hS : Hyp S) {α b : ℝ} (hα : 0 ≤ α) (hb : 0 < b) (g B : ℝ) :
    0 ≤ S.dnK (S.φ g * b) * (S.φ (α * g + B) + S.φ (α * g - B)) :=
  sign_mul_pair S hS (fun _ h => dn_nonneg_of S hS (mul_nonneg h hb.le))
    (fun _ h => dn_nonpos_of S hS (mul_nonpos_of_nonpos_of_nonneg h hb.le)) hα g B

lemma phi_mul_pair (hS : Hyp S) (h u : ℝ) : 0 ≤ S.φ h * (S.φ (h - u) + S.φ (h + u)) := by
  simpa [add_comm] using phi_mul_pair_alpha S hS zero_le_one h u

/-- A scaled step direction against a symmetric pair of new activations. -/
lemma a_dn_pair (hS : Hyp S) (a h u : ℝ) : 0 ≤ a * S.dnK (a * S.φ h) * (S.φ (h - u) + S.φ (h + u)) := by
  simpa [add_comm] using a_dn_pair_alpha S hS zero_le_one a h u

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
