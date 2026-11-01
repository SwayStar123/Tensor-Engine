/- A coherent second-step full-network remainder, derived from initialization events. -/
import TensorEngine.Proofs.BlockDepthTwo.TwoStepLower
import TensorEngine.Proofs.BlockDepthTwo.TwoStepNetwork

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Finset Programs Programs.ResNet

variable {n : ℕ}

/-- Full updates and blockwise tangents share a boundary estimate derived from the base operator bounds. -/
lemma trained_tangent_boundary_bounds {c a R δ : ℝ} (hn : 0 < n)
    (ha : 0 ≤ a) (hR : 0 ≤ R) (hδ : δ ≤ 1 / 8)
    (L : ℕ) (A B : ℕ → Mat n) (u : Vec n)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hu : nrm u = 1)
    (hsmall : Real.exp (|c| * (R + 4 * a * R) ^ 2 * L) - 1 ≤ δ) :
    let x := netX c A B u
    let d := downstream c L A B u
    let A₂ := fun l => updatedA a 1 (A l) (B l) (x l) (d l)
    let B₂ := fun l => updatedB a 1 (A l) (B l) (x l) (d l)
    ((∀ l ≤ L, nrm (fun i => x l i - u i) ≤ δ) ∧
      (∀ l < L, nrm (fun i => d l i - u i) ≤ δ)) ∧
    ((∀ l ≤ L, nrm (fun i => netX c A₂ B₂ u l i - u i) ≤ δ) ∧
      (∀ l < L, nrm (fun i => downstream c L A₂ B₂ u l i - u i) ≤ δ)) ∧
    (∀ l ≤ L, nrm (fun i => tangent c a 1 L A B u u l i - u i) ≤ δ) := by
  let x := netX c A B u
  let d := downstream c L A B u
  let U := 4 * a * R
  let T := R + U
  let A₂ := fun l => updatedA a 1 (A l) (B l) (x l) (d l)
  let B₂ := fun l => updatedB a 1 (A l) (B l) (x l) (d l)
  have hU : 0 ≤ U := by dsimp [U]; positivity
  have hT : 0 ≤ T := add_nonneg hR hU
  have hRT : R ≤ T := by dsimp [T]; linarith
  have hsmallR : Real.exp (|c| * R ^ 2 * L) - 1 ≤ δ := by
    apply le_trans _ hsmall
    change Real.exp (|c| * R ^ 2 * L) - 1 ≤ Real.exp (|c| * T ^ 2 * L) - 1
    gcongr
  have hb := boundary_signal_bounds hR A B u L hA hB hu hsmallR
  have hx : ∀ l ≤ L, nrm (x l) ≤ 2 := by
    intro l hl
    have h := nrm_add_le u (fun i => x l i - u i)
    simp only [add_sub_cancel, hu] at h
    have hx' := hb.1 l hl
    change nrm (fun i => x l i - u i) ≤ δ at hx'
    linarith
  have hd : ∀ l < L, nrm (d l) ≤ 2 := by
    intro l hl
    have h := nrm_add_le u (fun i => d l i - u i)
    simp only [add_sub_cancel, hu] at h
    have hd' := hb.2 l hl
    change nrm (fun i => d l i - u i) ≤ δ at hd'
    linarith
  have hda : ∀ l < L, Stab.OpNormLe (deltaA a 1 (B l) (x l) (d l)) U := by
    intro l hl
    have h := opNorm_deltaA (a := a) (χ := 1) hn hR (by norm_num : (0 : ℝ) ≤ 2)
      (hB l hl) (hx l hl.le) (hd l hl)
    simpa only [mul_one, abs_of_nonneg ha, show (2 : ℝ) ^ 2 = 4 by norm_num,
      mul_right_comm a R 4, mul_comm a 4] using h
  have hdb : ∀ l < L, Stab.OpNormLe (deltaB a 1 (A l) (x l) (d l)) U := by
    intro l hl
    have h := opNorm_deltaB (a := a) (χ := 1) hn hR (by norm_num : (0 : ℝ) ≤ 2)
      (hA l hl) (hx l hl.le) (hd l hl)
    simpa only [mul_one, abs_of_nonneg ha, show (2 : ℝ) ^ 2 = 4 by norm_num,
      mul_right_comm a R 4, mul_comm a 4] using h
  have hA₂ : ∀ l < L, Stab.OpNormLe (A₂ l) T := fun l hl =>
    DepthRay.opNormLe_add hn (hA l hl) (hda l hl) hR hU
  have hB₂ : ∀ l < L, Stab.OpNormLe (B₂ l) T := fun l hl =>
    DepthRay.opNormLe_add hn (hB l hl) (hdb l hl) hR hU
  refine ⟨hb, boundary_signal_bounds hT A₂ B₂ u L hA₂ hB₂ hu hsmall, ?_⟩
  intro l hl
  have h := nrm_stack_sub_boundary (c := c) (sq_nonneg T)
    (fun k => tangentBranch a 1 (A k) (B k) (x k) (d k)) u L
    (fun k hk z => nrm_tangentBranch_le hR hU (hA k hk) (hB k hk) (hda k hk) (hdb k hk) z) l hl
  change nrm (fun i => tangent c a 1 L A B u u l i - u i) ≤ _ at h
  refine h.trans ?_
  rw [hu, mul_one]
  apply le_trans _ hsmall
  change Real.exp (|c| * T ^ 2 * l) - 1 ≤ Real.exp (|c| * T ^ 2 * L) - 1
  gcongr

/-- The signed second-step gap is bounded away from zero using only initial matrices and scalar budgets. -/
theorem secondSGD_gap_initial_event {c η a R δ r : ℝ} (hn : 0 < n)
    (hc : 0 ≤ c) (ha : 0 ≤ a) (hrate : η * c = a) (hR : 0 ≤ R)
    (hδ : 0 ≤ δ) (hδsmall : δ ≤ 1 / 8) (hr : 0 ≤ r)
    (L : ℕ) (A B : ℕ → Mat n) (u : Vec n)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hu : nrm u = 1)
    (hAu : ∀ l < L, 1 / 16 ≤ Stab.ms (mv (A l) u))
    (hBu : ∀ l < L, 1 / 16 ≤ Stab.ms (mv (trans (B l)) u))
    (hcorr : ∀ l < L, |corr (A l) (B l) u u| ≤ r)
    (hsmall : Real.exp (|c| * ((R + 4 * a * R) + 4 * a * (R + 4 * a * R)) ^ 2 * L) - 1 ≤ δ)
    (henergy : R ^ 2 * (2 * δ + δ ^ 2) ≤ 1 / 32)
    (herror : (1 + 16 * a ^ 2) * (r + R ^ 2 * (2 * δ + δ ^ 2)) +
      (R + 4 * a * R) ^ 2 * (8 * δ + 4 * δ ^ 2) ≤ a / 32) :
    dot u (secondSGD c η L id A B u u) - dot u (secondTangent c η L id A B u u)
      ≤ -(L : ℝ) * c * a ^ 3 / 256 := by
  let S := R + 4 * a * R
  let U := 4 * a * S
  let T := S + U
  let A₁ := sgdMatricesA c η L id A B u u
  let B₁ := sgdMatricesB c η L id A B u u
  let x := netX c A₁ B₁ u
  let d := downstream c L A₁ B₁ u
  let A₂ := fun l => updatedA a 1 (A₁ l) (B₁ l) (x l) (d l)
  let B₂ := fun l => updatedB a 1 (A₁ l) (B₁ l) (x l) (d l)
  let y := tangent c a 1 L A₁ B₁ u u
  have hS : 0 ≤ S := by dsimp [S]; positivity
  have hU : 0 ≤ U := by dsimp [U]; positivity
  have hT : 0 ≤ T := add_nonneg hS hU
  have hRS : R ≤ S := by dsimp [S]; nlinarith
  have hST : S ≤ T := by dsimp [T]; linarith
  have hsmallS : Real.exp (|c| * S ^ 2 * L) - 1 ≤ δ := by
    apply le_trans _ hsmall
    change Real.exp (|c| * S ^ 2 * L) - 1 ≤ Real.exp (|c| * T ^ 2 * L) - 1
    gcongr
  have hsmallR : Real.exp (|c| * R ^ 2 * L) - 1 ≤ δ := by
    apply le_trans _ hsmallS
    gcongr
  have hfirst := first_id_sgd_op_bounds hn ha hrate hR hδsmall L A B u hA hB hu hsmallR
  have hA₁ : ∀ l < L, Stab.OpNormLe (A₁ l) S := hfirst.1
  have hB₁ : ∀ l < L, Stab.OpNormLe (B₁ l) S := hfirst.2
  have hlearned : ∀ l < L, corr (A₁ l) (B₁ l) (x l) (d l) ≤ -(a / 64) := by
    intro l hl
    have h := learnedCorr_initial_event_le hn ha hrate hR hδ hδsmall hr L A B u
      hA hB hu hl (hAu l hl) (hBu l hl) (hcorr l hl) hsmallS henergy herror
    change corr (A₁ l) (B₁ l) (x l) (d l) ≤ -a / 64 at h
    simpa only [neg_div] using h
  have hboundary := trained_tangent_boundary_bounds hn ha hS hδsmall L A₁ B₁ u hA₁ hB₁ hu hsmall
  have hb₁ := hboundary.1
  have hb₂ := hboundary.2.1
  have hy := hboundary.2.2
  have hmsu : Stab.ms u = 1 := by
    rw [← nrm_sq, hu]
    norm_num
  have hbudget : (1 / 2 : ℝ) ≤ Stab.ms u - 2 * nrm u * δ - δ ^ 2 := by
    rw [hmsu, hu]
    nlinarith [sq_nonneg (δ - 1 / 8)]
  have hxy : ∀ l < L, (1 / 2 : ℝ) ≤ dot (x l) (y l) := by
    intro l hl
    exact hbudget.trans (dot_near_boundary_lower hδ u (x l) (y l) (hb₁.1 l hl.le) (hy l hl.le))
  have hdd : ∀ l < L, (1 / 2 : ℝ) ≤ dot (downstream c L A₂ B₂ u l) (d l) := by
    intro l hl
    exact hbudget.trans (dot_near_boundary_lower hδ u _ _ (hb₂.2 l hl) (hb₁.2 l hl))
  have hgap := stack_trained_tangent_readout_le c a 1 (1 / 2) (a / 64) L A₁ B₁ x d u u
    hc (by norm_num) (by positivity) hlearned hxy hdd
  rw [secondSGD_eq_trained c η L id A B u u differentiableAt_id]
  simp only [secondTangent, deriv_id, hrate]
  change dot u (trained c a 1 L A₁ B₁ u u L) - dot u (tangent c a 1 L A₁ B₁ u u L) ≤ _
  exact hgap.trans_eq (by ring)

/-- The second-step whole-network gap also has a depth-independent upper bound from initialization. -/
theorem secondSGD_gap_initial_event_upper {c η a R δ : ℝ} (hn : 0 < n)
    (ha : 0 ≤ a) (hrate : η * c = a) (hR : 0 ≤ R) (hδsmall : δ ≤ 1 / 8)
    (L : ℕ) (A B : ℕ → Mat n) (u : Vec n)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hu : nrm u = 1)
    (hsmall : Real.exp (|c| * ((R + 4 * a * R) + 4 * a * (R + 4 * a * R)) ^ 2 * L) - 1 ≤ δ) :
    |dot u (secondSGD c η L id A B u u) - dot u (secondTangent c η L id A B u u)| ≤ 2 * δ := by
  let S := R + 4 * a * R
  let T := S + 4 * a * S
  let A₁ := sgdMatricesA c η L id A B u u
  let B₁ := sgdMatricesB c η L id A B u u
  have hS : 0 ≤ S := by dsimp [S]; positivity
  have hRS : R ≤ S := by dsimp [S]; nlinarith
  have hST : S ≤ T := by dsimp [T]; nlinarith
  have hsmallR : Real.exp (|c| * R ^ 2 * L) - 1 ≤ δ := by
    apply le_trans _ hsmall
    change Real.exp (|c| * R ^ 2 * L) - 1 ≤ Real.exp (|c| * T ^ 2 * L) - 1
    have hRT := hRS.trans hST
    gcongr
  have hfirst := first_id_sgd_op_bounds hn ha hrate hR hδsmall L A B u hA hB hu hsmallR
  have hb := trained_tangent_boundary_bounds hn ha hS hδsmall L A₁ B₁ u hfirst.1 hfirst.2 hu hsmall
  have hf := hb.2.1.1 L le_rfl
  have ht := hb.2.2 L le_rfl
  change nrm (fun i => trained c a 1 L A₁ B₁ u u L i - u i) ≤ δ at hf
  have hd := nrm_sub_le (fun i => trained c a 1 L A₁ B₁ u u L i - u i)
    (fun i => tangent c a 1 L A₁ B₁ u u L i - u i)
  have he : (fun i => (trained c a 1 L A₁ B₁ u u L i - u i) -
      (tangent c a 1 L A₁ B₁ u u L i - u i)) =
      fun i => trained c a 1 L A₁ B₁ u u L i - tangent c a 1 L A₁ B₁ u u L i := by
    funext i
    ring
  rw [he] at hd
  have hnorm : nrm (fun i => trained c a 1 L A₁ B₁ u u L i - tangent c a 1 L A₁ B₁ u u L i) ≤ 2 * δ := by
    linarith
  rw [secondSGD_eq_trained c η L id A B u u differentiableAt_id]
  simp only [secondTangent, deriv_id, hrate]
  rw [dot_sub_right]
  exact (abs_avg_le _ _).trans (by simpa only [hu, one_mul] using hnorm)

#print axioms trained_tangent_boundary_bounds
#print axioms secondSGD_gap_initial_event
#print axioms secondSGD_gap_initial_event_upper

end TensorEngine.BlockDepthTwo
