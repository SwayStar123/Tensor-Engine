/- Soundness of the verified core's scales with LP unknowns (`Core/Affine.lean`), the instance the generic rule
   evaluator (`Rules/Generic/Eval.lean`) runs the shipped rules on: the value of a scale on a ray at an assignment of
   the unknowns, and every operation exact for all assignments (the unknowns' signs are free). -/
import TensorEngine.Core.Affine
import TensorEngine.Proofs.Core.Scale
import TensorEngine.Proofs.Core.ScaleLaws

namespace TensorEngine.Core.Affine

open TensorEngine.Rules

variable (A : Finset String) (r : String → ℝ) (U : Finset String) (u : String → ℝ)

/-- The value on the ray `r` when each unknown `x` has value `u x` on that ray. -/
noncomputable def den (a : Affine) : ℝ := Scale.sval A r a.const + Exp.val U u a.coeffs

theorem den_ofExp (e : Exp) : den A r U u (ofExp e) = Exp.val A r e := by
  have h : Exp.val U u [] = 0 := Exp.val_one U u
  simp [den, ofExp, ofScale, Scale.sval, Scale.gval, h]

theorem wf_ofExp (e : Exp) : (ofExp e).wf = true := rfl

variable {A r U u} {a b c : Affine}

theorem den_add (ha : a.wf = true) (hb : b.wf = true) : den A r U u (add a b) = den A r U u a + den A r U u b := by
  simp only [den, add, Scale.sval_add ha hb, Exp.val_add]
  ring

theorem den_sub (ha : a.wf = true) (hb : b.wf = true) : den A r U u (sub a b) = den A r U u a - den A r U u b := by
  simp only [den, sub, Scale.sval_sub ha hb, Exp.val_sub]
  ring

theorem den_smul (k : Rat) (ha : a.wf = true) : den A r U u (smul k a) = k * den A r U u a := by
  simp only [den, smul, Scale.sval_smul k ha, Exp.val_smul]
  ring

theorem wf_add (ha : a.wf = true) (hb : b.wf = true) : (add a b).wf = true := Scale.wf_add ha hb

theorem wf_sub (ha : a.wf = true) (hb : b.wf = true) : (sub a b).wf = true := Scale.wf_sub ha hb

theorem wf_smul (k : Rat) (ha : a.wf = true) : (smul k a).wf = true := Scale.wf_smul k ha

private theorem coeffs_eq (h : a.comparable b = true) : a.coeffs = b.coeffs := by
  simpa [comparable] using h

private theorem max_ok (h : max a b = .ok c) :
    a.coeffs = b.coeffs ∧ a.wf = true ∧ b.wf = true ∧ c = ⟨Scale.max a.const b.const, a.coeffs⟩ := by
  unfold max at h
  split_ifs at h with hc hw
  cases h
  simp only [Bool.not_eq_true, Bool.not_eq_false', Bool.and_eq_true] at hc hw
  exact ⟨coeffs_eq hc, hw.1, hw.2, rfl⟩

private theorem min_ok (h : min a b = .ok c) :
    a.coeffs = b.coeffs ∧ a.wf = true ∧ b.wf = true ∧ c = ⟨Scale.min a.const b.const, a.coeffs⟩ := by
  unfold min at h
  split_ifs at h with hc hw
  cases h
  simp only [Bool.not_eq_true, Bool.not_eq_false', Bool.and_eq_true] at hc hw
  exact ⟨coeffs_eq hc, hw.1, hw.2, rfl⟩

theorem max_exact (h : max a b = .ok c) :
    c.wf = true ∧ den A r U u c = Max.max (den A r U u a) (den A r U u b) := by
  obtain ⟨he, ha, hb, rfl⟩ := max_ok h
  refine ⟨Scale.wf_max ha hb, ?_⟩
  simp only [den, Scale.sval_max ha hb, he, max_add_add_right]

theorem min_exact (h : min a b = .ok c) :
    c.wf = true ∧ den A r U u c = Min.min (den A r U u a) (den A r U u b) := by
  obtain ⟨he, ha, hb, rfl⟩ := min_ok h
  refine ⟨Scale.wf_min ha hb, ?_⟩
  simp only [den, Scale.sval_min ha hb, he, min_add_add_right]

private theorem le_ok {t : Bool} (h : le a b = .ok t) : a.coeffs = b.coeffs ∧ Scale.le a.const b.const = .ok t := by
  unfold le at h
  split_ifs at h with hc
  exact ⟨coeffs_eq hc, h⟩

theorem le_true (h : le a b = .ok true) (hr : ∀ x, 0 ≤ r x) : den A r U u a ≤ den A r U u b := by
  obtain ⟨he, hs⟩ := le_ok h
  rw [den, den, he]
  exact add_le_add_left (Scale.le_true hs hr) _

/-- `le` answering `false`: a nonnegative rational ray on which `a > b` whatever the unknowns are. -/
theorem le_false (h : le a b = .ok false) (hA : ∀ x ∈ a.const.axes ++ b.const.axes, x ∈ A) :
    ∃ w : Core.Ray, (∀ x, 0 ≤ (w.get x : ℝ)) ∧
      ∀ U u, den A (fun x => w.get x) U u b < den A (fun x => w.get x) U u a := by
  obtain ⟨he, hs⟩ := le_ok h
  obtain ⟨w, hw, hlt⟩ := Scale.le_false hs hA
  refine ⟨w, hw, fun U u => ?_⟩
  rw [den, den, he]
  exact add_lt_add_left hlt _

theorem pruneBelow_true (h : pruneBelow a b = .ok true) (hr : ∀ x, 0 ≤ r x) : den A r U u a ≤ den A r U u b := by
  unfold pruneBelow at h
  split_ifs at h with hc
  · rw [den, den, coeffs_eq hc]
    exact add_le_add_left (Scale.le_true h hr) _
  · cases h

/-- A ray of nonnegative growth rates over `A`, and the unknowns' values `u` on it over `U`. -/
structure Point where
  A : Finset String
  r : String → ℝ
  r_nonneg : ∀ x, 0 ≤ r x
  U : Finset String
  u : String → ℝ

noncomputable instance : ExactScaleAlg Affine where
  Point := Point
  Valid a := a.wf = true
  den p a := den p.A p.r p.U p.u a
  axes p := p.A
  rates p := p.r
  rates_nonneg p := p.r_nonneg
  valid_ofExp := wf_ofExp
  den_ofExp p e := den_ofExp p.A p.r p.U p.u e
  valid_add := wf_add
  valid_sub := wf_sub
  valid_smul k _ := wf_smul k
  den_add _ _ _ := den_add
  den_sub _ _ _ := den_sub
  den_smul _ k _ := den_smul k
  max_bound p a b c _ _ h := by
    obtain ⟨hc, he⟩ := max_exact (A := p.A) (r := p.r) (U := p.U) (u := p.u) h
    exact ⟨hc, he ▸ le_max_left _ _, he ▸ le_max_right _ _⟩
  min_bound p a b c _ _ h := by
    obtain ⟨hc, he⟩ := min_exact (A := p.A) (r := p.r) (U := p.U) (u := p.u) h
    exact ⟨hc, he ▸ min_le_left _ _, he ▸ min_le_right _ _⟩
  le_sound p _ _ _ _ h := le_true h p.r_nonneg
  pruneBelow_sound p _ _ _ _ h := pruneBelow_true h p.r_nonneg
  saturate_bound p x cap c _ _ h := by
    obtain ⟨hc, he⟩ := min_exact (A := p.A) (r := p.r) (U := p.U) (u := p.u) h
    exact ⟨hc, he.ge, he ▸ min_le_right _ _⟩
  max_exact _ _ _ _ _ _ h := (max_exact h).2
  min_exact _ _ _ _ _ _ h := (min_exact h).2
  saturate_exact _ _ _ _ _ _ h := (min_exact h).2

end TensorEngine.Core.Affine
