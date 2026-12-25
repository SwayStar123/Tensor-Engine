/- Soundness of the verified core's scales with LP unknowns (`Core/Affine.lean`), the instance the generic rule
   evaluator (`Rules/Generic/Eval.lean`) is meant to run the shipped rules on: the value of a scale on a ray at an
   assignment of the unknowns, and each of `ofExp`, `add`, `sub`, `smul`, `max`, `min` exact for all assignments (the
   unknowns' signs are free); `le` and `pruneBelow` sound when they answer `true`. Per operation only: nothing here
   is about an evaluation, nor about `var`, `unknown`, `isMono`, `isOne` or `rate`. -/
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
    a.coeffs = b.coeffs ∧ a.wf = true ∧ b.wf = true ∧ c = ⟨joinMax a.const b.const, a.coeffs⟩ := by
  unfold max at h
  split_ifs at h with hc hw
  cases h
  simp only [Bool.not_eq_true, Bool.not_eq_false', Bool.and_eq_true] at hc hw
  exact ⟨coeffs_eq hc, hw.1, hw.2, rfl⟩

private theorem min_ok (h : min a b = .ok c) :
    a.coeffs = b.coeffs ∧ a.wf = true ∧ b.wf = true ∧ c = ⟨joinMin a.const b.const, a.coeffs⟩ := by
  unfold min at h
  split_ifs at h with hc hw
  cases h
  simp only [Bool.not_eq_true, Bool.not_eq_false', Bool.and_eq_true] at hc hw
  exact ⟨coeffs_eq hc, hw.1, hw.2, rfl⟩

private theorem below_le {f g : Scale} (h : below f g = true) (hr : ∀ x, 0 ≤ r x) :
    Scale.sval A r f ≤ Scale.sval A r g := by
  unfold below at h
  split at h
  · exact Scale.le_true (by assumption) hr
  · cases h

private theorem joinMax_exact {f g : Scale} (hf : f.wf = true) (hg : g.wf = true) (hr : ∀ x, 0 ≤ r x) :
    (joinMax f g).wf = true ∧ Scale.sval A r (joinMax f g) = Max.max (Scale.sval A r f) (Scale.sval A r g) := by
  unfold joinMax
  split_ifs with h h'
  · exact ⟨hg, (max_eq_right (below_le h hr)).symm⟩
  · exact ⟨hf, (max_eq_left (below_le h' hr)).symm⟩
  · exact ⟨Scale.wf_max hf hg, Scale.sval_max hf hg⟩

private theorem joinMin_exact {f g : Scale} (hf : f.wf = true) (hg : g.wf = true) (hr : ∀ x, 0 ≤ r x) :
    (joinMin f g).wf = true ∧ Scale.sval A r (joinMin f g) = Min.min (Scale.sval A r f) (Scale.sval A r g) := by
  unfold joinMin
  split_ifs with h h'
  · exact ⟨hf, (min_eq_left (below_le h hr)).symm⟩
  · exact ⟨hg, (min_eq_right (below_le h' hr)).symm⟩
  · exact ⟨Scale.wf_min hf hg, Scale.sval_min hf hg⟩

theorem max_exact (h : max a b = .ok c) (hr : ∀ x, 0 ≤ r x) :
    c.wf = true ∧ den A r U u c = Max.max (den A r U u a) (den A r U u b) := by
  obtain ⟨he, ha, hb, rfl⟩ := max_ok h
  obtain ⟨hw, hv⟩ := joinMax_exact (A := A) ha hb hr
  exact ⟨hw, by simp only [den, hv, he, max_add_add_right]⟩

theorem min_exact (h : min a b = .ok c) (hr : ∀ x, 0 ≤ r x) :
    c.wf = true ∧ den A r U u c = Min.min (den A r U u a) (den A r U u b) := by
  obtain ⟨he, ha, hb, rfl⟩ := min_ok h
  obtain ⟨hw, hv⟩ := joinMin_exact (A := A) ha hb hr
  exact ⟨hw, by simp only [den, hv, he, min_add_add_right]⟩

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
    obtain ⟨hc, he⟩ := max_exact (A := p.A) (r := p.r) (U := p.U) (u := p.u) h p.r_nonneg
    exact ⟨hc, he ▸ le_max_left _ _, he ▸ le_max_right _ _⟩
  min_bound p a b c _ _ h := by
    obtain ⟨hc, he⟩ := min_exact (A := p.A) (r := p.r) (U := p.U) (u := p.u) h p.r_nonneg
    exact ⟨hc, he ▸ min_le_left _ _, he ▸ min_le_right _ _⟩
  le_sound p _ _ _ _ h := le_true h p.r_nonneg
  pruneBelow_sound p _ _ _ _ h := pruneBelow_true h p.r_nonneg
  saturate_bound p x cap c _ _ h := by
    obtain ⟨hc, he⟩ := min_exact (A := p.A) (r := p.r) (U := p.U) (u := p.u) h p.r_nonneg
    exact ⟨hc, he.ge, he ▸ min_le_right _ _⟩
  max_exact p _ _ _ _ _ h := (max_exact h p.r_nonneg).2
  min_exact p _ _ _ _ _ h := (min_exact h p.r_nonneg).2
  saturate_exact p _ _ _ _ _ h := (min_exact h p.r_nonneg).2

end TensorEngine.Core.Affine
