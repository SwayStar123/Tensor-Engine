/- Soundness of the verified core's scales (`TensorEngine/Core/Scale.lean`): the value of a scale on a ray of growth
   rates (`sval`), and what `le`, `max` and `add` compute about it. `le` is exact both ways: `true` means at most on
   every nonnegative ray, `false` exhibits one where it fails. -/
import TensorEngine.Core.Scale
import TensorEngine.Proofs.RuleCheck.Exp

namespace TensorEngine.Core.Scale

open TensorEngine.Rules TensorEngine.Rules.Exp

variable (A : Finset String) (r : String → ℝ)

/-- The min over a group of its monomials' exponents along `r` (0 for no monomial, which `wf` excludes). -/
noncomputable def gval : List Exp → ℝ
  | [] => 0
  | [m] => val A r m
  | m :: n :: g => Min.min (val A r m) (gval (n :: g))

/-- The exponent of a scale along the rates `r` over the axes `A`: the max over groups of `gval`. -/
noncomputable def sval : Scale → ℝ
  | [] => 0
  | [g] => gval A r g
  | g :: h :: s => Max.max (gval A r g) (sval (h :: s))

variable {A r}

theorem gval_le {g : List Exp} {m : Exp} (hm : m ∈ g) : gval A r g ≤ val A r m := by
  sorry

theorem exists_gval_eq {g : List Exp} (hg : g ≠ []) : ∃ m ∈ g, gval A r g = val A r m := by
  sorry

theorem le_sval {s : Scale} {g : List Exp} (hg : g ∈ s) : gval A r g ≤ sval A r s := by
  sorry

theorem exists_sval_eq {s : Scale} (hs : s ≠ []) : ∃ g ∈ s, sval A r s = gval A r g := by
  sorry

/-- A certificate refutes every nonnegative ray positive on all rows. -/
theorem certifies_sound {rows : List Exp} {y : List Rat} (h : certifies rows y = true) (hr : ∀ a, 0 ≤ r a) :
    ¬ ∀ row ∈ rows, 0 < val A r row := by
  sorry

/-- `search` answering no ray refutes every nonnegative ray positive on `rows` where `min F` exceeds each group's min
    (through a monomial of the group below every monomial of `F`). -/
theorem search_none {F : List Exp} {Hs : List (List Exp)} {rows : List Exp}
    (h : search F Hs rows = .ok none) (hr : ∀ a, 0 ≤ r a) :
    ¬ ((∀ row ∈ rows, 0 < val A r row) ∧ ∀ H ∈ Hs, ∃ h ∈ H, ∀ m ∈ F, val A r h < val A r m) := by
  sorry

/-- `le f g = true`: `f ≤ g` on every nonnegative ray, over any axes. -/
theorem le_true {f g : Scale} (h : le f g = .ok true) (hr : ∀ a, 0 ≤ r a) : sval A r f ≤ sval A r g := by
  sorry

/-- `le f g = false`: a nonnegative ray, rational, on which `f > g`, over any axes containing theirs. -/
theorem le_false {f g : Scale} (h : le f g = .ok false) (hA : ∀ a ∈ f.axes ++ g.axes, a ∈ A) :
    ∃ w : Ray, (∀ a, 0 ≤ (w.get a : ℝ)) ∧ sval A (fun a => (w.get a : ℝ)) g < sval A (fun a => (w.get a : ℝ)) f := by
  sorry

/-- `le` answers on every well-formed pair unless its search fails (it never answers on others). -/
theorem le_wf {f g : Scale} {b : Bool} (h : le f g = .ok b) : f.wf = true ∧ g.wf = true := by
  sorry

theorem sval_max {f g : Scale} (hf : f.wf = true) (hg : g.wf = true) :
    sval A r (max f g) = Max.max (sval A r f) (sval A r g) := by
  sorry

theorem sval_add {f g : Scale} (hf : f.wf = true) (hg : g.wf = true) :
    sval A r (add f g) = sval A r f + sval A r g := by
  sorry

theorem wf_max {f g : Scale} (hf : f.wf = true) (hg : g.wf = true) : (max f g).wf = true := by
  sorry

theorem wf_add {f g : Scale} (hf : f.wf = true) (hg : g.wf = true) : (add f g).wf = true := by
  sorry

end TensorEngine.Core.Scale
