import TensorEngine.Proofs.ZeroPivot.NoGoDecode
import TensorEngine.Proofs.ZeroPivot.NoGoTransfer

open Finset Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded measurable_eg polyBounded_eg retained limLaw stepRow)

/-- The gate: zero on the decoded sample, the first scalar elsewhere. -/
def nogoGate (u t₀ t₁ : ℝ) : ℝ := if u ∈ decoded t₁ then 0 else t₀

/-- Three independent matrices: two constant inputs read by the scalars, then a gated input
`g(u₀; θ)`; the scalars average a function of column `c`. -/
def nogo (c : ℕ) (g : ℝ → ℝ → ℝ → ℝ) : Program 3 2 where
  mat := fun k => if k = 0 then 0 else if k = 1 then 1 else 2
  tr := fun _ => false
  time := fun _ => 2
  ordered := fun _ _ _ => le_rfl
  scalar := fun j => if j = 0 then .moment (fun x => eg x.1 c)
    else .moment (fun x => independentMoment (eg x.1 c))
  φ := fun k x => if h : 2 ≤ k then g (eg x.1 0) (x.2 ⟨0, h⟩) (x.2 ⟨1, h⟩) else 1

variable {c : ℕ} {g : ℝ → ℝ → ℝ → ℝ}

lemma nogo_mat (k : ℕ) : (nogo c g).mat k = if k = 0 then 0 else if k = 1 then 1 else 2 := rfl

lemma nogo_tr (k : ℕ) : (nogo c g).tr k = false := rfl

lemma nogo_time (j : Fin 2) : (nogo c g).time j = 2 := rfl

lemma nogo_input {k : ℕ} (h : 2 ≤ k) (u : Row k) (t : Row 2) :
    (nogo c g).input k u t = g (eg u 0) (t 0) (t 1) := by
  simp only [Program.input, nogo, h, dite_true]
  rfl

lemma nogo_input_early {k : ℕ} (hk : k < 2) (u : Row k) (t : Row 2) : (nogo c g).input k u t = 1 := by
  simp only [Program.input, nogo, show ¬ 2 ≤ k by omega, dite_false]

lemma nogo_freeze_early {k : ℕ} (hk : k < 2) (u : Row k) : (nogo c g).freeze k u = 1 :=
  nogo_input_early hk u _

private lemma nogo_cls_ne {a b : ℕ} (hab : a < b) (hb : b ≤ 2) :
    cls (nogo c g).mat (nogo c g).tr a ≠ cls (nogo c g).mat (nogo c g).tr b ∧
    cls (nogo c g).mat (nogo c g).tr a ≠ oppClass (nogo c g).mat (nogo c g).tr b := by
  interval_cases b <;> interval_cases a <;> simp [cls, oppClass, bClass, nogo_mat, nogo_tr, Fin.ext_iff]

lemma nogo_retained_empty {b : ℕ} (hb : b ≤ 2) {k : ℕ} (hk : k = b) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → Row k → ℝ) (ν : Measure (Row k)) :
    retained (nogo c g).mat (nogo c g).tr σ φ ν (cls (nogo c g).mat (nogo c g).tr b) = ∅ ∧
    retained (nogo c g).mat (nogo c g).tr σ φ ν (oppClass (nogo c g).mat (nogo c g).tr b) = ∅ := by
  subst hk
  constructor <;>
  · refine Finset.filter_eq_empty_iff.2 fun a ha h => ?_
    have := nogo_cls_ne (c := c) (g := g) (Finset.mem_range.1 ha) hb
    first | exact this.1 h.1 | exact this.2 h.1

end TensorEngine.BorelFeedback
