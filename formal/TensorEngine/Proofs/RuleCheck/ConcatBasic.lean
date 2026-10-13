/- The part of `Proofs/RuleCheck/Concat.lean` with the lemmas that use neither the proven claims nor the rule model. -/
import TensorEngine.Proofs.RuleCheck.DeltaBasic
import TensorEngine.Proofs.RuleCheck.ForwardBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

/-- One part's term: a + size_a/2 - total/2. -/
def concatTerm (x size total : Exp) : Exp := ((one.add x).add (size.smul (1 / 2))).add (total.smul (-(1 / 2)))

theorem mapM_pure_run {α β : Type} (g : α → β) (s : Effects) :
    ∀ l : List α, (l.mapM fun p => (pure (g p) : RuleM β)).run s = .ok (l.map g, s) := by
  intro l
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.mapM_cons]
    simp only [StateT.run_bind, StateT.run_pure] at ih ⊢
    show (do let r ← (l.mapM fun p => (pure (g p) : RuleM β)).run s; pure (g a :: r.1, r.2)) = _
    rw [ih]; rfl

/-- The per-part quantities: an optional scale for the part (absent: zero), its size n = N^size exactly. -/
def ConcatPart (A : Finset String) (r : String → ℝ) (ps : Option Exp × Exp) (qn : (ℝ → ℝ) × (ℝ → ℝ)) : Prop :=
  OptScale A r qn.1 ps.1 ∧ Nonneg qn.1 ∧ ∀ N : ℝ, 1 ≤ N → qn.2 N = N ^ val A r ps.2

theorem concat_parts_le :
    ∀ (pairs : List (Option Exp × Exp)) (qs : List ((ℝ → ℝ) × (ℝ → ℝ))), List.Forall₂ (ConcatPart A r) pairs qs →
      ∃ C, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → (qs.map fun qn => qn.2 N * qn.1 N).sum ≤
        C * (((pairs.filterMap fun (part, size) => part.map fun x => (x, size)).map
          fun p => N ^ (2 * val A r p.1 + val A r p.2)).sum) := by
  intro pairs qs hf
  induction hf with
  | nil => exact ⟨0, le_refl _, fun N _ => by simp⟩
  | @cons ps qn pairs qs hp _ ih =>
    obtain ⟨C, hC0, hC⟩ := ih
    obtain ⟨hopt, hnn, hn⟩ := hp
    obtain ⟨part, size⟩ := ps
    cases part with
    | none =>
      refine ⟨C, hC0, fun N hN => ?_⟩
      have h0 : qn.1 N = 0 := hopt N hN
      simpa [h0] using hC N hN
    | some x =>
      have hx : Upper A r qn.1 x := hopt
      obtain ⟨D, hD0, hD⟩ := upper_nonneg_const hx
      refine ⟨D + C, add_nonneg hD0 hC0, fun N hN => ?_⟩
      have hN0 : 0 < N := by linarith
      have hS : 0 ≤ (((pairs.filterMap fun (part, size) => part.map fun x => (x, size)).map
          fun p => N ^ (2 * val A r p.1 + val A r p.2)).sum) := List.sum_nonneg fun y hy => by
        obtain ⟨u, _, rfl⟩ := List.mem_map.mp hy
        exact Real.rpow_nonneg hN0.le _
      have hP : 0 ≤ N ^ (2 * val A r x + val A r size) := Real.rpow_nonneg hN0.le _
      have hterm : qn.2 N * qn.1 N ≤ D * N ^ (2 * val A r x + val A r size) := by
        rw [hn N hN, Real.rpow_add hN0]
        calc N ^ val A r size * qn.1 N ≤ N ^ val A r size * (D * N ^ (2 * val A r x)) :=
              mul_le_mul_of_nonneg_left (hD N hN) (Real.rpow_nonneg hN0.le _)
          _ = _ := by ring
      simp only [List.map_cons, List.sum_cons, List.filterMap_cons, Option.map_some]
      nlinarith [hC N hN]

theorem concat_parts_nonneg :
    ∀ (pairs : List (Option Exp × Exp)) (qs : List ((ℝ → ℝ) × (ℝ → ℝ))), List.Forall₂ (ConcatPart A r) pairs qs →
      ∀ N : ℝ, 1 ≤ N → 0 ≤ (qs.map fun qn => qn.2 N * qn.1 N).sum := by
  intro pairs qs hf N hN
  induction hf with
  | nil => simp
  | @cons ps qn pairs qs hp _ ih =>
    simp only [List.map_cons, List.sum_cons]
    exact add_nonneg (mul_nonneg (by rw [hp.2.2 N hN]; exact Real.rpow_nonneg (by linarith) _) (hp.2.1 N hN)) ih

end TensorEngine.Rules
