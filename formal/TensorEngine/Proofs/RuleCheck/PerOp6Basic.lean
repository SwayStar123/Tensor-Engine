/- Lemmas on kept and paired term lists for `PerOp6.lean`'s backward theorems. -/
import TensorEngine.Proofs.RuleCheck.PerOp5
import TensorEngine.Proofs.RuleCheck.ModelSpec

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### backward of the linear map -/

theorem run_map_ok' {α β : Type} (F : α → β) (m : RuleM α) (s : Effects) (b : β) (s' : Effects)
    (h : (fun p => (F p.1, p.2)) <$> m.run s = .ok (b, s')) : ∃ a, m.run s = .ok (a, s') ∧ b = F a := by
  cases hm : m.run s with
  | error e => rw [hm] at h; cases h
  | ok v =>
    rw [hm] at h
    obtain ⟨a, s1⟩ := v
    have := Except.ok.inj h
    simp only [Prod.mk.injEq] at this
    obtain ⟨rfl, rfl⟩ := this
    exact ⟨a, rfl, rfl⟩

/-! ### the normalised (nGPT) residual -/

theorem sum_map_flatMap_pair {α : Type} (l : List α) (f g : α → Exp) (w : Exp → ℝ) :
    ((l.flatMap fun x => [f x, g x]).map w).sum = (l.map (w ∘ f)).sum + (l.map (w ∘ g)).sum := by
  induction l with
  | nil => simp
  | cons a l ih => simp only [List.flatMap_cons, List.map_append, List.sum_append, List.map_cons, List.sum_cons,
      List.map_nil, List.sum_nil, Function.comp] at ih ⊢; rw [ih]; ring

theorem upperSum_flatMap_pair {α : Type} (l : List α) (f g : α → Exp) {q q1 q2 : ℝ → ℝ}
    (h1 : UpperSum A r q1 (l.map f)) (h2 : UpperSum A r q2 (l.map g)) (hq : ∀ N : ℝ, 1 ≤ N → q N ≤ q1 N + q2 N) :
    UpperSum A r q (l.flatMap fun x => [f x, g x]) := by
  obtain ⟨C, hC⟩ := upperSum_append h1 h2 hq
  refine ⟨C, fun N hN => (hC N hN).trans_eq ?_⟩
  rw [sum_map_flatMap_pair, List.map_append, List.sum_append, List.map_map, List.map_map]

/-- The own-update terms of a normalised residual's delta: the step's update times the stream and the branch. -/
def ownTerms (k : Exp) (mu : Option Exp) (ods : List Exp) (x y : Exp) : List (Option Exp) :=
  match mu with
  | none => []
  | some m => ods.flatMap fun gain =>
    [sumOpt [some k, some m, some gain, some x], sumOpt [some k, some m, some gain, some y]]

theorem keep_map_sumOpt_none (c : Exp) (l : List Exp) :
    keep (l.map (fun gain => sumOpt [some c, some gain, none])) = [] := by
  induction l with
  | nil => rfl
  | cons a l ih => exact ih

theorem keep_map_sumOpt_some (c b : Exp) (l : List Exp) :
    keep (l.map (fun gain => sumOpt [some c, some gain, some b])) = l.map fun gain => (c.add gain).add b := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [List.map_cons] at ih ⊢; rw [← ih]; rfl

theorem keep_ownTerms (k m x y : Exp) (l : List Exp) :
    keep (ownTerms k (some m) l x y) =
      l.flatMap fun gain => [((k.add m).add gain).add x, ((k.add m).add gain).add y] := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    simp only [ownTerms, List.flatMap_cons] at ih ⊢
    rw [keep_append, ih]; rfl

end TensorEngine.Rules
