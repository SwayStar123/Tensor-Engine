import TensorEngine.Core.Closed
import Mathlib.Analysis.SpecialFunctions.Log.Basic

namespace TensorEngine.Core.Closed
noncomputable section

def denote : Value → ℝ
  | .rat q => q
  | .exponential x => Real.exp (denote x)
  | .logarithm q _ => Real.log q

def reals (v : Nat → Option ℝ) : Algebra ℝ :=
  ⟨Rat.cast, Real.exp, fun x => if 0 < x then some (Real.log x) else none, v⟩

lemma exp_ok (x : Value) : denote (exp x) = Real.exp (denote x) := by
  cases x with
  | rat q =>
    by_cases h : q = 0 <;> simp [exp, denote, h]
  | exponential => rfl
  | logarithm q h => exact (Real.exp_log (by exact_mod_cast h : (0 : ℝ) < q)).symm

lemma log_ok {x y : Value} (h : log x = some y) :
    0 < denote x ∧ denote y = Real.log (denote x) := by
  cases x with
  | rat q =>
    simp only [log] at h
    split at h
    · subst q
      cases h
      simp [denote]
    · split at h
      · rename_i hq
        cases h
        exact ⟨by simpa [denote] using hq, rfl⟩
      · contradiction
  | exponential z =>
    cases h
    exact ⟨Real.exp_pos _, (Real.log_exp _).symm⟩
  | logarithm => contradiction

def Agrees (x : Option Value) (r : Option ℝ) := ∀ y, x = some y → r = some (denote y)

lemma step_ok {s : Array (Option Value)} {t : Array (Option ℝ)}
    (ih : ∀ i : Nat, Agrees s[i]?.join t[i]?.join) (v : Nat → Option ℝ) (n : Scalar.Node) :
    Agrees (step exactValues s n) (step (reals v) t n) := by
  intro y h
  unfold step at h ⊢
  split at h <;> simp only [exactValues, reals] at h ⊢
  · cases h
    rfl
  · obtain ⟨x, hx, rfl⟩ := Option.map_eq_some_iff.mp h
    rw [ih _ x hx]
    simp [exp_ok]
  · obtain ⟨x, hx, hy⟩ := Option.bind_eq_some_iff.mp h
    rw [ih _ x hx]
    simp [(log_ok hy).1, (log_ok hy).2]
  · contradiction

lemma size {α} (a : Algebra α) (ns : List Scalar.Node) : (eval a ns).size = ns.length := by
  induction ns using List.reverseRecOn with
  | nil => rfl
  | append_singleton ns n ih => simpa [eval, List.foldl_append] using ih

lemma eval_ok (v : Nat → Option ℝ) (ns : List Scalar.Node) :
    ∀ i : Nat, Agrees (eval exactValues ns)[i]?.join (eval (reals v) ns)[i]?.join := by
  induction ns using List.reverseRecOn with
  | nil => simp [eval, Agrees]
  | append_singleton ns n ih =>
    intro i
    have push {α} (a : Algebra α) :
        eval a (ns ++ [n]) = (eval a ns).push (step a (eval a ns) n) := by
      simp [eval]
    rw [push, push, Array.getElem?_push, Array.getElem?_push, size, size]
    split
    · exact step_ok ih v n
    · exact ih i

/-- Even leaving every opaque site undefined, the reported slot evaluates to the
    positive rational. In particular it reads no input and every logarithm is in domain. -/
theorem literals_sound {ns : List Scalar.Node} {i : Nat} {q : ℚ}
    (h : (literals ns)[i]?.join = some q) :
    0 < q ∧ ∀ v : Nat → Option ℝ, (eval (reals v) ns)[i]?.join = some (q : ℝ) := by
  rw [literals, Array.getElem?_map] at h
  cases hx : (eval exactValues ns)[i]? with
  | none => simp [hx] at h
  | some x =>
    have hq : publish x = some q := by simpa [hx] using h
    unfold publish at hq
    split at hq
    · split at hq
      · cases hq
        exact ⟨by assumption, fun v => eval_ok v ns i (.rat q) (by simp [hx])⟩
      · contradiction
    · contradiction

end
end TensorEngine.Core.Closed
