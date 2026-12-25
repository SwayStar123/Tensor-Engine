/- The laws of the scale algebras the generic rule evaluator (`Rules/Generic/Eval.lean`) runs on
   (`Rules/Generic/Algebra.lean`): a scale's value on a ray of growth rates, and what each operation the evaluator
   takes guarantees about it. The instance for `Exp` (componentwise `max` / `min`: bounds only) is here, the exact one
   for scales with LP unknowns in `Proofs/Core/Affine.lean`. -/
import TensorEngine.Rules.Generic.Algebra
import TensorEngine.Proofs.RuleCheck.Exp

namespace TensorEngine.Rules

/-- A scale algebra with a value at every point (a ray of growth rates, and an assignment of any unknowns), each
    of `ofExp`, `add`, `sub`, `smul`, `max`, `min`, `saturate` bounding the value of its result when it succeeds, `le`
    and `pruneBelow` sound when they answer `true`; `Valid` scales are those the laws are stated on and preserve.
    No law forces a partial operation to succeed, and none is about `unknown`, `isMono`, `isOne` or `rate`. -/
class LawfulScaleAlg (S : Type) [ScaleAlg S] where
  Point : Type
  Valid : S → Prop
  den : Point → S → ℝ
  axes : Point → Finset String
  rates : Point → String → ℝ
  rates_nonneg (p a) : 0 ≤ rates p a
  valid_ofExp (e : Exp) : Valid (ScaleAlg.ofExp e)
  den_ofExp (p) (e : Exp) : den p (ScaleAlg.ofExp e) = Exp.val (axes p) (rates p) e
  valid_add {a b : S} : Valid a → Valid b → Valid (ScaleAlg.add a b)
  valid_sub {a b : S} : Valid a → Valid b → Valid (ScaleAlg.sub a b)
  valid_smul (k : Rat) {a : S} : Valid a → Valid (ScaleAlg.smul k a)
  den_add (p) {a b : S} : Valid a → Valid b → den p (ScaleAlg.add a b) = den p a + den p b
  den_sub (p) {a b : S} : Valid a → Valid b → den p (ScaleAlg.sub a b) = den p a - den p b
  den_smul (p) (k : Rat) {a : S} : Valid a → den p (ScaleAlg.smul k a) = k * den p a
  max_bound (p) {a b c : S} : Valid a → Valid b → ScaleAlg.max a b = .ok c →
    Valid c ∧ den p a ≤ den p c ∧ den p b ≤ den p c
  min_bound (p) {a b c : S} : Valid a → Valid b → ScaleAlg.min a b = .ok c →
    Valid c ∧ den p c ≤ den p a ∧ den p c ≤ den p b
  le_sound (p) {a b : S} : Valid a → Valid b → ScaleAlg.le a b = .ok true → den p a ≤ den p b
  pruneBelow_sound (p) {a b : S} : Valid a → Valid b → ScaleAlg.pruneBelow a b = .ok true → den p a ≤ den p b
  saturate_bound (p) {x cap c : S} : Valid x → Valid cap → ScaleAlg.saturate x cap = .ok c →
    Valid c ∧ min (den p x) (den p cap) ≤ den p c ∧ den p c ≤ den p cap

/-- `max`, `min` and `saturate` give the exact value when they succeed, not only a bound. -/
class ExactScaleAlg (S : Type) [ScaleAlg S] extends LawfulScaleAlg S where
  max_exact (p) {a b c : S} : Valid a → Valid b → ScaleAlg.max a b = .ok c → den p c = max (den p a) (den p b)
  min_exact (p) {a b c : S} : Valid a → Valid b → ScaleAlg.min a b = .ok c → den p c = min (den p a) (den p b)
  saturate_exact (p) {x cap c : S} : Valid x → Valid cap → ScaleAlg.saturate x cap = .ok c →
    den p c = min (den p x) (den p cap)

open LawfulScaleAlg

section maxList

variable {S : Type} [ScaleAlg S]

private theorem foldlM_max_bound [LawfulScaleAlg S] (p : Point S) {ts : List S} {a c : S} (ha : Valid a)
    (hts : ∀ t ∈ ts, Valid t) (h : ts.foldlM ScaleAlg.max a = .ok c) :
    Valid c ∧ ∀ t ∈ a :: ts, den p t ≤ den p c := by
  induction ts generalizing a with
  | nil =>
    cases h
    simpa using ha
  | cons t ts ih =>
    rw [List.foldlM_cons] at h
    cases hm : ScaleAlg.max a t with
    | error e => simp [hm, Bind.bind, Except.bind] at h
    | ok d =>
      rw [hm] at h
      obtain ⟨hd, had, htd⟩ := max_bound p ha (hts t (by simp)) hm
      obtain ⟨hc, hle⟩ := ih hd (fun u hu => hts u (List.mem_cons_of_mem _ hu)) h
      have hdc := hle d (by simp)
      refine ⟨hc, fun u hu => ?_⟩
      rcases List.mem_cons.mp hu with rfl | hu
      · exact had.trans hdc
      · rcases List.mem_cons.mp hu with rfl | hu
        · exact htd.trans hdc
        · exact hle u (List.mem_cons_of_mem _ hu)

private theorem foldlM_max_attained [ExactScaleAlg S] (p : Point S) {ts : List S} {a c : S} (ha : Valid a)
    (hts : ∀ t ∈ ts, Valid t) (h : ts.foldlM ScaleAlg.max a = .ok c) : ∃ t ∈ a :: ts, den p c = den p t := by
  induction ts generalizing a with
  | nil =>
    exact ⟨a, by simp, by rw [← Except.ok.inj h]⟩
  | cons t ts ih =>
    rw [List.foldlM_cons] at h
    cases hm : ScaleAlg.max a t with
    | error e => simp [hm, Bind.bind, Except.bind] at h
    | ok d =>
      rw [hm] at h
      have ht := hts t (by simp)
      obtain ⟨u, hu, hcu⟩ := ih (max_bound p ha ht hm).1 (fun u hu => hts u (List.mem_cons_of_mem _ hu)) h
      rcases List.mem_cons.mp hu with rfl | hu
      · rw [ExactScaleAlg.max_exact p ha ht hm] at hcu
        rcases max_choice (den p a) (den p t) with he | he
        · exact ⟨a, by simp, hcu.trans he⟩
        · exact ⟨t, by simp, hcu.trans he⟩
      · exact ⟨u, List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hu), hcu⟩

private theorem maxList_fold {ts : List S} {c : S} (h : ScaleAlg.maxList ts = .ok (some c)) :
    ∃ a as, ts = a :: as ∧ as.foldlM ScaleAlg.max a = .ok c := by
  cases ts with
  | nil => cases h
  | cons a as =>
    refine ⟨a, as, rfl, ?_⟩
    cases hf : as.foldlM ScaleAlg.max a with
    | error e => simp [ScaleAlg.maxList, hf, Functor.map, Except.map] at h
    | ok d => simpa [ScaleAlg.maxList, hf, Functor.map, Except.map] using h

/-- `maxList`'s result is at least every term. -/
theorem maxList_bound [LawfulScaleAlg S] (p : Point S) {ts : List S} {c : S} (hts : ∀ t ∈ ts, Valid t)
    (h : ScaleAlg.maxList ts = .ok (some c)) : Valid c ∧ ∀ t ∈ ts, den p t ≤ den p c := by
  obtain ⟨a, as, rfl, hf⟩ := maxList_fold h
  exact foldlM_max_bound p (hts a (by simp)) (fun t ht => hts t (List.mem_cons_of_mem _ ht)) hf

/-- On an exact algebra `maxList`'s result is the max: at least every term and attained by one. -/
theorem maxList_exact [ExactScaleAlg S] (p : Point S) {ts : List S} {c : S} (hts : ∀ t ∈ ts, Valid t)
    (h : ScaleAlg.maxList ts = .ok (some c)) :
    Valid c ∧ (∀ t ∈ ts, den p t ≤ den p c) ∧ ∃ t ∈ ts, den p c = den p t := by
  obtain ⟨hc, hle⟩ := maxList_bound p hts h
  obtain ⟨a, as, rfl, hf⟩ := maxList_fold h
  exact ⟨hc, hle,
    foldlM_max_attained p (hts a (by simp)) (fun t ht => hts t (List.mem_cons_of_mem _ ht)) hf⟩

end maxList

open Exp in
/-- `eval`'s operations on every ray of nonnegative rates; `max` / `min` are componentwise, so bounds only. -/
noncomputable instance : LawfulScaleAlg Exp where
  Point := { p : Finset String × (String → ℝ) // ∀ a, 0 ≤ p.2 a }
  Valid _ := True
  den p e := val p.1.1 p.1.2 e
  axes p := p.1.1
  rates p := p.1.2
  rates_nonneg p := p.2
  valid_ofExp _ := trivial
  den_ofExp _ _ := rfl
  valid_add _ _ := trivial
  valid_sub _ _ := trivial
  valid_smul _ _ _ := trivial
  den_add p _ _ _ _ := val_add p.1.1 p.1.2 _ _
  den_sub p _ _ _ _ := val_sub p.1.1 p.1.2 _ _
  den_smul p k _ _ := val_smul p.1.1 p.1.2 k _
  max_bound p a b c _ _ h := by
    cases h
    refine ⟨trivial, val_mono _ _ p.2 fun x => ?_, val_mono _ _ p.2 fun x => ?_⟩
    · rw [get_max]
      exact le_max_left _ _
    · rw [get_max]
      exact le_max_right _ _
  min_bound p a b c _ _ h := by
    cases h
    refine ⟨trivial, val_mono _ _ p.2 fun x => ?_, val_mono _ _ p.2 fun x => ?_⟩
    · rw [get_min]
      exact min_le_left _ _
    · rw [get_min]
      exact min_le_right _ _
  le_sound p a b _ _ h := val_mono _ _ p.2 ((le_true_iff a b).mp (Except.ok.inj h))
  pruneBelow_sound p a b _ _ h := by
    have hle : Exp.one.le (b.sub a) = true := (Bool.and_eq_true_iff.mp (Except.ok.inj h)).2
    refine val_mono _ _ p.2 fun x => ?_
    simpa [sub_nonneg] using (le_true_iff _ _).mp hle x
  saturate_bound p x cap c _ _ h := by
    cases h
    refine ⟨trivial, ?_⟩
    split
    · next hle => exact ⟨min_le_left _ _, val_mono _ _ p.2 ((le_true_iff x cap).mp hle)⟩
    · exact ⟨min_le_right _ _, le_rfl⟩

end TensorEngine.Rules
