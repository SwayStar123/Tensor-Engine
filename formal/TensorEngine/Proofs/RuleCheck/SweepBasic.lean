/- Lemmas on growing and ordered values for the sweep's fixed point (`Sweep.lean`). -/
import TensorEngine.Proofs.RuleCheck.ChannelBridgeRule
import TensorEngine.Proofs.RuleCheck.Present
import TensorEngine.Rules.Sweep

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### the streams only grow -/

/-- A stream value at most another on every axis (`none`: no change yet, below everything). -/
def OLe : Option Exp → Option Exp → Prop
  | none, _ => True
  | some _, none => False
  | some x, some y => ∀ a, get x a ≤ get y a

theorem oLe_refl : ∀ a : Option Exp, OLe a a
  | none => trivial
  | some _ => fun _ => le_refl _

theorem oLe_trans : ∀ {a b c : Option Exp}, OLe a b → OLe b c → OLe a c
  | none, _, _, _, _ => trivial
  | some _, none, _, h, _ => h.elim
  | some _, some _, none, _, h => h.elim
  | some _, some _, some _, h1, h2 => fun x => le_trans (h1 x) (h2 x)

/-- A stream value at most another in both propagated channels. -/
def SLe (a b : StreamVal) : Prop := OLe a.1 b.1 ∧ OLe a.2 b.2

theorem sLe_refl (a : StreamVal) : SLe a a := ⟨oLe_refl a.1, oLe_refl a.2⟩

theorem sLe_trans {a b c : StreamVal} (h1 : SLe a b) (h2 : SLe b c) : SLe a c :=
  ⟨oLe_trans h1.1 h2.1, oLe_trans h1.2 h2.2⟩

/-- Every stream of U is in V with a value at least as large. -/
def Grows (U V : Streams) : Prop := ∀ k a, U.find k = some a → ∃ b, V.find k = some b ∧ SLe a b

theorem grows_refl (U : Streams) : Grows U U := fun _ a h => ⟨a, h, sLe_refl a⟩

theorem grows_trans {U V W : Streams} (h1 : Grows U V) (h2 : Grows V W) : Grows U W := by
  intro k a ha
  obtain ⟨b, hb, hab⟩ := h1 k a ha
  obtain ⟨c, hc, hbc⟩ := h2 k b hb
  exact ⟨c, hc, sLe_trans hab hbc⟩

theorem find_map_set (k k' : String) (v : StreamVal) : ∀ U : Streams,
    Streams.find (U.map fun kv => if kv.1 == k then (k, v) else kv) k' =
      if k' = k then (if U.any (·.1 == k) then some v else none) else U.find k' := by
  intro U
  induction U with
  | nil => simp [Streams.find]
  | cons kv U ih =>
    obtain ⟨a, b⟩ := kv
    simp only [Streams.find] at ih ⊢
    by_cases h1 : a = k <;> by_cases h2 : k' = k
    · subst h1; subst h2; simp
    · subst h1
      have h3 : (a == k') = false := by simpa using fun h => h2 h.symm
      simp [h3, h2] at ih ⊢
      exact ih
    · subst h2
      simp [h1] at ih ⊢
      have e : (a == k' || U.any fun x => x.fst == k') = (U.any fun x => x.fst == k') := by
        cases h : (a == k') <;> simp_all
      simp only [e]; exact ih
    · cases h3 : (a == k') with
      | true => simp [h3, h1]; intro h; exact absurd h h2
      | false => simp [h3, h1, h2] at ih ⊢; exact ih

theorem find_set (U : Streams) (k k' : String) (v : StreamVal) :
    (U.set k v).find k' = if k' = k then some v else U.find k' := by
  unfold Streams.set
  split
  · rename_i hany
    rw [find_map_set]
    by_cases h : k' = k <;> simp [h, hany]
  · rename_i hany
    simp only [Bool.not_eq_true, List.any_eq_false, beq_iff_eq] at hany
    by_cases h : k' = k
    · subst h
      have : U.find? (·.1 == k') = none := List.find?_eq_none.mpr fun kv hkv => by simpa using hany kv hkv
      simp [Streams.find, List.find?_append, this]
    · simp [Streams.find, List.find?_append, h]
      cases U.find? (·.1 == k') <;> simp [Ne.symm h]

theorem le_maxList_some {ts : List Exp} {t : Exp} (ht : t ∈ ts) :
    ∃ m, maxList ts = some m ∧ ∀ x, get t x ≤ get m x := by
  obtain ⟨m, hm⟩ := maxList_some (ts := ts) (List.ne_nil_of_mem ht)
  exact ⟨m, hm, le_maxList hm t ht⟩

/-- The stream's new value (`streamUpdate`) is above every op term in its candidates and its value so far. -/
theorem streamUpdate_prop_ge {tS tL tP tG : List Exp} {prev cur : Option StreamVal} {t : Exp} (ht : t ∈ tP) :
    ∃ m, (streamUpdate tS tL tP tG prev cur).1 = some m ∧ ∀ x, get t x ≤ get m x :=
  le_maxList_some (by simp [ht])

theorem streamUpdate_grown_ge {tS tL tP tG : List Exp} {prev cur : Option StreamVal} {t : Exp}
    (ht : t ∈ tG ++ tS ++ tL) :
    ∃ m, (streamUpdate tS tL tP tG prev cur).2 = some m ∧ ∀ x, get t x ≤ get m x :=
  le_maxList_some (by simp only [List.mem_append] at ht ⊢; tauto)

theorem streamUpdate_ge_cur (tS tL tP tG : List Exp) (prev : Option StreamVal) (a : StreamVal) :
    SLe a (streamUpdate tS tL tP tG prev (some a)) := by
  constructor
  · cases h : a.1 with
    | none => trivial
    | some c =>
      obtain ⟨m, hm, hle⟩ := le_maxList_some (t := c)
        (ts := tP ++ (prev.bind (·.1)).toList ++ ((some a).bind (·.1)).toList) (by simp [h])
      simp only [streamUpdate, OLe]
      rw [hm]
      exact hle
  · cases h : a.2 with
    | none => trivial
    | some c =>
      obtain ⟨m, hm, hle⟩ := le_maxList_some (t := c)
        (ts := tG ++ tS ++ tL ++ (prev.bind (·.2)).toList ++ ((some a).bind (·.2)).toList) (by simp [h])
      simp only [streamUpdate, OLe]
      rw [hm]
      exact hle

/-! ### soundness at the fixed point -/

/-- A value at least every term of a sound term list is sound (none only if there are no terms). -/
theorem optScale_of_dominated (hr : ∀ a, 0 ≤ r a) {q : ℝ → ℝ} {ts : List Exp} (hsum : UpperSum A r q ts)
    (nq : Nonneg q) (o : Option Exp) (hdom : ∀ t ∈ ts, OLe (some t) o) : OptScale A r q o := by
  cases o with
  | none =>
    have hnil : ts = [] := by
      cases ts with
      | nil => rfl
      | cons t ts => exact (hdom t List.mem_cons_self).elim
    subst hnil
    obtain ⟨C, hC⟩ := hsum
    intro N hN
    have := hC N hN
    simp only [List.map_nil, List.sum_nil, mul_zero] at this
    exact le_antisymm this (nq N hN)
  | some m => exact upper_of_upperSum_le hr hsum hdom

/-- What a stream op's output needs: its own change per channel (`qv`, from its per-op delta theorem, `DeltaHyp`),
    and the stream's real change, carried in the propagated channels (none in shared / local): its init-map part (prop)
    at most a constant times its own prop change, its grown-map part (prop_grown) at most a constant times its
    prop_grown, shared and local changes (the candidates `streamUpdate` maxes into each). -/
def StreamHyp (A : Finset String) (r : String → ℝ) (o : GOp) (qIn : List ChangeQ) (qOut : ChangeQ) : Prop :=
  ∃ (qv : ChangeQ) (K : ℝ), DeltaHyp A r o.op o.p o.ctx qIn qv ∧
    Nonneg qv.2.1 ∧ Nonneg qv.2.2.1 ∧ Nonneg qv.2.2.2.1 ∧ Nonneg qv.2.2.2.2 ∧ Nonneg qOut.2.2.2.1 ∧
    Nonneg qOut.2.2.2.2 ∧ (∀ N : ℝ, 1 ≤ N → qOut.2.1 N = 0 ∧ qOut.2.2.1 N = 0) ∧
    (∀ N : ℝ, 1 ≤ N → qOut.2.2.2.1 N ≤ K * qv.2.2.2.1 N) ∧
    ∀ N : ℝ, 1 ≤ N → qOut.2.2.2.2 N ≤ K * (qv.2.2.2.2 N + qv.2.1 N + qv.2.2.1 N)

end TensorEngine.Rules
