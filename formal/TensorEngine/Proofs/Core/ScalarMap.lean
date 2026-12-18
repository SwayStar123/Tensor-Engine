/- Same DAG evaluator as the executable query, instantiated with the value and
   executed pullback factor (not the derivative through a stop). The coefficient
   ring can itself consist of truncated series; activation data are external. -/
import Mathlib.Tactic.Ring
import Mathlib.Data.List.Induction
import TensorEngine.Core.ScalarMap

namespace TensorEngine.Core.ScalarMap

variable {R : Type} [CommRing R]

abbrev Pair (R : Type) := R × R

def scale (c : R) (x : Pair R) : Pair R := (c * x.1, c * x.2)

structure Env (R : Type) where
  input : Nat → Pair R
  literal : ℚ → R
  act : Nat → R → Pair R

abbrev Other (R : Type) := Nat → Pair R → Pair R → Pair R
abbrev Sem (R : Type) := R → Other R → Pair R

def eval (env : Env R) : Algebra (Sem R) where
  input i _ _ := env.input i
  literal q _ _ := (env.literal q, 0)
  fac f _ := (f, 0)
  act i _ _ :=
    let a := env.act i (env.input i).1
    (a.1, a.2 * (env.input i).2)
  stop x f o := ((x f o).1, 0)
  add x y f o := x f o + y f o
  mul x y f o :=
    let a := x f o
    let b := y f o
    (a.1 * b.1, a.2 * b.1 + a.1 * b.2)
  other i x y f o := o i (x f o) (y f o)

structure Invariant {α} (a : Algebra α) (P : Facts → α → Prop) : Prop where
  input : ∀ i, P (analyze.input i) (a.input i)
  literal : ∀ q, P (analyze.literal q) (a.literal q)
  act : ∀ i, P (analyze.act i) (a.act i)
  fac : P analyze.fac a.fac
  stop : ∀ {x v}, P x v → P (analyze.stop x) (a.stop v)
  add : ∀ {x v y w}, P x v → P y w → P (analyze.add x y) (a.add v w)
  mul : ∀ {x v y w}, P x v → P y w → P (analyze.mul x y) (a.mul v w)
  other : ∀ i {x v y w}, P x v → P y w → P (analyze.other i x y) (a.other i v w)

theorem Invariant.last {α} {a : Algebra α} {P : Facts → α → Prop} (h : Invariant a P)
    (ops : List Op) {x : Facts} (hx : (runDAG analyze ops).back? = some x) :
    ∃ v, (runDAG a ops).back? = some v ∧ P x v := by
  let Related := fun (s : Array Facts) (t : Array α) =>
    s.size = t.size ∧ ∀ i : Nat, P (s[i]?.getD (analyze.literal 0)) (t[i]?.getD (a.literal 0))
  have one {s t} (r : Related s t) (op : Op) : P (step analyze s op) (step a t op) := by
    obtain ⟨sz, ih⟩ := r
    cases op with
    | input i => exact h.input i
    | literal q => exact h.literal q
    | fac => exact h.fac
    | act i => exact h.act i
    | stop i => exact h.stop (ih i)
    | neg i => exact h.mul (h.literal _) (ih i)
    | sq i => exact h.mul (ih i) (ih i)
    | add i j => exact h.add (ih i) (ih j)
    | sub i j => exact h.add (ih i) (h.mul (h.literal _) (ih j))
    | mul i j => exact h.mul (ih i) (ih j)
    | other args =>
      simp only [step, sz]
      induction args using List.reverseRecOn with
      | nil => exact h.other _ (h.literal _) (h.literal _)
      | append_singleton args i prev =>
        simp only [List.foldl_append, List.foldl_cons, List.foldl_nil]
        exact h.other _ prev (ih i)
  have tape : Related (runDAG analyze ops) (runDAG a ops) := by
    clear hx
    induction ops using List.reverseRecOn with
    | nil => exact ⟨rfl, fun _ => by simpa [runDAG] using h.literal 0⟩
    | append_singleton ops op prev =>
      have now := one prev op
      obtain ⟨sz, ih⟩ := prev
      simp only [runDAG, List.foldl_append, List.foldl_cons, List.foldl_nil] at *
      refine ⟨by simp [sz], fun i => ?_⟩
      simp only [Array.getElem?_push, sz]
      split
      · exact now
      · exact ih i
  obtain ⟨sz, ih⟩ := tape
  simp only [Array.back?, sz] at hx ⊢
  specialize ih ((runDAG a ops).size - 1)
  rw [hx] at ih
  have pos : 0 < (runDAG a ops).size := by
    obtain ⟨hl, _⟩ := Array.getElem?_eq_some_iff.mp hx
    omega
  rw [Array.getElem?_eq_getElem (by omega)] at ih ⊢
  exact ⟨_, rfl, ih⟩

/-- If the scalar test succeeds, changing all opaque operations cannot change either component.
    With the plain test we may also change the factor. This is independence, not a proof of
    the externally supplied activation Taylor data or of the Python series arithmetic. -/
theorem scalar_sound (ops : List Op) (env : Env R) (o p : Other R) (f g : R) (unit : Bool)
    (same : unit = true → f = g) {x : Facts} (hx : (runDAG analyze ops).back? = some x)
    (ok : scalar unit x = true) :
    ∃ v, (runDAG (eval env) ops).back? = some v ∧ v f o = v g p := by
  have inv : Invariant (eval env) (fun a v => scalar unit a = true → v f o = v g p) := by
    constructor <;> cases unit <;> simp [scalar, analyze, eval] <;> intros <;> simp_all
  obtain ⟨v, h, hv⟩ := inv.last ops hx
  exact ⟨v, h, hv ok⟩

/-- At degree one the output and pullback equal their unit-factor versions times f,
    without assuming f is invertible. No homogeneity law is needed for opaque operations. -/
theorem degree_sound (ops : List Op) (env : Env R) (o : Other R) (f : R) (n : Nat)
    {x : Facts} (hx : (runDAG analyze ops).back? = some x) (ok : x.degree = some n) :
    ∃ v, (runDAG (eval env) ops).back? = some v ∧ v f o = scale (f ^ n) (v 1 o) := by
  have inv : Invariant (eval env) (fun a v => ∀ k, a.degree = some k → v f o = scale (f ^ k) (v 1 o)) := by
    constructor
    · simp [analyze, eval, scale]
    · simp [analyze, eval, scale]
    · simp [analyze, eval, scale]
    · simp [analyze, eval, scale]
    · intro a v hv k hk
      simp [analyze, fixed] at hk
      obtain ⟨ha, rfl⟩ := hk
      simp [eval, hv 0 ha, scale]
    · intro a v b w hv hw k hk
      simp [analyze, fixed] at hk
      obtain ⟨⟨ha, hb⟩, rfl⟩ := hk
      simp [eval, hv 0 ha, hw 0 hb, scale]
      rfl
    · intro a v b w hv hw k hk
      simp only [analyze, beq_iff_eq] at hk
      split at hk
      · rename_i ha
        simp [eval, hv 0 ha, hw k hk, scale]
        constructor <;> ring
      · split at hk
        · rename_i hb
          simp [eval, hv k hk, hw 0 hb, scale]
          constructor <;> ring
        · contradiction
    · intro i a v b w hv hw k hk
      simp [analyze, fixed] at hk
      obtain ⟨⟨ha, hb⟩, rfl⟩ := hk
      simp [eval, hv 0 ha, hw 0 hb, scale]
  obtain ⟨v, h, hv⟩ := inv.last ops hx
  exact ⟨v, h, hv n ok⟩

def denotes (env : Env ℚ) (f : ℚ) (o : Other ℚ) (a : Facts) (v : Sem ℚ) : Prop :=
  match a.form with
  | .input i => v f o = env.input i
  | .literal q => v f o = (q, 0)
  | .fac => v f o = (f, 0)
  | .times i q => v f o = scale (q.getD f) (env.input i)
  | .other => True

/-- The selected input slot, coefficient and monomial returned to affine_lineage
    give the output and pullback for every value of the power, even an unsolved one. -/
theorem multiple_sound (ops : List Op) (env : Env ℚ) (lit : env.literal = id) (o : Other ℚ)
    (base power q : ℚ) (known usePower : Bool) (slot : Nat) {x : Facts}
    (hx : (runDAG analyze ops).back? = some x)
    (ok : multiple base known x = some (slot, q, usePower)) :
    (usePower = true → known = true) ∧ ∃ v, (runDAG (eval env) ops).back? = some v ∧
    v (base * power) o = scale (if usePower then q * power else q) (env.input slot) := by
  have inv : Invariant (eval env) (denotes env (base * power) o) := by
    constructor <;> try simp [denotes, analyze, eval, lit]
    intro a v b w hv hw
    cases ha : a.form <;> cases hb : b.form <;>
      simp_all [analyze, product, scale, mul_comm]
  obtain ⟨v, h, hv⟩ := inv.last ops hx
  unfold multiple at ok
  split at ok <;> (try split_ifs at ok) <;> simp_all [denotes]
  all_goals
    rw [← ok.2.1]
    simp

end TensorEngine.Core.ScalarMap
