/- A mask only removes pairs. For a finite score row, or a sink, a maximum
   supplies an exact unit exponential even if every other term underflows. -/
import Mathlib.Algebra.Order.BigOperators.Group.List
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import TensorEngine.Core.ScalarKeys

namespace TensorEngine.Core.Scalar

def sees (size : Nat → Nat) (chosen : Nat → Nat → Prop) (q k : Nat) : Guard → Prop
  | .causal => k ≤ q
  | .window n _ => k ≤ q ∧ q < k + size n
  | .blocks r => k < q / size r
  | .selected _ none => chosen q k
  | .selected _ (some r) => chosen q (k / size r)
  | .unknown => True

theorem row_witness {own : Bool} (g : Guard) (size : Nat → Nat) (chosen : Nat → Nat → Prop)
    (q keys : Nat) (pos : 0 < keys) (aligned : own → q < keys)
    (counts : ∀ n, g = .window n true → 0 < size n) (ok : g.nonempty own) :
    ∃ k < keys, sees size chosen q k g := by
  cases g with
  | causal => exact ⟨0, pos, Nat.zero_le _⟩
  | window n p =>
    obtain ⟨a,b⟩ := Bool.and_eq_true_iff.mp ok
    subst p
    have := counts n rfl
    exact ⟨q, aligned a, le_rfl, by omega⟩
  | _ => simp [Guard.nonempty] at ok

theorem window_cap (size : Nat → Nat) (chosen : Nat → Nat → Prop) (q k n : Nat)
    (p : Bool) (shown : sees size chosen q k (.window n p)) :
    q - k < size n ∧ q - (q - k) = k := by
  simp only [sees] at shown
  omega

/-- The measured exponential may underflow arbitrarily far, but stays
    nonnegative and is exactly one at zero. The shift is taken over finite logits. -/
theorem softmax_safe {masked empty sink : Bool} (xs : List ℝ)
    (visible : (sink ∨ ¬masked ∨ ¬empty) → xs ≠ [])
    (exp : ℝ → ℝ) (nn : ∀ t, 0 ≤ exp t) (unit : exp 0 = 1)
    (safe : (rowFact sink masked empty).safe) :
    ∃ m ∈ xs, (∀ x ∈ xs, x ≤ m) ∧ 0 < (xs.map (fun x => exp (x - m))).sum := by
  have ne := visible (by simpa [rowFact, rowSafe, or_assoc] using safe)
  let m := xs.max ne
  refine ⟨m, List.max_mem ne, ?_, ?_⟩
  · intro x hx
    exact List.le_max_of_mem hx
  have one : (1 : ℝ) ∈ xs.map (fun x => exp (x - m)) :=
    List.mem_map.mpr ⟨m, List.max_mem ne, by simp [unit]⟩
  have nonneg : ∀ t ∈ xs.map (fun x => exp (x - m)), 0 ≤ t := by
    intro t ht
    obtain ⟨x, _, rfl⟩ := List.mem_map.mp ht
    exact nn _
  generalize xs.map (fun x => exp (x - m)) = weights at one nonneg ⊢
  induction weights with
  | nil => simp at one
  | cons a rest ih =>
    have tail := fun x hx => nonneg x (List.mem_cons_of_mem a hx)
    rw [List.sum_cons]
    rcases List.mem_cons.mp one with rfl | l
    · exact add_pos_of_pos_of_nonneg zero_lt_one (List.sum_nonneg tail)
    · exact add_pos_of_nonneg_of_pos (nonneg a (by simp)) (ih l tail)

theorem released_sound {xs : List Held} (h : resolve xs = .released) :
    ∀ x ∈ xs, x.action = .released := by
  dsimp only [resolve] at h
  split at h
  · contradiction
  · split at h
    · rename_i eq
      intro x hx
      by_contra bad
      have mem : x ∈ xs.filter (fun t => t.action != .released) := List.mem_filter.mpr ⟨hx, by
        cases e : x.action <;> first | rfl | exact False.elim (bad e)⟩
      rw [eq] at mem
      contradiction
    · contradiction
    · contradiction

/-- If any surviving restriction might contain -infinity, an unresolved
    answer has to point to a masked input, not a zero-weight one. -/
def Representative (xs : List Held) (i : Nat) : Prop :=
  ∃ x ∈ xs, x.index = i ∧ (∀ y ∈ xs, y.masked → x.masked)

theorem representative {xs : List Held} {x} (hx : x ∈ xs) :
    Representative xs (((xs.find? (·.masked)).getD x).index) := by
  cases h : xs.find? (·.masked) with
  | none =>
    exact ⟨x, hx, rfl, fun y hy p => (List.find?_eq_none.mp h y hy p).elim⟩
  | some y =>
    exact ⟨y, List.mem_of_find?_eq_some h, rfl, fun _ _ _ => List.find?_some h⟩

def Resolves (xs : List Held) (answer : Result) : Prop :=
  let left := xs.filter (fun x => x.action != .released)
  match answer with
  | .released => ∀ x ∈ xs, x.action = .released
  | .pass i e => ∃ x, left = [x] ∧ x.index = i ∧
      ((x.action = .kept ∧ x.empty = e) ∨ (x.action = .narrowed ∧ e = true))
  | .lost i => Representative left i ∧ ∃ x ∈ left, x.action = .lost
  | .mixed i n => Representative left i ∧ left.length = n ∧ 2 ≤ n

theorem resolve_sound (xs : List Held) : Resolves xs (resolve xs) := by
  have release := @released_sound xs
  generalize eq : resolve xs = r
  cases r with
  | released => exact release eq
  | _ =>
    dsimp only [resolve] at eq
    dsimp only [Resolves]
    split at eq
    all_goals try contradiction
    all_goals try
      rename_i a ha
      obtain ⟨m, lost⟩ := List.mem_filter.mp (List.mem_of_head? ha)
      cases eq
      exact ⟨representative m, a, m, by cases e : a.action <;> simp [e] at lost <;> first | rfl | contradiction⟩
    all_goals
      rename_i no
      split at eq <;> try contradiction
    all_goals
      rename_i rest
      cases eq
      first
      | exact ⟨representative (by rw [rest]; simp), by simp [rest], by omega⟩
      | rw [rest] at no ⊢
        rename_i a
        refine ⟨a,rfl,rfl,?_⟩
        have m : a ∈ xs.filter (fun x => x.action != .released) := by rw [rest]; simp
        have live := (List.mem_filter.mp m).2
        cases e : a.action <;> simp [e] at live no ⊢ <;> try contradiction
        · intro wrong
          change false = true at wrong
          contradiction
        · exact Or.inr rfl

theorem diagonal_sound {g : Guard} {b : Bool} (h : g.diagonal = some b)
    (size : Nat → Nat) (chosen : Nat → Nat → Prop) (q : Nat)
    (counts : ∀ n, g = .window n true → 0 < size n) :
    sees size chosen q q g ↔ b = true := by
  cases g with
  | causal =>
    simp [Guard.diagonal] at h
    simp [sees, ← h]
  | window n pos =>
    cases pos
    · contradiction
    simp [Guard.diagonal] at h
    simp [sees, ← h, counts n rfl]
  | blocks n =>
    have := Nat.div_le_self q (size n)
    simp [Guard.diagonal] at h
    simp [sees, ← h, Nat.not_lt.mpr this]
  | _ => contradiction

/-- At the codec boundary every executed coordinate has the sign of a representative
    (minimum, maximum or nearest to zero). The derived scale ratio is strictly positive. -/
def Represents (xs : List Rat) (x : ℝ) : Prop :=
  ∃ q ∈ xs, (0 < q ↔ 0 < x) ∧ (q < 0 ↔ x < 0) ∧ (q = 0 ↔ x = 0)

structure Gain.Valid (g : Gain) (x : ℝ) : Prop where
  pos : g.pos → 0 < x
  neg : g.neg → x < 0
  nz : g.nz → x ≠ 0

theorem samples_sound {xs : List Rat} {x : ℝ} {a : Gain}
    (sample : Represents xs x) (h : Gain.ofSamples xs = some a) : a.Valid x := by
  obtain ⟨q,hq,p,n,z⟩ := sample
  unfold Gain.ofSamples at h
  split at h
  · contradiction
  cases h
  constructor <;> simp only [List.all_eq_true, decide_eq_true_eq, bne_iff_ne]
  · exact fun f => p.mp (f q hq)
  · exact fun f => n.mp (f q hq)
  · exact fun f e => f q hq (z.mpr e)

theorem Gain.Valid.compose {a b : Gain} {x y : ℝ} (h : a.Valid x) (k : b.Valid y) :
    (a.compose b).Valid (x * y) := by
  constructor <;> simp only [Gain.compose, Bool.or_eq_true, Bool.and_eq_true]
  · rintro (p | p)
    · exact mul_pos (h.pos p.1) (k.pos p.2)
    · exact mul_pos_of_neg_of_neg (h.neg p.1) (k.neg p.2)
  · rintro (p | p)
    · exact mul_neg_of_pos_of_neg (h.pos p.1) (k.neg p.2)
    · exact mul_neg_of_neg_of_pos (h.neg p.1) (k.pos p.2)
  · exact fun p => mul_ne_zero (h.nz p.1) (k.nz p.2)

theorem Gain.Valid.divisor {a : Gain} {x : ℝ} (h : a.Valid x) (ok : a.nz) :
    x ≠ 0 ∧ a.Valid x⁻¹ :=
  ⟨h.nz ok, fun p => inv_pos.mpr (h.pos p), fun p => inv_lt_zero.mpr (h.neg p),
    fun p => inv_ne_zero (h.nz p)⟩

/-- Extended-real boundary: -inf times a strictly positive finite number is
    -inf. A finite multiplier of unknown sign only preserves hidden zeros. -/
theorem gain_action_sound {a : Gain} {x : ℝ} (h : a.Valid x) :
    (a.action true = .kept → 0 < x) ∧
    (a.action false = .kept → ∀ t : ℝ, t * x = 0 ↔ t = 0) ∧
    (a.action false = .narrowed → ∀ t : ℝ, t = 0 → t * x = 0) := by
  refine ⟨?_, ?_, fun _ _ ht => by rw [ht, zero_mul]⟩
  · simpa [Gain.action] using h.pos
  · intro ok t
    have nz : a.nz := by simpa [Gain.action] using ok
    simp [h.nz nz]

theorem shift_action_sound {xs : List Rat} {x : ℝ} (sample : Represents xs x) :
    (shiftAction xs false = .kept → ∀ t : ℝ, t + x = t) ∧
    (shiftAction xs false = .released → 0 + x ≠ 0) := by
  obtain ⟨q,hq,_,_,z⟩ := sample
  have ne : xs.isEmpty = false := List.isEmpty_eq_false_iff.mpr (List.ne_nil_of_mem hq)
  simp only [shiftAction, ne, Bool.false_or, Bool.false_eq_true, ↓reduceIte]
  split
  · rename_i h
    have hx := z.mp (eq_of_beq (List.all_eq_true.mp h q hq))
    simp [hx]
  split
  · rename_i h
    have hx : x ≠ 0 := fun e => (bne_iff_ne.mp (List.all_eq_true.mp h q hq)) (z.mpr e)
    simp [hx]
  simp

/-- A witness in either summand survives if their signs agree. -/
theorem addition_sound {α : Type} (x y : α → ℝ) {ex ey px py nx ny : Bool}
    (positive : (px → ∀ k, 0 ≤ x k) ∧ (py → ∀ k, 0 ≤ y k))
    (negative : (nx → ∀ k, x k ≤ 0) ∧ (ny → ∀ k, y k ≤ 0))
    (witness : (ex = false → ∃ k, x k ≠ 0) ∧ (ey = false → ∃ k, y k ≠ 0))
    (h : unionEmpty true true [(ex,px,nx),(ey,py,ny)] = false) : ∃ k, x k + y k ≠ 0 := by
  simp [unionEmpty] at h
  have someKey : ∃ k, x k ≠ 0 ∨ y k ≠ 0 := by
    cases ex
    · obtain ⟨k,hk⟩ := witness.1 rfl
      exact ⟨k, Or.inl hk⟩
    obtain ⟨k,hk⟩ := witness.2 (h.1 rfl)
    exact ⟨k, Or.inr hk⟩
  obtain ⟨k,hk⟩ := someKey
  refine ⟨k, fun cancel => ?_⟩
  have both : x k = 0 ∧ y k = 0 := by
    by_cases ok : px = true ∧ py = true
    · have hx := positive.1 ok.1 k
      have hy := positive.2 ok.2 k
      constructor <;> linarith
    · obtain ⟨a,b⟩ := h.2 (by cases px <;> cases py <;> simp_all)
      have hx := negative.1 a k
      have hy := negative.2 b k
      constructor <;> linarith
  exact hk.elim (· both.1) (· both.2)

theorem unionEmpty_sound (parts : List (Bool × Bool × Bool)) :
    (unionEmpty true false parts = false → ∃ p ∈ parts, p.1 = false) ∧
    (unionEmpty false false parts = false → ∀ p ∈ parts, p.1 = false) := by
  simp [unionEmpty]

/-- The mask sentinel and its negative; zero times either is invalid. -/
inductive Score
  | finite (x : ℝ)
  | mask
  | plusInf
  | invalid

noncomputable def Score.scale (c : ℝ) : Score → Score
  | .finite x => .finite (x * c)
  | .mask => if 0 < c then .mask else if c < 0 then .plusInf else .invalid
  | .plusInf => if 0 < c then .plusInf else if c < 0 then .mask else .invalid
  | .invalid => .invalid

theorem masked_gain_sound {a : Gain} {c : ℝ} (h : a.Valid c)
    (ok : a.action true = .kept) (x : Score) :
    Score.scale c x = .mask ↔ x = .mask := by
  cases x <;> simp [Score.scale, (gain_action_sound h).1 ok]

theorem masked_product_sound {a b : Gain} {u v : ℝ} (hu : a.Valid u) (hv : b.Valid v)
    (ok : (a.compose b).action true = .kept) (x : Score) :
    Score.scale v (Score.scale u x) = .mask ↔ x = .mask := by
  have pos := (gain_action_sound (hu.compose hv)).1 ok
  rcases mul_pos_iff.mp pos with ⟨p,q⟩ | ⟨p,q⟩
  · cases x <;> simp [Score.scale, p, q]
  · cases x <;> simp [Score.scale, p, q, not_lt.mpr p.le, not_lt.mpr q.le]

theorem union_support {α : Type} (a b : α → ℝ) (k : α) (visible : a k + b k ≠ 0) :
    a k ≠ 0 ∨ b k ≠ 0 := by
  by_contra! h
  simp [h] at visible

end TensorEngine.Core.Scalar
