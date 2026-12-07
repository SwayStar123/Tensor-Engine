/- Soundness of the verified core's mean-zero certificate (`Core/MeanZero.lean`).

   The model. An environment gives every key a value in a real vector space (`Env`); `flip θ` negates the keys of `θ`
   jointly (empty: nothing). A semantics gives each op node a function of its inputs' values (`Sem.fn`, `none` where
   undefined) and each `top` leaf an arbitrary function of the whole environment (`Sem.topv`); `eval` evaluates a
   node. `Holds` states
   the declared facts of each op's function: negating its input at one `odd` position alone, or at every position of a
   `joint` set, negates its value (`none` staying `none`); a `total` op is defined at every input.

   The theorems: `holdsAt_sound` (the target is defined everywhere and negated by the flip, every conditioning node
   unchanged), `certify_zero` (the target is zero at every environment) and `certify_integral`: where a
   measure-preserving involution of the probability space acts on the environment as the joint flip of the certified
   key set (independent sign-symmetric draws, say), the target's integral against any function the involution leaves
   unchanged is zero (`certify_integral_given`: any function of the conditioning nodes' values): where the target is
   integrable, its mean given them is zero (a non-integrable target's integral is zero by convention, so nothing is
   said of it). The law is the one at init (a zero leaf is a zero-initialised parameter). Not covered: the encoding
   (`tensor_engine/write_parity.py`: which ops become which nodes, the earlier layers' state as one opaque node), the
   primitives' declared facts (checked numerically, `tests/test_measurable.py`) and the text protocol. -/
import Mathlib
import TensorEngine.Core.MeanZero

namespace TensorEngine.Core.MeanZero

open MeasureTheory

section Algebra

variable {V : Type*} [AddCommGroup V] [Module ℝ V]

abbrev Env (V : Type*) := String → V

def flip (θ : List String) (e : Env V) : Env V := fun k => if θ.contains k then -e k else e k

structure Sem (V : Type*) where
  fn : Nat → List V → Option V
  topv : Nat → Env V → V

/-- The inputs' values where every one is defined. -/
def allSome : List (Option V) → Option (List V)
  | [] => some []
  | none :: _ => none
  | some x :: os => (allSome os).map (x :: ·)

/-- A node's value, the earlier nodes' given (`vs`; its index is their count). -/
def nodeVal (s : Sem V) (e : Env V) (vs : List (Option V)) : Node → Option V
  | .key k => some (e k)
  | .zero => some 0
  | .top => some (s.topv vs.length e)
  | .op ins _ _ _ => (allSome (ins.map fun j => vs.getD j none)).bind (s.fn vs.length)

def evalAll (s : Sem V) (e : Env V) (g : List Node) : List (Option V) :=
  g.foldl (fun vs n => vs ++ [nodeVal s e vs n]) []

def eval (s : Sem V) (e : Env V) (g : List Node) (t : Nat) : Option V := (evalAll s e g).getD t none

/-- Negate the entries at the positions `P` holds at. -/
def negBy (P : Nat → Bool) : List V → List V
  | [] => []
  | x :: xs => (if P 0 then -x else x) :: negBy (fun i => P (i + 1)) xs

/-- Each op's declared facts hold of its function. -/
def Holds (s : Sem V) (g : List Node) : Prop :=
  ∀ i ins odd joint total, g[i]? = some (Node.op ins odd joint total) → ∀ xs : List V, xs.length = ins.length →
    (∀ k ∈ odd, s.fn i (negBy (· == k) xs) = (s.fn i xs).map (-·)) ∧
    (∀ J ∈ joint, s.fn i (negBy (J.contains ·) xs) = (s.fn i xs).map (-·)) ∧
    (total = true → (s.fn i xs).isSome)

/-- What a parity says of a node's value as a function of the environment. -/
def Means (θ : List String) : Par → (Env V → Option V) → Prop
  | .zero, v => (∀ e, v (flip θ e) = v e) ∧ ∀ e x, v e = some x → x = 0
  | .even, v => ∀ e, v (flip θ e) = v e
  | .odd, v => ∀ e, v (flip θ e) = (v e).map (-·)
  | .top, _ => True

/-! ### Lists -/

theorem getD_snoc_lt {α : Type*} (l : List α) (x d : α) {i : Nat} (h : i < l.length) :
    (l ++ [x]).getD i d = l.getD i d := by
  induction l generalizing i with
  | nil => simp at h
  | cons a l ih =>
    cases i with
    | zero => simp
    | succ i => simpa using ih (by simpa using h)

theorem getD_snoc_eq {α : Type*} (l : List α) (x d : α) : (l ++ [x]).getD l.length d = x := by
  induction l with
  | nil => simp
  | cons a l ih => simpa using ih

theorem getD_of_le {α : Type*} (l : List α) (d : α) {i : Nat} (h : l.length ≤ i) : l.getD i d = d := by
  induction l generalizing i with
  | nil => simp
  | cons a l ih =>
    cases i with
    | zero => simp at h
    | succ i => simpa using ih (by simpa using h)

theorem length_negBy (P : Nat → Bool) (xs : List V) : (negBy P xs).length = xs.length := by
  induction xs generalizing P with
  | nil => rfl
  | cons x xs ih => simp [negBy, ih]

theorem negBy_of_false (P : Nat → Bool) (xs : List V) (h : ∀ i, P i = false) : negBy P xs = xs := by
  induction xs generalizing P with
  | nil => rfl
  | cons x xs ih => simp [negBy, h 0, ih _ (fun i => h (i + 1))]

theorem negBy_congr (P Q : Nat → Bool) (xs : List V) (h : ∀ i, P i ≠ Q i → xs.getD i 0 = 0) :
    negBy P xs = negBy Q xs := by
  induction xs generalizing P Q with
  | nil => rfl
  | cons x xs ih =>
    have hx : P 0 ≠ Q 0 → x = 0 := fun hne => by simpa using h 0 hne
    have hhead : (if P 0 = true then -x else x) = if Q 0 = true then -x else x := by
      by_cases hpq : P 0 = Q 0
      · rw [hpq]
      · rw [hx hpq]
        simp
    simp only [negBy, hhead,
      ih (fun i => P (i + 1)) (fun i => Q (i + 1)) (fun i hne => by simpa using h (i + 1) hne)]

theorem negBy_comp (P Q : Nat → Bool) (xs : List V) :
    negBy P (negBy Q xs) = negBy (fun i => P i != Q i) xs := by
  induction xs generalizing P Q with
  | nil => rfl
  | cons x xs ih =>
    simp only [negBy, ih]
    congr 1
    rcases Bool.eq_false_or_eq_true (P 0) with hp | hp <;>
      rcases Bool.eq_false_or_eq_true (Q 0) with hq | hq <;> simp [hp, hq]

theorem allSome_length : ∀ (os : List (Option V)) (xs : List V), allSome os = some xs → xs.length = os.length
  | [], xs, h => by simp [allSome] at h; simp [← h]
  | none :: _, _, h => by simp [allSome] at h
  | some x :: os, xs, h => by
    simp only [allSome, Option.map_eq_some_iff] at h
    obtain ⟨ys, hys, rfl⟩ := h
    simp [allSome_length os ys hys]


theorem allSome_isSome : ∀ os : List (Option V), (∀ o ∈ os, o.isSome = true) → (allSome os).isSome = true
  | [], _ => rfl
  | none :: _, h => by simp at h
  | some x :: os, h => by
    simp only [allSome, Option.isSome_map]
    exact allSome_isSome os (fun o ho => h o (by simp [ho]))

/-- A defined list's entries are its inputs' values. -/
theorem allSome_get : ∀ (os : List (Option V)) (xs : List V), allSome os = some xs →
    ∀ i : Nat, os[i]? = (xs[i]?).map some
  | [], xs, h, i => by
    have hx : xs = [] := by simpa [allSome] using h.symm
    subst hx
    simp
  | none :: _, _, h, _ => by simp [allSome] at h
  | some y :: os, xs, h, i => by
    simp only [allSome, Option.map_eq_some_iff] at h
    obtain ⟨ys, hys, rfl⟩ := h
    cases i with
    | zero => simp
    | succ i => simpa using allSome_get os ys hys i

/-! ### One op -/

/-- Inputs whose parities are known: their values under the flip are the values with the odd ones negated. -/
theorem allSome_flip (θ : List String) (P : Nat → Par) (u : Env V → Nat → Option V)
    (hu : ∀ j, Means θ (P j) (fun e => u e j)) (e : Env V) :
    ∀ ins : List Nat, (∀ j ∈ ins, P j ≠ .top) →
      allSome (ins.map (u (flip θ e))) =
        (allSome (ins.map (u e))).map (negBy fun i => (ins.map P)[i]? == some .odd)
  | [], _ => by simp [allSome, negBy]
  | j :: ins, h => by
    have ih := allSome_flip θ P u hu e ins (fun j' hj' => h j' (by simp [hj']))
    have hj : P j ≠ .top := h j (by simp)
    have hstep : u (flip θ e) j = if P j = .odd then (u e j).map (-·) else u e j := by
      have hm := hu j
      cases hP : P j with
      | zero =>
        simp only [hP, Means] at hm
        simpa using hm.1 e
      | even =>
        simp only [hP, Means] at hm
        simpa using hm e
      | odd =>
        simp only [hP, Means] at hm
        simpa using hm e
      | top => exact absurd hP hj
    simp only [List.map_cons]
    rw [hstep]
    cases hx : u e j with
    | none => by_cases ho : P j = .odd <;> simp [ho, allSome]
    | some x =>
      by_cases ho : P j = .odd
      · simp [ho, allSome, ih, Option.map_map, negBy, Function.comp_def]
      · simp [ho, allSome, ih, Option.map_map, negBy, Function.comp_def]

/-- Odd in each slot of `O` alone: negating all of `O` multiplies by `(-1) ^ |O|`. -/
theorem fn_negBy_odd (fn : List V → Option V) (n : Nat) (odd : List Nat)
    (h : ∀ xs : List V, xs.length = n → ∀ k ∈ odd, fn (negBy (· == k) xs) = (fn xs).map (-·)) :
    ∀ O : List Nat, O.Nodup → (∀ k ∈ O, k ∈ odd) → ∀ xs : List V, xs.length = n →
      fn (negBy (O.contains ·) xs) = (fn xs).map (fun v => ((-1 : ℝ) ^ O.length) • v)
  | [], _, _, xs, _ => by
    rw [negBy_of_false _ xs (fun i => by simp)]
    cases fn xs <;> simp
  | k :: O, hnd, hsub, xs, hxs => by
    have hk : k ∉ O := (List.nodup_cons.mp hnd).1
    have hsplit : negBy ((k :: O).contains ·) xs = negBy (· == k) (negBy (O.contains ·) xs) := by
      rw [negBy_comp]
      congr 1
      funext i
      by_cases hi : i = k
      · subst hi
        simp [hk]
      · have hik : (i == k) = false := by simpa using hi
        simp [hik, hi]
    rw [hsplit, h _ (by rw [length_negBy, hxs]) k (hsub k (by simp)),
      fn_negBy_odd fn n odd h O (List.nodup_cons.mp hnd).2 (fun k' hk' => hsub k' (by simp [hk'])) xs hxs]
    cases fn xs <;> simp [pow_succ]

theorem eq_zero_of_eq_neg {x : V} (h : x = -x) : x = 0 := by
  have h2 : (2 : ℝ) • x = 0 := by
    rw [two_smul]
    nth_rewrite 2 [h]
    exact add_neg_cancel x
  exact (smul_eq_zero.mp h2).resolve_left two_ne_zero

theorem baseOf_ne_zero (O Z odd : List Nat) (joint : List (List Nat)) : baseOf O Z odd joint ≠ .zero := by
  unfold baseOf
  split_ifs <;> simp

/-- `baseOf`'s parity, on values whose zero inputs (`Z`) are zero: negating the odd inputs (`O`) leaves the value
    unchanged or negates it. -/
theorem baseOf_sound (fn : List V → Option V) (n : Nat) (O Z odd : List Nat) (joint : List (List Nat))
    (hO : O.Nodup)
    (hodd : ∀ xs : List V, xs.length = n → ∀ k ∈ odd, fn (negBy (· == k) xs) = (fn xs).map (-·))
    (hjoint : ∀ xs : List V, xs.length = n → ∀ J ∈ joint, fn (negBy (J.contains ·) xs) = (fn xs).map (-·))
    (xs : List V) (hxs : xs.length = n) (hz : ∀ i, Z.contains i = true → xs.getD i 0 = 0) :
    (baseOf O Z odd joint = .even → fn (negBy (O.contains ·) xs) = fn xs) ∧
    (baseOf O Z odd joint = .odd → fn (negBy (O.contains ·) xs) = (fn xs).map (-·)) := by
  unfold baseOf
  split_ifs with h1 h2 h3 h4
  · have hnil : O = [] := List.isEmpty_iff.mp h1
    subst hnil
    exact ⟨fun _ => by rw [negBy_of_false _ xs (fun i => by simp)], fun h => by simp at h⟩
  · have hsub : ∀ k ∈ O, k ∈ odd := fun k hk => by simpa using List.all_eq_true.mp h2 k hk
    have hpow : ((-1 : ℝ) ^ O.length) = -1 := Odd.neg_one_pow (Nat.odd_iff.mpr (by simpa using h3))
    refine ⟨fun h => by simp at h, fun _ => ?_⟩
    rw [fn_negBy_odd fn n odd hodd O hO hsub xs hxs, hpow]
    cases fn xs <;> simp
  · have hsub : ∀ k ∈ O, k ∈ odd := fun k hk => by simpa using List.all_eq_true.mp h2 k hk
    have hpow : ((-1 : ℝ) ^ O.length) = 1 := Even.neg_one_pow (Nat.even_iff.mpr (by simpa using h3))
    refine ⟨fun _ => ?_, fun h => by simp at h⟩
    rw [fn_negBy_odd fn n odd hodd O hO hsub xs hxs, hpow]
    cases fn xs <;> simp
  · obtain ⟨J, hJ, hcov⟩ := List.any_eq_true.mp h4
    simp only [Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true] at hcov
    obtain ⟨hOJ, hJOZ⟩ := hcov
    have hsame : negBy (O.contains ·) xs = negBy (J.contains ·) xs := by
      apply negBy_congr
      intro i hne
      by_cases hOi : O.contains i = true
      · exact absurd (by rw [hOi, hOJ i (by simpa using hOi)]) hne
      · have hJi : J.contains i = true := by
          cases hc : J.contains i
          · simp only [hc] at hne
            exact absurd (by simpa using hne) hOi
          · rfl
        rcases hJOZ i (by simpa using hJi) with h | h
        · exact absurd h hOi
        · exact hz i h
    exact ⟨fun h => by simp at h, fun _ => by rw [hsame, hjoint xs hxs J hJ]⟩
  · exact ⟨fun h => by simp at h, fun h => by simp at h⟩

theorem oddAt_contains (ps : List Par) (i : Nat) : (oddAt ps).contains i = (ps[i]? == some .odd) := by
  rw [Bool.eq_iff_iff]
  by_cases hi : i < ps.length
  · simp [oddAt, hi]
  · simp [oddAt, hi, List.getElem?_eq_none_iff.mpr (Nat.le_of_not_lt hi)]

theorem zeroAt_contains (ps : List Par) (i : Nat) : (zeroAt ps).contains i = (ps[i]? == some .zero) := by
  rw [Bool.eq_iff_iff]
  by_cases hi : i < ps.length
  · simp [zeroAt, hi]
  · simp [zeroAt, hi, List.getElem?_eq_none_iff.mpr (Nat.le_of_not_lt hi)]

/-- `opPar`'s reading of an op: its value's parity from its inputs' (`P`, of values `u`) and its declared facts. -/
theorem op_means (θ : List String) (fn : List V → Option V) (ins odd : List Nat) (joint : List (List Nat))
    (P : Nat → Par) (u : Env V → Nat → Option V) (hu : ∀ j, Means θ (P j) (fun e => u e j))
    (hodd : ∀ xs : List V, xs.length = ins.length → ∀ k ∈ odd, fn (negBy (· == k) xs) = (fn xs).map (-·))
    (hjoint : ∀ xs : List V, xs.length = ins.length → ∀ J ∈ joint,
      fn (negBy (J.contains ·) xs) = (fn xs).map (-·)) :
    Means θ (opPar (ins.map P) odd joint) (fun e => (allSome (ins.map (u e))).bind fn) := by
  by_cases htop : (ins.map P).contains .top = true
  · rw [opPar, if_pos htop]
    simp [Means]
  have hnotop : ∀ j ∈ ins, P j ≠ .top := by
    intro j hj hP
    apply htop
    simpa using ⟨j, hj, hP⟩
  -- an input read as zero has value zero
  have hzero : ∀ e xs, allSome (ins.map (u e)) = some xs →
      ∀ i, (zeroAt (ins.map P)).contains i = true → xs.getD i 0 = 0 := by
    intro e xs hxs i hi
    rw [zeroAt_contains, beq_iff_eq, List.getElem?_map] at hi
    obtain ⟨j, hj, hPj⟩ := Option.map_eq_some_iff.mp hi
    have hm := hu j
    rw [hPj] at hm
    simp only [Means] at hm
    have hget := allSome_get _ xs hxs i
    rw [List.getElem?_map, hj, Option.map_some] at hget
    rw [List.getD_eq_getElem?_getD]
    cases hx : xs[i]? with
    | none => rfl
    | some x =>
      rw [hx, Option.map_some, Option.some.injEq] at hget
      exact hm.2 e x hget
  have hlen : ∀ e xs, allSome (ins.map (u e)) = some xs → xs.length = ins.length := by
    intro e xs hxs
    simpa using allSome_length _ xs hxs
  -- the value under the flip: the inputs' values with the odd ones negated
  have hflip : ∀ e, (allSome (ins.map (u (flip θ e)))).bind fn =
      (allSome (ins.map (u e))).bind (fun xs => fn (negBy ((oddAt (ins.map P)).contains ·) xs)) := by
    intro e
    rw [allSome_flip θ P u hu e ins hnotop]
    cases allSome (ins.map (u e)) with
    | none => rfl
    | some xs =>
      simp only [Option.map_some, Option.bind_some]
      congr 1
      exact negBy_congr _ _ xs (fun i hne => absurd (oddAt_contains _ i).symm hne)
  have hsound := fun e xs (hxs : allSome (ins.map (u e)) = some xs) =>
    baseOf_sound fn ins.length (oddAt (ins.map P)) (zeroAt (ins.map P)) odd joint
      (List.Nodup.filter _ List.nodup_range) hodd hjoint xs (hlen e xs hxs) (hzero e xs hxs)
  rw [opPar, if_neg htop]
  have hne := baseOf_ne_zero (oddAt (ins.map P)) (zeroAt (ins.map P)) odd joint
  generalize baseOf (oddAt (ins.map P)) (zeroAt (ins.map P)) odd joint = b at hsound hne ⊢
  unfold refine
  by_cases hz : (b != .top && ((zeroAt (ins.map P)).any odd.contains
      || joint.any fun J => !J.isEmpty && J.all (zeroAt (ins.map P)).contains)) = true
  · rw [if_pos hz]
    simp only [Bool.and_eq_true, bne_iff_ne, ne_eq] at hz
    obtain ⟨hbt, hzs⟩ := hz
    -- negating only zero inputs negates the value: a fact whose positions hold zero inputs
    have hfact : ∃ Q : Nat → Bool, (∀ i, Q i = true → (zeroAt (ins.map P)).contains i = true) ∧
        ∀ xs : List V, xs.length = ins.length → fn (negBy Q xs) = (fn xs).map (-·) := by
      simp only [Bool.or_eq_true, List.any_eq_true] at hzs
      rcases hzs with ⟨k, hkZ, hkodd⟩ | ⟨J, hJ, hJZ⟩
      · refine ⟨(· == k), fun i hi => ?_, fun xs hxs => hodd xs hxs k (by simpa using hkodd)⟩
        have hik : i = k := by simpa using hi
        rw [hik]
        simpa using hkZ
      · refine ⟨(J.contains ·), fun i hi => ?_, fun xs hxs => hjoint xs hxs J hJ⟩
        exact (List.all_eq_true.mp ((Bool.and_eq_true _ _).mp hJZ).2) i (by simpa using hi)
    obtain ⟨Q, hQZ, hQ⟩ := hfact
    -- every value is its own negative, so zero
    have hvz : ∀ e xs, allSome (ins.map (u e)) = some xs → ∀ x, fn xs = some x → x = 0 := by
      intro e xs hxs x hx
      have hk0 : negBy Q xs = xs := by
        rw [negBy_congr Q (fun _ => false) xs (fun i hne => by
          have hi : Q i = true := by simpa using hne
          exact hzero e xs hxs i (hQZ i hi))]
        exact negBy_of_false _ xs (fun _ => rfl)
      have h := hQ xs (hlen e xs hxs)
      rw [hk0, hx] at h
      exact eq_zero_of_eq_neg (Option.some.inj h)
    refine ⟨fun e => ?_, fun e x hx => ?_⟩
    · beta_reduce
      rw [hflip]
      cases hxs : allSome (ins.map (u e)) with
      | none => rfl
      | some xs =>
        simp only [Option.bind_some]
        cases b with
        | top => exact absurd rfl hbt
        | zero => exact absurd rfl hne
        | even => exact (hsound e xs hxs).1 rfl
        | odd =>
          rw [(hsound e xs hxs).2 rfl]
          cases hf : fn xs with
          | none => rfl
          | some y => simp [hvz e xs hxs y hf]
    · cases hxs : allSome (ins.map (u e)) with
      | none => simp [hxs] at hx
      | some xs =>
        simp only [hxs, Option.bind_some] at hx
        exact hvz e xs hxs x hx
  · rw [if_neg hz]
    cases b with
    | top => trivial
    | zero => exact absurd rfl hne
    | even =>
      intro e
      beta_reduce
      rw [hflip]
      cases hxs : allSome (ins.map (u e)) with
      | none => rfl
      | some xs => exact (hsound e xs hxs).1 rfl
    | odd =>
      intro e
      beta_reduce
      rw [hflip]
      cases hxs : allSome (ins.map (u e)) with
      | none => rfl
      | some xs => exact (hsound e xs hxs).2 rfl

/-! ### The graph -/

theorem parities_append (θ : List String) (g : List Node) (n : Node) :
    parities θ (g ++ [n]) = parities θ g ++ [nodePar θ (parities θ g) n] := by
  simp [parities, List.foldl_append]

theorem totals_append (g : List Node) (n : Node) : totals (g ++ [n]) = totals g ++ [totalOf (totals g) n] := by
  simp [totals, List.foldl_append]

theorem evalAll_append (s : Sem V) (e : Env V) (g : List Node) (n : Node) :
    evalAll s e (g ++ [n]) = evalAll s e g ++ [nodeVal s e (evalAll s e g) n] := by
  simp [evalAll, List.foldl_append]

theorem length_parities (θ : List String) (g : List Node) : (parities θ g).length = g.length := by
  induction g using List.reverseRecOn with
  | nil => rfl
  | append_singleton g n ih => simp [parities_append, ih]

theorem length_totals (g : List Node) : (totals g).length = g.length := by
  induction g using List.reverseRecOn with
  | nil => rfl
  | append_singleton g n ih => simp [totals_append, ih]

theorem length_evalAll (s : Sem V) (e : Env V) (g : List Node) : (evalAll s e g).length = g.length := by
  induction g using List.reverseRecOn with
  | nil => rfl
  | append_singleton g n ih => simp [evalAll_append, ih]

/-- Every node's parity says what holds of its value, and a node `totals` marks is defined everywhere. -/
def Inv (θ : List String) (s : Sem V) (g : List Node) : Prop :=
  ∀ i, Means θ ((parities θ g).getD i .top) (fun e => (evalAll s e g).getD i none) ∧
    ((totals g).getD i false = true → ∀ e, ((evalAll s e g).getD i none).isSome = true)

/-- The next node's reading, the earlier nodes' given. -/
theorem inv_node (θ : List String) (s : Sem V) (g : List Node) (n : Node) (hinv : Inv θ s g)
    (hn : ∀ ins odd joint total, n = .op ins odd joint total → ∀ xs : List V, xs.length = ins.length →
      (∀ k ∈ odd, s.fn g.length (negBy (· == k) xs) = (s.fn g.length xs).map (-·)) ∧
      (∀ J ∈ joint, s.fn g.length (negBy (J.contains ·) xs) = (s.fn g.length xs).map (-·)) ∧
      (total = true → (s.fn g.length xs).isSome)) :
    Means θ (nodePar θ (parities θ g) n) (fun e => nodeVal s e (evalAll s e g) n) ∧
      (totalOf (totals g) n = true → ∀ e, (nodeVal s e (evalAll s e g) n).isSome = true) := by
  have hlen : ∀ e, (evalAll s e g).length = g.length := fun e => length_evalAll s e g
  cases n with
  | key k =>
    refine ⟨?_, fun _ e => rfl⟩
    by_cases hk : θ.contains k = true
    · simp only [nodePar, hk, ite_true, Means, nodeVal]
      intro e
      simp only [flip, hk, ite_true, Option.map_some]
    · simp only [nodePar, hk, Means, nodeVal]
      intro e
      simp only [flip, hk]
      rfl
  | zero =>
    refine ⟨⟨fun e => rfl, fun e x hx => ?_⟩, fun _ e => rfl⟩
    simp only [nodeVal, Option.some.injEq] at hx
    exact hx.symm
  | top => exact ⟨trivial, fun _ e => rfl⟩
  | op ins odd joint total =>
    have hfacts := hn ins odd joint total rfl
    refine ⟨?_, fun htot e => ?_⟩
    · simp only [nodePar, nodeVal, hlen]
      exact op_means θ (s.fn g.length) ins odd joint (fun j => (parities θ g).getD j .top)
        (fun e j => (evalAll s e g).getD j none) (fun j => (hinv j).1)
        (fun xs hxs => (hfacts xs hxs).1) (fun xs hxs => (hfacts xs hxs).2.1)
    · simp only [totalOf, Bool.and_eq_true, List.all_eq_true] at htot
      obtain ⟨htot, hins⟩ := htot
      simp only [nodeVal, hlen]
      have hall := allSome_isSome (ins.map fun j => (evalAll s e g).getD j none) (by
        intro o ho
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp ho
        exact (hinv j).2 (hins j hj) e)
      obtain ⟨xs, hxs⟩ := Option.isSome_iff_exists.mp hall
      rw [hxs, Option.bind_some]
      exact (hfacts xs (by simpa using allSome_length _ xs hxs)).2.2 htot

theorem inv_prefix (θ : List String) (s : Sem V) (G : List Node) (hs : Holds s G) :
    ∀ g, g <+: G → Inv θ s g := by
  intro g
  induction g using List.reverseRecOn with
  | nil =>
    intro _ i
    simp [parities, totals, evalAll, Means]
  | append_singleton g n ih =>
    intro hpre
    have hinv := ih ((List.prefix_append g [n]).trans hpre)
    obtain ⟨r, hr⟩ := hpre
    have hG : G[g.length]? = some n := by
      rw [← hr]
      simp
    have hnode := inv_node θ s g n hinv (fun ins odd joint total hn xs hxs => by
      subst hn
      exact hs g.length ins odd joint total hG xs hxs)
    intro i
    have hp := length_parities θ g
    have ht := length_totals g
    have he : ∀ e, (evalAll s e g).length = g.length := fun e => length_evalAll s e g
    rw [parities_append, totals_append]
    simp only [evalAll_append]
    rcases Nat.lt_trichotomy i g.length with hi | hi | hi
    · have hev : ∀ e, ((evalAll s e g) ++ [nodeVal s e (evalAll s e g) n]).getD i none =
          (evalAll s e g).getD i none := fun e => getD_snoc_lt _ _ _ (by rw [he e]; exact hi)
      simp only [hev]
      rw [getD_snoc_lt _ _ _ (by omega), getD_snoc_lt _ _ _ (by omega)]
      exact hinv i
    · subst hi
      have hev : ∀ e, ((evalAll s e g) ++ [nodeVal s e (evalAll s e g) n]).getD g.length none =
          nodeVal s e (evalAll s e g) n := fun e => by
        rw [← he e]
        exact getD_snoc_eq _ _ _
      simp only [hev]
      rw [← hp, getD_snoc_eq, hp, ← ht, getD_snoc_eq]
      exact hnode
    · rw [getD_of_le _ _ (by simp; omega), getD_of_le _ _ (by simp; omega)]
      exact ⟨trivial, fun h => by simp at h⟩

/-! ### The certificate -/

/-- `holdsAt`: the target is defined at every environment and negated by the flip; every conditioning node is
    unchanged by it. -/
theorem holdsAt_sound {g : List Node} {θ : List String} {t : Nat} {cs : List Nat} (h : holdsAt g θ t cs = true)
    (s : Sem V) (hs : Holds s g) :
    (∀ e, ∃ v, eval s e g t = some v ∧ eval s (flip θ e) g t = some (-v)) ∧
    ∀ c ∈ cs, ∀ e, eval s (flip θ e) g c = eval s e g c := by
  have hinv := inv_prefix θ s g hs g (List.prefix_refl g)
  simp only [holdsAt, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, List.all_eq_true] at h
  obtain ⟨⟨hpar, hcs⟩, htot⟩ := h
  refine ⟨fun e => ?_, fun c hc e => ?_⟩
  · obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp ((hinv t).2 htot e)
    refine ⟨v, hv, ?_⟩
    have hm := (hinv t).1
    simp only [eval]
    rcases hpar with hp | hp
    · rw [hp] at hm
      simp only [Means] at hm
      rw [hm e, hv]
      rfl
    · rw [hp] at hm
      simp only [Means] at hm
      rw [hm.1 e, hv, hm.2 e v hv, neg_zero]
  · have hm := (hinv c).1
    simp only [eval]
    rcases hcs c hc with hp | hp
    · rw [hp] at hm
      exact hm e
    · rw [hp] at hm
      exact hm.1 e

/-- A `zero` answer: the target is zero at every environment. -/
theorem certify_zero {g : List Node} {t : Nat} {cs : List Nat} {ks : List (List String)} (h : certify g t cs ks = .zero)
    (s : Sem V) (hs : Holds s g) (e : Env V) : eval s e g t = some 0 := by
  have hinv := inv_prefix [] s g hs g (List.prefix_refl g)
  unfold certify at h
  split_ifs at h with hz
  · simp only [Bool.and_eq_true, beq_iff_eq] at hz
    obtain ⟨hp, htot⟩ := hz
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp ((hinv t).2 htot e)
    have hm := (hinv t).1
    rw [hp] at hm
    simp only [eval]
    rw [hv, hm.2 e v hv]
  · split at h <;> simp at h

/-- An `odd k` answer: `k` is a candidate and the target `holdsAt` its flip. -/
theorem certify_odd {g : List Node} {t : Nat} {cs : List Nat} {ks : List (List String)} {k : List String}
    (h : certify g t cs ks = .odd k) : k ∈ ks ∧ holdsAt g k t cs = true := by
  unfold certify at h
  split_ifs at h
  split at h
  · rename_i k' hk
    simp only [Answer.odd.injEq] at h
    subst h
    exact ⟨List.mem_of_find?_eq_some hk, by simpa using List.find?_some hk⟩
  · simp at h

end Algebra

section Probability

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- An `odd k` answer under the stated law: a measure-preserving involution `τ` acting on the environment as the
    joint flip of the keys `k` (the joint law of all keys unchanged by negating those of `k` alone, as independence of
    the rest plus sign symmetry gives). The target's integral against any `τ`-invariant function is zero: where it is
    integrable, its mean given any `τ`-invariant σ-algebra is zero. -/
theorem certify_integral {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {τ : Ω → Ω}
    (hτm : Measurable τ) (hτi : Function.Involutive τ) (hτ : MeasurePreserving τ μ μ)
    {g : List Node} {t : Nat} {cs : List Nat} {ks : List (List String)} {k : List String}
    (h : certify g t cs ks = .odd k) (s : Sem V) (hs : Holds s g)
    (env : Ω → Env V) (henv : ∀ ω, env (τ ω) = flip k (env ω)) (ψ : Ω → ℝ) (hψ : ∀ ω, ψ (τ ω) = ψ ω) :
    ∫ ω, ψ ω • (eval s (env ω) g t).getD 0 ∂μ = 0 := by
  obtain ⟨-, hk⟩ := certify_odd h
  obtain ⟨hodd, -⟩ := holdsAt_sound hk s hs
  set F : Ω → V := fun ω => ψ ω • (eval s (env ω) g t).getD 0 with hF
  have hneg : ∀ ω, F (τ ω) = -F ω := by
    intro ω
    simp only [hF, henv, hψ]
    obtain ⟨v, hv, hv'⟩ := hodd (env ω)
    rw [hv, hv']
    simp [smul_neg]
  let E : Ω ≃ᵐ Ω :=
    { toFun := τ, invFun := τ, left_inv := hτi, right_inv := hτi, measurable_toFun := hτm,
      measurable_invFun := hτm }
  have hcomp : ∫ ω, F (τ ω) ∂μ = ∫ ω, F ω ∂μ := hτ.integral_comp E.measurableEmbedding F
  rw [show (fun ω => F (τ ω)) = fun ω => -F ω from funext hneg, integral_neg] at hcomp
  exact eq_zero_of_eq_neg hcomp.symm

/-- `certify_integral` against any function of the conditioning nodes' values, which the flip leaves unchanged:
    where the target is integrable, its mean given the update's stream input and the earlier layers' state is zero. -/
theorem certify_integral_given {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {τ : Ω → Ω}
    (hτm : Measurable τ) (hτi : Function.Involutive τ) (hτ : MeasurePreserving τ μ μ)
    {g : List Node} {t : Nat} {cs : List Nat} {ks : List (List String)} {k : List String}
    (h : certify g t cs ks = .odd k) (s : Sem V) (hs : Holds s g)
    (env : Ω → Env V) (henv : ∀ ω, env (τ ω) = flip k (env ω)) (ψ : List (Option V) → ℝ) :
    ∫ ω, ψ (cs.map (eval s (env ω) g)) • (eval s (env ω) g t).getD 0 ∂μ = 0 := by
  obtain ⟨-, hk⟩ := certify_odd h
  obtain ⟨-, hcond⟩ := holdsAt_sound hk s hs
  refine certify_integral hτm hτi hτ h s hs env henv (fun ω => ψ (cs.map (eval s (env ω) g))) fun ω => ?_
  simp only [henv]
  exact congrArg ψ (List.map_congr_left fun c hc => hcond c hc (env ω))

/-- A `zero` answer: the target's integral against any function is zero. -/
theorem certify_zero_integral {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {g : List Node} {t : Nat} {cs : List Nat} {ks : List (List String)}
    (h : certify g t cs ks = .zero) (s : Sem V) (hs : Holds s g) (env : Ω → Env V) (φ : Ω → ℝ) :
    ∫ ω, φ ω • (eval s (env ω) g t).getD 0 ∂μ = 0 := by
  simp [certify_zero h s hs]

end Probability

end TensorEngine.Core.MeanZero
