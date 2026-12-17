import Mathlib.Data.List.Induction
import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Basic.Real.Sign
import Mathlib.Tactic.Linarith
import TensorEngine.Core.Flip

/-! Soundness of the flip parity (`Core/Flip.lean`): run a program twice, the second time with the inputs flipped
(each input's two values related as its row parity says). Node `i` has a value at each step `t < T i` in each run
(`ExecutesRec`): a recurrence's state starts at zero and then holds its `next`'s value of the step before, its loop
stacks its `out`'s values over the body's steps, and any other node computes its kernel's real semantics (`Run`, per
`form`) with the same index structure in both runs (`Exec`), reading operands that run at least as long. A node
outside every recurrence body runs at every step alike, so `T` is that of the program for it and the body's length
for a body node. Then every node's parity relates its two values at every step, the output's included
(`outputRec_sound`); with a free slot, under one of its two readings (`choose_sound`). Entries are reals: a kernel
overflowing to an infinity or NaN is outside the model (a division reads nonzero divisors). Nested recurrences are
outside it too (their inner steps are not indexed). The law table is a lemma (`law_sound`), not a premise; the states'
parities are checked post-fixpoints (`factsRec_post`). -/

namespace TensorEngine.Core.Flip

open Scalar

/-- A value: its entries by coordinate. -/
abbrev Val := ℕ → ℝ

/-- What a parity says of a value `u` and its value `v` under the flip. -/
def Holds : Par → Val → Val → Prop
  | .zero, u, v => u = 0 ∧ v = 0
  | .odd, u, v => v = -u
  | .even, u, v => v = u
  | .mixed, _, _ => True

/-- The one-operand functions the kernels compute (`co`), the odd ones (`oddFns`) named. -/
structure Kernel where
  act : String → ℝ → ℝ
  neg : act "neg" = fun t => -t
  identity : act "identity" = id
  tanh : act "tanh" = Real.tanh
  sin : act "sin" = Real.sin
  sign : act "sign" = Real.sign

/-- A node's index structure, the same in both runs: the entry operand `j` reads at coordinate (or einsum term) `t`
    (`p j t`), the terms a reduction or einsum adds at a coordinate, a reduction's scale (1 a sum, a mean's reciprocal
    count), whether a move reads an operand at a coordinate (else zero) and which, and the function computed by an
    instruction the analysis does not open. -/
structure Shape where
  p : ℕ → ℕ → ℕ
  sum : ℕ → List ℕ
  c : ℝ
  keep : ℕ → Bool
  pick : ℕ → ℕ
  F : List Val → Val

/-- The product of the operands' entries at term `t`, operand `j` first. -/
def prodAt (p : ℕ → ℕ → ℕ) : ℕ → List Val → ℕ → ℝ
  | _, [], _ => 1
  | j, u :: us, t => u (p j t) * prodAt p (j + 1) us t

/-- Operand `j`'s value (zero if absent). -/
def opd (args : List ℕ) (w : ℕ → Val) (j : ℕ) : Val := (args.map w).getD j 0

/-- What node `n` computes from the nodes' values `w` and the op's inputs `ins`, by its kernel. -/
def Run (K : Kernel) (s : Shape) (ins : ℕ → Val) (n : Node) (w : ℕ → Val) (out : Val) : Prop :=
  let u := opd n.args w
  match form n with
  | .input k => out = ins k
  | .const q => out = fun _ => (q : ℝ)
  | .fixed => out = s.F []
  | .unknown => True
  | .add => out = fun k => u 0 (s.p 0 k) + u 1 (s.p 1 k)
  | .sub => out = fun k => u 0 (s.p 0 k) - u 1 (s.p 1 k)
  | .mul => out = fun k => prodAt s.p 0 (n.args.map w) k
  | .div => (∀ k, u 1 (s.p 1 k) ≠ 0) ∧ out = fun k => u 0 (s.p 0 k) / u 1 (s.p 1 k)
  | .sq => out = fun k => u 0 (s.p 0 k) ^ 2
  | .abs => out = fun k => |u 0 (s.p 0 k)|
  | .act fn => out = fun k => K.act fn (u 0 (s.p 0 k))
  | .ein => out = fun k => ((s.sum k).map (prodAt s.p 0 (n.args.map w))).sum
  | .sum => out = fun k => s.c * ((s.sum k).map (u 0)).sum
  | .moves => out = fun k => if s.keep k then u (s.pick k) (s.p (s.pick k) k) else 0
  | .step => out = fun k => u 0 (s.p 0 k)
  | .other => out = s.F (n.args.map w)

/-- Node `i` runs its kernel in both runs with one index structure; `inp k`: input `k`'s two values (the parameter's
    at `k` = arity). -/
def Exec (K : Kernel) (inp : ℕ → Val × Val) (x y : ℕ → Val) (i : ℕ) (n : Node) : Prop :=
  ∃ s, Run K s (fun k => (inp k).1) n x (x i) ∧ Run K s (fun k => (inp k).2) n y (y i)

/-- Node `i`'s two values obey law `l` in the values of operands `args`. -/
def Obeys (inp : ℕ → Val × Val) (x y : ℕ → Val) (i : ℕ) (l : Law) (args : List ℕ) : Prop :=
  match l with
  | .input k => x i = (inp k).1 ∧ y i = (inp k).2
  | .zero => x i = 0 ∧ y i = 0
  | .fixed => y i = x i
  | .odd => ∃ F : List Val → Val, (∀ us, F (us.map (-·)) = -F us) ∧
      x i = F (args.map x) ∧ y i = F (args.map y)
  | .product => ∃ F : List Val → Val,
      (∀ us (cs : List ℝ), cs.length = us.length → F (List.zipWith (· • ·) cs us) = cs.prod • F us) ∧
      (∀ us, (0 : Val) ∈ us → F us = 0) ∧ x i = F (args.map x) ∧ y i = F (args.map y)
  | .quotient => match args with
    | [a, b] => ∃ F : Val → Val → Val, (∀ u v, F (-u) v = -F u v) ∧ (∀ u v, F u (-v) = -F u v) ∧
        (∀ v, F 0 v = 0) ∧ x i = F (x a) (x b) ∧ y i = F (y a) (y b)
    | _ => True
  | .square => match args with
    | [a] => ∃ F : Val → Val, (∀ u, F (-u) = F u) ∧ F 0 = 0 ∧ x i = F (x a) ∧ y i = F (y a)
    | _ => True
  | .any => ∃ F : List Val → Val, x i = F (args.map x) ∧ y i = F (args.map y)
  | .unknown => True

theorem Holds.blur {p : Par} {u v : Val} (h : Holds p u v) : Holds p.blur u v := by
  cases p <;> simp_all [Holds, Par.blur]

theorem Holds.fixed {p : Par} {u v : Val} (h : Holds p u v) (f : p.fixed = true) : v = u := by
  cases p <;> simp_all [Holds, Par.fixed]

theorem Holds.flip {p : Par} {u v : Val} (h : Holds p u v) (f : p = .zero ∨ p = .odd) : v = -u := by
  rcases f with rfl | rfl <;> simp_all [Holds]

theorem merge_zero {p q : Par} (h : p.merge q = .zero) : p = .zero ∧ q = .zero := by
  cases p <;> cases q <;> simp_all [Par.merge]

theorem merge_odd {p q : Par} (h : p.merge q = .odd) : (p = .zero ∨ p = .odd) ∧ (q = .zero ∨ q = .odd) := by
  cases p <;> cases q <;> simp_all [Par.merge]

theorem merge_even {p q : Par} (h : p.merge q = .even) : p.fixed ∧ q.fixed := by
  cases p <;> cases q <;> simp_all [Par.merge, Par.fixed]

theorem sums_zero : ∀ {ps : List Par}, sums ps = .zero → ∀ p ∈ ps, p = .zero
  | [], _ => by simp
  | _ :: _, h => by
    have := merge_zero h
    simp only [List.mem_cons, forall_eq_or_imp]
    exact ⟨this.1, sums_zero this.2⟩

theorem sums_odd : ∀ {ps : List Par}, sums ps = .odd → ∀ p ∈ ps, p = .zero ∨ p = .odd
  | [], _ => by simp
  | q :: ps, h => by
    have := merge_odd h
    simp only [List.mem_cons, forall_eq_or_imp]
    refine ⟨this.1, ?_⟩
    rcases this.2 with e | e
    · exact fun p hp => Or.inl (sums_zero e p hp)
    · exact sums_odd e

theorem sums_even : ∀ {ps : List Par}, sums ps = .even → ∀ p ∈ ps, p.fixed
  | [], _ => by simp
  | q :: ps, h => by
    have := merge_even (p := q) (q := sums ps) h
    simp only [List.mem_cons, forall_eq_or_imp]
    refine ⟨this.1, ?_⟩
    cases e : sums ps
    · exact fun p hp => by simp [sums_zero e p hp, Par.fixed]
    · simp [e, Par.fixed] at this
    · exact sums_even e
    · simp [e, Par.fixed] at this

/-- A parity's sign. -/
def sgn : Par → ℝ
  | .odd => -1
  | _ => 1

theorem products_zero : ∀ {ps : List Par}, products ps = .zero → .zero ∈ ps
  | [], h => by simp [products] at h
  | p :: ps, h => by
    simp only [products, List.foldr_cons] at h
    cases p <;> cases e : ps.foldr Par.mul .even <;> simp_all [Par.mul] <;>
      exact products_zero e

theorem products_signed : ∀ {ps : List Par}, products ps ≠ .zero → products ps ≠ .mixed →
    (∀ p ∈ ps, p = .odd ∨ p = .even) ∧ (ps.map sgn).prod = sgn (products ps)
  | [], _, _ => by simp [products, sgn]
  | p :: ps, h0, hm => by
    simp only [products, List.foldr_cons] at h0 hm ⊢
    have rest := @products_signed ps
    simp only [products] at rest
    cases p <;> cases e : ps.foldr Par.mul .even <;> simp_all [Par.mul, sgn]

theorem map_flip {args : List ℕ} {x y : ℕ → Val} (h : ∀ a ∈ args, y a = -x a) :
    args.map y = (args.map x).map (-·) := by
  rw [List.map_map]
  exact List.map_congr_left h

theorem map_zero {args : List ℕ} {x : ℕ → Val} (h : ∀ a ∈ args, x a = 0) :
    (args.map x).map (-·) = args.map x := by
  rw [List.map_map]
  exact List.map_congr_left fun a ha => by simp [h a ha]

theorem map_signed {args : List ℕ} {x y : ℕ → Val} {s : ℕ → ℝ} (h : ∀ a ∈ args, y a = s a • x a) :
    args.map y = List.zipWith (· • ·) (args.map s) (args.map x) := by
  induction args with
  | nil => rfl
  | cons a args ih => simp [h a (by simp), ih fun b hb => h b (by simp [hb])]

theorem odd_sound {args : List ℕ} {g : ℕ → Par} {x y : ℕ → Val} (hg : ∀ a ∈ args, Holds (g a) (x a) (y a))
    {F : List Val → Val} (hF : ∀ us, F (us.map (-·)) = -F us) :
    Holds (sums (args.map g)) (F (args.map x)) (F (args.map y)) := by
  have mem : ∀ {P : Par → Prop}, (∀ p ∈ args.map g, P p) → ∀ a ∈ args, P (g a) :=
    fun h a ha => h _ (List.mem_map_of_mem ha)
  cases e : sums (args.map g)
  · have z := mem (sums_zero e)
    have hx : ∀ a ∈ args, x a = 0 := fun a ha => by have := hg a ha; rw [z a ha] at this; exact this.1
    have hy : ∀ a ∈ args, y a = 0 := fun a ha => by have := hg a ha; rw [z a ha] at this; exact this.2
    have zero : ∀ {v : ℕ → Val}, (∀ a ∈ args, v a = 0) → F (args.map v) = 0 := fun {v} hv => by
      have e := hF (args.map v)
      rw [map_zero hv] at e
      funext k
      have := congrFun e k
      simp only [Pi.neg_apply, Pi.zero_apply] at this ⊢
      linarith
    exact ⟨zero hx, zero hy⟩
  · rw [map_flip fun a ha => (hg a ha).flip (mem (sums_odd e) a ha), hF]
    rfl
  · show F (args.map y) = F (args.map x)
    rw [List.map_congr_left fun a ha => (hg a ha).fixed (mem (sums_even e) a ha)]
  · trivial

theorem product_sound {args : List ℕ} {g : ℕ → Par} {x y : ℕ → Val}
    (hg : ∀ a ∈ args, Holds (g a) (x a) (y a)) {F : List Val → Val}
    (hF : ∀ us (cs : List ℝ), cs.length = us.length → F (List.zipWith (· • ·) cs us) = cs.prod • F us)
    (h0 : ∀ us, (0 : Val) ∈ us → F us = 0) :
    Holds (products (args.map g)) (F (args.map x)) (F (args.map y)) := by
  by_cases z : products (args.map g) = .zero
  · obtain ⟨a, ha, e⟩ := List.mem_map.mp (products_zero z)
    have := hg a ha
    rw [e] at this
    rw [z]
    exact ⟨h0 _ (List.mem_map.mpr ⟨a, ha, this.1⟩), h0 _ (List.mem_map.mpr ⟨a, ha, this.2⟩)⟩
  by_cases m : products (args.map g) = .mixed
  · rw [m]
    trivial
  obtain ⟨signed, prod⟩ := products_signed z m
  have hs : ∀ a ∈ args, y a = sgn (g a) • x a := fun a ha => by
    have hh := hg a ha
    rcases signed _ (List.mem_map_of_mem ha) with e | e <;> rw [e] at hh ⊢
    · rw [show y a = -x a from hh]
      funext k
      simp [sgn]
    · rw [show y a = x a from hh]
      funext k
      simp [sgn]
  have prod' : (args.map fun a => sgn (g a)).prod = sgn (products (args.map g)) := by
    rw [← prod, List.map_map]
    rfl
  rw [map_signed hs, hF _ _ (by simp), prod']
  cases e : products (args.map g)
  · exact absurd e z
  · show (-1 : ℝ) • F (args.map x) = -F (args.map x)
    funext k
    simp
  · show (1 : ℝ) • F (args.map x) = F (args.map x)
    funext k
    simp
  · exact absurd e m

theorem any_sound {args : List ℕ} {g : ℕ → Par} {x y : ℕ → Val} (hg : ∀ a ∈ args, Holds (g a) (x a) (y a))
    (F : List Val → Val) : Holds (any (args.map g)) (F (args.map x)) (F (args.map y)) := by
  unfold any
  split
  · rename_i h
    show F (args.map y) = F (args.map x)
    rw [List.map_congr_left fun a ha => (hg a ha).fixed (List.all_eq_true.mp h _ (List.mem_map_of_mem ha))]
  · trivial

theorem rule_sound {c : Ctx} {inp : ℕ → Val × Val} {x y : ℕ → Val} {st : Array Par} {n : Node}
    (hin : ∀ k, Holds (c.row.getD k .mixed) (inp k).1 (inp k).2)
    (model : ∀ a ∈ (law n).2, Holds (at_ st a) (x a) (y a))
    (exec : Obeys inp x y st.size (law n).1 (law n).2) :
    Holds (rule c st n) (x st.size) (y st.size) := by
  let g := fun a => if c.own && spread c.labels c.flags st.size n a then (at_ st a).blur else at_ st a
  have hg : ∀ a ∈ (law n).2, Holds (g a) (x a) (y a) := fun a ha => by
    simp only [g]
    split
    · exact (model a ha).blur
    · exact model a ha
  have ops : operands c st n = (law n).2.map g := rfl
  unfold rule
  rw [ops]
  revert exec hg
  generalize law n = ln
  obtain ⟨l, args⟩ := ln
  intro exec hg
  dsimp only at hg
  cases l <;> dsimp only [Obeys] at exec ⊢
  case unknown => trivial
  case input k =>
    obtain ⟨ex, ey⟩ := exec
    rw [ex, ey]
    exact hin k
  case zero => exact exec
  case fixed => exact exec
  case odd =>
    obtain ⟨F, hF, ex, ey⟩ := exec
    rw [ex, ey]
    exact odd_sound hg hF
  case product =>
    obtain ⟨F, hF, h0, ex, ey⟩ := exec
    rw [ex, ey]
    exact product_sound hg hF h0
  case quotient =>
    match args, exec, hg with
    | [a, b], ⟨F, hu, hv, h0, ex, ey⟩, hg =>
      simp only [List.map_cons, List.map_nil]
      rw [ex, ey]
      have ha := hg a (by simp)
      have hb := hg b (by simp)
      revert ha hb
      cases g a <;> cases g b <;> intro ha hb <;> simp_all [Holds, Par.mul, Par.inv]
    | [], _, _ | [_], _, _ | _ :: _ :: _ :: _, _, _ => exact True.intro
  case square =>
    match args, exec, hg with
    | [a], ⟨F, he, h0, ex, ey⟩, hg =>
      simp only [List.map_cons, List.map_nil]
      rw [ex, ey]
      have ha := hg a (by simp)
      revert ha
      cases g a <;> intro ha <;> simp_all [Holds, Par.square]
    | [], _, _ | _ :: _ :: _, _, _ => exact True.intro
  case any =>
    obtain ⟨F, ex, ey⟩ := exec
    rw [ex, ey]
    exact any_sound hg F

theorem getD_neg (us : List Val) (j : ℕ) : (us.map (-·)).getD j 0 = -(us.getD j 0) := by
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map]
  cases us[j]? <;> simp

theorem sum_map_neg (l : List ℕ) (f : ℕ → ℝ) : (l.map (-f)).sum = -(l.map f).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons, ih, Pi.neg_apply]
    ring

theorem prodAt_smul (p : ℕ → ℕ → ℕ) : ∀ (us : List Val) (cs : List ℝ) (j t : ℕ), cs.length = us.length →
    prodAt p j (List.zipWith (· • ·) cs us) t = cs.prod * prodAt p j us t
  | [], [], _, _, _ => by simp [prodAt]
  | u :: us, c :: cs, j, t, h => by
    simp only [List.zipWith_cons_cons, prodAt, List.prod_cons, Pi.smul_apply, smul_eq_mul]
    rw [prodAt_smul p us cs (j + 1) t (by simpa using h)]
    ring
  | [], _ :: _, _, _, h => by simp at h
  | _ :: _, [], _, _, h => by simp at h

theorem prodAt_zero (p : ℕ → ℕ → ℕ) : ∀ (us : List Val) (j t : ℕ), (0 : Val) ∈ us → prodAt p j us t = 0
  | [], _, _, h => by simp at h
  | u :: us, j, t, h => by
    rcases List.mem_cons.mp h with rfl | h
    · simp [prodAt]
    · simp [prodAt, prodAt_zero p us (j + 1) t h]

theorem act_odd (K : Kernel) {fn : String} (h : oddFns.contains fn = true) (t : ℝ) :
    K.act fn (-t) = -K.act fn t := by
  simp [oddFns] at h
  rcases h with rfl | rfl | rfl | rfl | rfl
  · simp [K.neg]
  · simp [K.identity]
  · simp [K.tanh, Real.tanh_neg]
  · simp [K.sin, Real.sin_neg]
  · simp [K.sign, Real.sign_neg]

/-- **The law table is the kernels'**: a node running its kernel (`Run`) in both runs with one index structure obeys
    the law `law` gives it in the operands it lists. -/
theorem law_sound (K : Kernel) {s : Shape} {inp : ℕ → Val × Val} {x y : ℕ → Val} {i : ℕ} {n : Node}
    (hx : Run K s (fun k => (inp k).1) n x (x i)) (hy : Run K s (fun k => (inp k).2) n y (y i)) :
    Obeys inp x y i (law n).1 (law n).2 := by
  unfold Run at hx hy
  unfold law
  generalize form n = f at hx hy ⊢
  cases f
  all_goals try dsimp only at hx
  all_goals try dsimp only at hy
  all_goals try dsimp only [Obeys]
  case input k => exact ⟨hx, hy⟩
  case const q =>
    by_cases hq : q = 0
    · subst hq
      simp only [beq_self_eq_true, ↓reduceIte]
      rw [hx, hy]
      constructor <;> funext <;> simp
    · simp only [beq_iff_eq, hq, ↓reduceIte]
      rw [hx, hy]
  case fixed =>
    show y i = x i
    rw [hx, hy]
  case add =>
    refine ⟨fun us k => us.getD 0 0 (s.p 0 k) + us.getD 1 0 (s.p 1 k), fun us => ?_, hx, hy⟩
    funext k
    simp only [getD_neg, Pi.neg_apply]
    ring
  case sub =>
    refine ⟨fun us k => us.getD 0 0 (s.p 0 k) - us.getD 1 0 (s.p 1 k), fun us => ?_, hx, hy⟩
    funext k
    simp only [getD_neg, Pi.neg_apply]
    ring
  case mul =>
    refine ⟨fun us k => prodAt s.p 0 us k, fun us cs h => ?_, fun us h => ?_, hx, hy⟩
    · funext k
      simp only [Pi.smul_apply, smul_eq_mul]
      exact prodAt_smul s.p us cs 0 k h
    · funext k
      exact prodAt_zero s.p us 0 k h
  case div =>
    obtain ⟨_, hx⟩ := hx
    obtain ⟨_, hy⟩ := hy
    generalize n.args = args at hx hy ⊢
    rcases args with _ | ⟨a, _ | ⟨b, _ | ⟨_, _⟩⟩⟩
    · trivial
    · trivial
    · refine ⟨fun u v k => u (s.p 0 k) / v (s.p 1 k), fun u v => ?_, fun u v => ?_, fun v => ?_, hx, hy⟩
      · funext k
        simp [neg_div]
      · funext k
        simp [div_neg]
      · funext k
        simp
    · trivial
  case sq =>
    generalize n.args = args at hx hy ⊢
    rcases args with _ | ⟨a, _ | ⟨_, _⟩⟩
    · trivial
    · refine ⟨fun u k => u (s.p 0 k) ^ 2, fun u => ?_, ?_, hx, hy⟩
      · funext k
        simp
      · funext k
        simp
    · trivial
  case abs =>
    generalize n.args = args at hx hy ⊢
    rcases args with _ | ⟨a, _ | ⟨_, _⟩⟩
    · trivial
    · refine ⟨fun u k => |u (s.p 0 k)|, fun u => ?_, ?_, hx, hy⟩
      · funext k
        simp
      · funext k
        simp
    · trivial
  case act fn =>
    by_cases h : oddFns.contains fn
    · simp only [h, ↓reduceIte]
      refine ⟨fun us k => K.act fn (us.getD 0 0 (s.p 0 k)), fun us => ?_, hx, hy⟩
      funext k
      simp only [getD_neg, Pi.neg_apply]
      exact act_odd K h _
    · simp only [h, Bool.false_eq_true, ↓reduceIte]
      exact ⟨fun us k => K.act fn (us.getD 0 0 (s.p 0 k)), hx, hy⟩
  case ein =>
    refine ⟨fun us k => ((s.sum k).map (prodAt s.p 0 us)).sum, fun us cs h => ?_, fun us h => ?_, hx, hy⟩
    · have e : prodAt s.p 0 (List.zipWith (· • ·) cs us) = fun t => cs.prod * prodAt s.p 0 us t :=
        funext fun t => prodAt_smul s.p us cs 0 t h
      funext k
      simp only [Pi.smul_apply, smul_eq_mul, e, List.sum_map_mul_left]
    · have e : prodAt s.p 0 us = fun _ => 0 := funext fun t => prodAt_zero s.p us 0 t h
      funext k
      simp [e]
  case sum =>
    refine ⟨fun us k => s.c * ((s.sum k).map (us.getD 0 0)).sum, fun us => ?_, hx, hy⟩
    funext k
    simp only [getD_neg, sum_map_neg, Pi.neg_apply, mul_neg]
  case moves =>
    refine ⟨fun us k => if s.keep k then us.getD (s.pick k) 0 (s.p (s.pick k) k) else 0, fun us => ?_, hx, hy⟩
    funext k
    by_cases h : s.keep k <;> simp only [h, getD_neg, ↓reduceIte, Pi.neg_apply, neg_zero, Bool.false_eq_true]
  case step =>
    generalize n.args = args at hx hy ⊢
    rcases args with _ | ⟨a, _⟩ <;>
      exact ⟨fun us k => us.getD 0 0 (s.p 0 k),
        fun us => funext fun k => by simp only [getD_neg, Pi.neg_apply], hx, hy⟩
  case other => exact ⟨s.F, hx, hy⟩

theorem transfer_sound {c : Ctx} {inp : ℕ → Val × Val} {x y : ℕ → Val} {st : Array Par} {n : Node}
    (hin : ∀ k, Holds (c.row.getD k .mixed) (inp k).1 (inp k).2)
    (model : ∀ a ∈ (law n).2, Holds (at_ st a) (x a) (y a))
    (exec : Obeys inp x y st.size (law n).1 (law n).2) :
    Holds (transfer c st n) (x st.size) (y st.size) := by
  unfold transfer
  split
  · trivial
  · exact rule_sound hin model exec

theorem law_args {n : Node} {a : ℕ} (h : a ∈ (law n).2) : a ∈ n.args := by
  unfold law at h
  split at h
  all_goals (try split at h)
  all_goals first | exact h | exact List.mem_of_mem_take h | simp at h

/-! The order and the state's invariant. -/

theorem Par.le_def {p q : Par} : p ≤ q ↔ p.merge q = q := Iff.rfl

theorem Par.le_mixed (p : Par) : p ≤ .mixed := by cases p <;> rfl

theorem Par.zero_le (p : Par) : .zero ≤ p := by cases p <;> rfl

theorem Par.le_trans {p q r : Par} : p ≤ q → q ≤ r → p ≤ r := by
  cases p <;> cases q <;> cases r <;> decide

/-- **Holds is monotone**: a wider parity says less. -/
theorem holds_mono {p q : Par} {u v : Val} (hpq : p ≤ q) (h : Holds p u v) : Holds q u v := by
  rw [Par.le_def] at hpq
  cases p <;> cases q <;> simp_all [Holds, Par.merge]

theorem holds_zero (p : Par) : Holds p 0 0 := holds_mono (Par.zero_le p) ⟨rfl, rfl⟩

/-- **The state's invariant**: a value that is the zero start, or a `next` value whose parity the state's holds. -/
theorem state_invariant_of_post {P N : Par} {u v : Val} (post : N ≤ P) (h : (u = 0 ∧ v = 0) ∨ Holds N u v) :
    Holds P u v := by
  rcases h with ⟨rfl, rfl⟩ | h
  · exact holds_zero P
  · exact holds_mono post h

/-- **`choosePar` is a post-fixpoint** of `N`, whatever `N`. -/
theorem choosePar_post (N : Par → Par) : N (choosePar N) ≤ choosePar N := by
  unfold choosePar
  split_ifs with h1 h2 h3
  · exact h1
  · exact h2
  · exact h3
  · exact Par.le_mixed _

/-- **`choosePar` is the least post-fixpoint** of a monotone `N`. -/
theorem choosePar_least {N : Par → Par} (hm : ∀ p q, p ≤ q → N p ≤ N q) {q : Par} (hq : N q ≤ q) :
    choosePar N ≤ q := by
  unfold choosePar
  split_ifs with h1 h2 h3
  · exact Par.zero_le q
  · cases q
    · exact absurd hq h1
    · rfl
    · have a := Par.le_trans (hm _ _ (Par.zero_le .odd)) h2
      have b := Par.le_trans (hm _ _ (Par.zero_le .even)) hq
      revert a b h1
      generalize N .zero = z
      cases z <;> decide
    · rfl
  · cases q
    · exact absurd hq h1
    · exact absurd hq h2
    · rfl
    · rfl
  · cases q
    · exact absurd hq h1
    · exact absurd hq h2
    · exact absurd hq h3
    · rfl

/-! The recurrence semantics. -/

/-- The stack of `u`'s values over steps below `T`: coordinate `k` reads step `j`'s coordinate `a` where `loc k` is
    `(j, a)` (any order, a reversed scan's included), else zero (padding). -/
def stackAt (T : ℕ) (loc : ℕ → Option (ℕ × ℕ)) (u : ℕ → Val) : Val := fun k =>
  match loc k with
  | some (j, a) => if j < T then u j a else 0
  | none => 0

/-- **Stacking keeps a parity** every step's value has. -/
theorem holds_stackAt {T : ℕ} {p : Par} {u v : ℕ → Val} (loc : ℕ → Option (ℕ × ℕ))
    (h : ∀ j < T, Holds p (u j) (v j)) : Holds p (stackAt T loc u) (stackAt T loc v) := by
  have pt : ∀ (f : Val → Val → ℝ → ℝ → Prop), f 0 0 0 0 → (∀ j < T, ∀ a, f (u j) (v j) (u j a) (v j a)) →
      ∀ k, ∃ w w', f w w' (stackAt T loc u k) (stackAt T loc v k) := fun f h0 hj k => by
    unfold stackAt
    cases e : loc k with
    | none => exact ⟨0, 0, h0⟩
    | some ja =>
      obtain ⟨j, a⟩ := ja
      by_cases hl : j < T
      · exact ⟨u j, v j, by simpa [hl] using hj j hl a⟩
      · exact ⟨0, 0, by simpa [hl] using h0⟩
  cases p with
  | mixed => trivial
  | zero =>
    constructor <;> funext k
    · obtain ⟨_, _, e⟩ := pt (fun _ _ s _ => s = 0) rfl (fun j hj a => by simp [(h j hj).1]) k
      exact e
    · obtain ⟨_, _, e⟩ := pt (fun _ _ _ s => s = 0) rfl (fun j hj a => by simp [(h j hj).2]) k
      exact e
  | odd =>
    funext k
    obtain ⟨_, _, e⟩ := pt (fun _ _ s s' => s' = -s) (by simp) (fun j hj a => by
      simp [show v j = -u j from h j hj]) k
    simpa using e
  | even =>
    funext k
    obtain ⟨_, _, e⟩ := pt (fun _ _ s s' => s' = s) rfl (fun j hj a => by
      simp [show v j = u j from h j hj]) k
    exact e

/-- Node `i` (`n`) at each step `t < T i`, `x t` and `y t` the two runs' values at step `t`: a state starts at zero and
    then holds its `next`'s value of the step before (`nextOf`), a loop stacks its `out`'s values, any other node runs
    its kernel reading operands that run at least as long. -/
def StepsRec (K : Kernel) (inp : ℕ → Val × Val) (ns : List Node) (T : ℕ → ℕ) (x y : ℕ → ℕ → Val) (i : ℕ)
    (n : Node) : Prop :=
  match role n with
  | .state => (∀ nx, nextOf ns i = some nx → T i ≤ T nx) ∧ (0 < T i → x 0 i = 0 ∧ y 0 i = 0) ∧
      ∀ t nx, t + 1 < T i → nextOf ns i = some nx → x (t + 1) i = x t nx ∧ y (t + 1) i = y t nx
  | .loop => ∀ t < T i, ∃ loc, x t i = stackAt (T (n.args.getD 1 i)) loc (fun j => x j (n.args.getD 1 i)) ∧
      y t i = stackAt (T (n.args.getD 1 i)) loc (fun j => y j (n.args.getD 1 i))
  | .plain => (∀ a ∈ n.args, T i ≤ T a) ∧ ∀ t < T i, Exec K inp (x t) (y t) i n

/-- The two runs of a program with recurrences, every node at each of its steps. -/
def ExecutesRec (K : Kernel) (inp : ℕ → Val × Val) (ns : List Node) (T : ℕ → ℕ) (x y : ℕ → ℕ → Val) : Prop :=
  ∀ i (h : i < ns.length), StepsRec K inp ns T x y i ns[i]

/-! The scan. -/

theorem fold_size (g : Array Par → Node → Par) (ns : List Node) (st : Array Par) :
    (ns.foldl (fun st n => st.push (g st n)) st).size = st.size + ns.length := by
  induction ns generalizing st with
  | nil => simp
  | cons n ns ih =>
    simp only [List.foldl_cons, ih, Array.size_push, List.length_cons]
    omega

theorem fold_get (g : Array Par → Node → Par) (ns : List Node) (st : Array Par) {j : ℕ} (hj : j < st.size) :
    (ns.foldl (fun st n => st.push (g st n)) st)[j]? = st[j]? := by
  induction ns generalizing st with
  | nil => rfl
  | cons n ns ih =>
    simp only [List.foldl_cons]
    rw [ih _ (by simp; omega), Array.getElem?_push]
    simp [hj.ne]

theorem scan_size (c : Ctx) (E : ℕ → Par) (ns : List Node) : (scan c E ns).size = ns.length := by
  simp [scan, fold_size]

theorem scan_append (c : Ctx) (E : ℕ → Par) (A B : List Node) :
    scan c E (A ++ B) = B.foldl (fun st n => st.push (scanStep c E st n)) (scan c E A) := by
  simp [scan, List.foldl_append]

theorem scan_take (c : Ctx) (E : ℕ → Par) {ns : List Node} {a i : ℕ} (hi : i ≤ ns.length) :
    at_ (scan c E (ns.take i)) a = if a < i then at_ (scan c E ns) a else .mixed := by
  have size : (scan c E (ns.take i)).size = i := by rw [scan_size]; simp; omega
  split
  · have e : scan c E ns = (ns.drop i).foldl (fun st n => st.push (scanStep c E st n)) (scan c E (ns.take i)) := by
      conv_lhs => rw [← List.take_append_drop i ns]
      rw [scan_append]
    unfold at_
    rw [e, fold_get _ _ _ ?_]
    omega
  · unfold at_
    rw [Array.getElem?_eq_none (by omega)]
    rfl

theorem scan_get (c : Ctx) (E : ℕ → Par) {ns : List Node} {i : ℕ} (hi : i < ns.length) :
    at_ (scan c E ns) i = scanStep c E (scan c E (ns.take i)) ns[i] := by
  have size : (scan c E (ns.take i)).size = i := by rw [scan_size]; simp; omega
  have e : scan c E ns = (ns.drop (i + 1)).foldl (fun st n => st.push (scanStep c E st n))
      ((scan c E (ns.take i)).push (scanStep c E (scan c E (ns.take i)) ns[i])) := by
    conv_lhs => rw [← List.take_append_drop i ns, List.drop_eq_getElem_cons hi]
    rw [scan_append, List.foldl_cons]
  unfold at_
  rw [e, fold_get _ _ _ ?_, Array.getElem?_push]
  · simp [size]
  · simp [size]

theorem level_mono (ns : List Node) {a i : ℕ} (h : a ≤ i) : level ns a ≤ level ns i :=
  (List.take_sublist_take_left (by omega)).countP_le

theorem level_lt {ns : List Node} {a i : ℕ} (hi : i < ns.length) (hl : role ns[i] = .loop) (ha : a < i) :
    level ns a < level ns i := by
  have : level ns i = (ns.take i).countP (fun n => role n == .loop) + 1 := by
    unfold level
    rw [List.take_succ, List.countP_append, List.getElem?_eq_getElem hi]
    simp [hl]
  rw [this]
  exact Nat.lt_succ_of_le ((List.take_sublist_take_left (by omega)).countP_le)

theorem nextOf_level {ns : List Node} {s nx : ℕ} (h : nextOf ns s = some nx) : level ns nx = level ns s := by
  unfold nextOf at h
  simpa using (Option.filter_eq_some_iff.mp h).2

/-- **The states' parities are post-fixpoints**: a state's holds its `next`'s; one without a `next` is mixed. -/
theorem factsRec_post (c : Ctx) {ns : List Node} {s : ℕ} (hs : s < ns.length) (hk : role ns[s] = .state) :
    match nextOf ns s with
    | some nx => at_ (factsRec c ns) nx ≤ at_ (factsRec c ns) s
    | none => at_ (factsRec c ns) s = .mixed := by
  have hm : at_ (scan c (fun _ => .mixed) ns) s = .mixed := by
    rw [scan_get c _ hs]
    simp [scanStep, hk]
  unfold factsRec
  dsimp only
  by_cases h : posts ns (scan c (solve c ns) ns) = true
  · rw [if_pos h]
    have := List.all_eq_true.mp h s (List.mem_range.mpr hs)
    simp only [List.getElem?_eq_getElem hs, Option.map_some, hk] at this
    cases hn : nextOf ns s <;> simp_all
  · rw [if_neg h]
    cases nextOf ns s <;> simp [hm, Par.le_mixed]

/-- **The flip parity of a program with recurrences is sound**: if each input's two values relate as its row parity
    says and both runs execute the program (`ExecutesRec`), every node's parity relates its two values at each of its
    steps. -/
theorem factsRec_sound {K : Kernel} {c : Ctx} {inp : ℕ → Val × Val} {ns : List Node} {T : ℕ → ℕ}
    {x y : ℕ → ℕ → Val} (hin : ∀ k, Holds (c.row.getD k .mixed) (inp k).1 (inp k).2)
    (h : ExecutesRec K inp ns T x y) :
    ∀ i t, t < T i → Holds (at_ (factsRec c ns) i) (x t i) (y t i) := by
  obtain ⟨E, hE⟩ : ∃ E, factsRec c ns = scan c E ns := by
    unfold factsRec
    dsimp only
    split
    · exact ⟨_, rfl⟩
    · exact ⟨_, rfl⟩
  have post := fun s hs hk => factsRec_post c (ns := ns) (s := s) hs hk
  rw [hE] at post ⊢
  suffices key : ∀ k t i, level ns i = k → t < T i → Holds (at_ (scan c E ns) i) (x t i) (y t i) from
    fun i t => key _ t i rfl
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ihk =>
  intro t
  induction t using Nat.strong_induction_on with
  | _ t iht =>
  intro i
  induction i using Nat.strong_induction_on with
  | _ i ihi =>
  intro hl ht
  by_cases hi : i < ns.length
  swap
  · simp [at_, scan_size, hi, Holds]
  have hs := h i hi
  have prefix_ := scan_take c E (Nat.le_of_lt hi)
  unfold StepsRec at hs
  cases hk : role ns[i] <;> simp only [hk] at hs
  · -- a state: the zero start, then its `next` at the step before
    have hp := post i hi hk
    obtain ⟨hT, h0, hstep⟩ := hs
    cases t with
    | zero => exact state_invariant_of_post (Par.zero_le _) (Or.inl (h0 ht))
    | succ t =>
      cases hn : nextOf ns i with
      | none =>
        simp only [hn] at hp
        simp [hp, Holds]
      | some nx =>
        simp only [hn] at hp
        obtain ⟨ex, ey⟩ := hstep t nx ht hn
        rw [ex, ey]
        refine state_invariant_of_post hp (Or.inr ?_)
        exact iht t (Nat.lt_succ_self t) nx (by rw [nextOf_level hn, hl]) (by have := hT nx hn; omega)
  · -- a loop: its `out`'s parity, at every step of its body
    obtain ⟨loc, ex, ey⟩ := hs t ht
    rw [scan_get c E hi]
    simp only [scanStep, hk, scan_size, List.length_take, Nat.min_eq_left (Nat.le_of_lt hi), prefix_]
    rw [ex, ey]
    split
    · rename_i ho
      exact holds_stackAt loc fun j hj => ihk _ (hl ▸ level_lt hi hk ho) j _ rfl hj
    · trivial
  · -- a kernel: its law in its operands
    obtain ⟨hT, hex⟩ := hs
    obtain ⟨sh, hx, hy⟩ := hex t ht
    have size : (scan c E (ns.take i)).size = i := by simp [scan_size]; omega
    rw [scan_get c E hi]
    simp only [scanStep, hk]
    rw [← size] at hx hy ⊢
    refine transfer_sound hin (fun a ha => ?_) (law_sound K hx hy)
    rw [size, prefix_]
    split
    · rename_i ha'
      have hta : t < T a := Nat.lt_of_lt_of_le ht (hT a (law_args ha))
      rcases Nat.lt_or_eq_of_le (hl ▸ level_mono ns (Nat.le_of_lt ha')) with lt | eq
      · exact ihk _ lt t a rfl hta
      · exact ihi a ha' eq hta
    · trivial

/-- **The output's parity is sound** at each of its steps. -/
theorem outputRec_sound {K : Kernel} {c : Ctx} {inp : ℕ → Val × Val} {ns : List Node} {T : ℕ → ℕ}
    {x y : ℕ → ℕ → Val} (hin : ∀ k, Holds (c.row.getD k .mixed) (inp k).1 (inp k).2)
    (h : ExecutesRec K inp ns T x y) :
    ∀ t < T (ns.length - 1), Holds (outputRec c ns) (x t (ns.length - 1)) (y t (ns.length - 1)) :=
  fun t ht => factsRec_sound hin h _ t ht

/-- **A free slot is read one way throughout**: `choose` is the output's parity with slot `k` fixed or with it
    flipped, sound under that reading for every pair of runs whose inputs relate as that row says. -/
theorem choose_sound (K : Kernel) (c : Ctx) (k : ℕ) (ns : List Node) : ∃ p, (p = .even ∨ p = .odd) ∧
    ∀ {inp : ℕ → Val × Val} {T : ℕ → ℕ} {x y : ℕ → ℕ → Val},
      (∀ j, Holds ((c.row.set k p).getD j .mixed) (inp j).1 (inp j).2) → ExecutesRec K inp ns T x y →
      ∀ t < T (ns.length - 1), Holds (choose c k ns) (x t (ns.length - 1)) (y t (ns.length - 1)) := by
  unfold choose
  dsimp only
  split
  · exact ⟨.even, Or.inl rfl, fun hin h => outputRec_sound (c := { c with row := c.row.set k .even }) hin h⟩
  · exact ⟨.odd, Or.inr rfl, fun hin h => outputRec_sound (c := { c with row := c.row.set k .odd }) hin h⟩

end TensorEngine.Core.Flip
