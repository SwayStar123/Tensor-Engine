import Mathlib.Data.List.Induction
import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import TensorEngine.Core.Flip

/-! Soundness of the flip parity (`Core/Flip.lean`): run a program twice, the second time with the inputs flipped
(each input's two values related as its row parity says), each node obeying the law of its instruction (`Exec`); then
every node's parity relates its two values, the output's included (`output_sound`); with a free slot, under one of its
two readings (`choose_sound`). -/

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

/-- Node `i`'s two values `x i`, `y i` obey its instruction's law (`law`) in its operands' values; `inp k`: input `k`'s
    (the parameter's at `k` = arity), of which a recurrence reads the first `len`. -/
def Exec (len : ℕ) (inp : ℕ → Val × Val) (x y : ℕ → Val) (i : ℕ) (n : Node) : Prop :=
  let args := (law n).2
  match (law n).1 with
  | .input k => x i = (inp k).1 ∧ y i = (inp k).2
  | .zero => x i = 0 ∧ y i = 0
  | .fixed => y i = x i
  | .odd => ∃ F : List Val → Val, (∀ us, F (us.map (-·)) = -F us) ∧
      x i = F (args.map x) ∧ y i = F (args.map y)
  | .product => ∃ F : List Val → Val,
      (∀ us (cs : List ℝ), cs.length = us.length → (∀ c ∈ cs, c = 1 ∨ c = -1) →
        F (List.zipWith (· • ·) cs us) = cs.prod • F us) ∧
      (∀ us, (0 : Val) ∈ us → F us = 0) ∧ x i = F (args.map x) ∧ y i = F (args.map y)
  | .quotient => match args with
    | [a, b] => ∃ F : Val → Val → Val, (∀ u v, F (-u) v = -F u v) ∧ (∀ u v, F u (-v) = -F u v) ∧
        (∀ v, F 0 v = 0) ∧ x i = F (x a) (x b) ∧ y i = F (y a) (y b)
    | _ => True
  | .square => match args with
    | [a] => ∃ F : Val → Val, (∀ u, F (-u) = F u) ∧ F 0 = 0 ∧ x i = F (x a) ∧ y i = F (y a)
    | _ => True
  | .any => ∃ F : List Val → Val, x i = F (args.map x) ∧ y i = F (args.map y)
  | .whole => ∃ G : List Val → Val, x i = G ((List.range len).map fun k => (inp k).1) ∧
      y i = G ((List.range len).map fun k => (inp k).2)

def Models (st : Array Par) (x y : ℕ → Val) : Prop := ∀ i, Holds (at_ st i) (x i) (y i)

/-- Every node obeys its law. -/
def Executes (c : Ctx) (inp : ℕ → Val × Val) (ns : List Node) (x y : ℕ → Val) : Prop :=
  ∀ left n right, ns = left ++ n :: right → Exec c.row.length inp x y left.length n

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
      first | exact products_zero e | exact Or.inr (products_zero e)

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
    (hF : ∀ us (cs : List ℝ), cs.length = us.length → (∀ c ∈ cs, c = 1 ∨ c = -1) →
      F (List.zipWith (· • ·) cs us) = cs.prod • F us)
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
  rw [map_signed hs, hF _ _ (by simp) (fun c hc => by
    obtain ⟨a, _, rfl⟩ := List.mem_map.mp hc
    unfold sgn
    split <;> simp), prod']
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

theorem transfer_sound {c : Ctx} {inp : ℕ → Val × Val} {x y : ℕ → Val} {st : Array Par} {n : Node}
    (hin : ∀ k, Holds (c.row.getD k .mixed) (inp k).1 (inp k).2) (model : Models st x y)
    (exec : Exec c.row.length inp x y st.size n) : Holds (transfer c st n) (x st.size) (y st.size) := by
  let g := fun a => if c.own && spread c.labels c.flags st.size n a then (at_ st a).blur else at_ st a
  have hg : ∀ a, Holds (g a) (x a) (y a) := fun a => by
    simp only [g]
    split
    · exact (model a).blur
    · exact model a
  have ops : operands c st n = (law n).2.map g := rfl
  unfold transfer
  rw [ops]
  unfold Exec at exec
  revert exec
  generalize law n = ln
  obtain ⟨l, args⟩ := ln
  intro exec
  cases l <;> dsimp only at exec ⊢
  case input k =>
    obtain ⟨ex, ey⟩ := exec
    rw [ex, ey]
    exact hin k
  case zero => exact exec
  case fixed => exact exec
  case odd =>
    obtain ⟨F, hF, ex, ey⟩ := exec
    rw [ex, ey]
    exact odd_sound (fun a _ => hg a) hF
  case product =>
    obtain ⟨F, hF, h0, ex, ey⟩ := exec
    rw [ex, ey]
    exact product_sound (fun a _ => hg a) hF h0
  case quotient =>
    match args, exec with
    | [a, b], ⟨F, hu, hv, h0, ex, ey⟩ =>
      simp only [List.map_cons, List.map_nil]
      rw [ex, ey]
      have ha := hg a
      have hb := hg b
      revert ha hb
      cases g a <;> cases g b <;> intro ha hb <;> simp_all [Holds, Par.mul, Par.inv]
    | [], _ | [_], _ | _ :: _ :: _ :: _, _ => exact True.intro
  case square =>
    match args, exec with
    | [a], ⟨F, he, h0, ex, ey⟩ =>
      simp only [List.map_cons, List.map_nil]
      rw [ex, ey]
      have ha := hg a
      revert ha
      cases g a <;> intro ha <;> simp_all [Holds, Par.square]
    | [], _ | _ :: _ :: _, _ => exact True.intro
  case any =>
    obtain ⟨F, ex, ey⟩ := exec
    rw [ex, ey]
    exact any_sound (fun a _ => hg a) F
  case whole =>
    obtain ⟨G, ex, ey⟩ := exec
    rw [ex, ey]
    have hrow : ∀ k ∈ List.range c.row.length, Holds (c.row.getD k .mixed) (inp k).1 (inp k).2 := fun k _ => hin k
    have := any_sound (args := List.range c.row.length) (x := fun k => (inp k).1) (y := fun k => (inp k).2) hrow G
    have e : (List.range c.row.length).map (fun k => c.row.getD k .mixed) = c.row := by
      apply List.ext_getElem
      · simp
      · intro i _ h
        simp [h]
    rwa [e] at this

theorem facts_size (c : Ctx) (ns : List Node) : (facts c ns).size = ns.length := by
  induction ns using List.reverseRecOn with
  | nil => rfl
  | append_singleton xs x ih =>
    simp [facts, List.foldl_append] at ih ⊢
    exact ih

theorem facts_sound {c : Ctx} {inp : ℕ → Val × Val} {ns : List Node} {x y : ℕ → Val}
    (hin : ∀ k, Holds (c.row.getD k .mixed) (inp k).1 (inp k).2) (h : Executes c inp ns x y) :
    Models (facts c ns) x y := by
  induction ns using List.reverseRecOn with
  | nil => intro i; simp [facts, at_, Holds]
  | append_singleton xs n ih =>
    have prev := ih (fun l a r eq => h l a (r ++ [n]) (by simp [eq]))
    have eq : facts c (xs ++ [n]) = (facts c xs).push (transfer c (facts c xs) n) := by
      simp [facts, List.foldl_append]
    intro i
    rw [eq, at_, Array.getElem?_push]
    split
    · rename_i e
      subst e
      have ex := h xs n [] rfl
      rw [← facts_size c xs] at ex
      exact transfer_sound hin prev ex
    · exact prev i

/-- **The flip parity is sound**: if each input's two values (before and under a key's flip) relate as its row
    parity says, and every node obeys its instruction's law, the output's two values relate as `output` says. -/
theorem output_sound {c : Ctx} {inp : ℕ → Val × Val} {ns : List Node} {x y : ℕ → Val}
    (hin : ∀ k, Holds (c.row.getD k .mixed) (inp k).1 (inp k).2) (h : Executes c inp ns x y) :
    Holds (output c ns) (x (ns.length - 1)) (y (ns.length - 1)) :=
  facts_sound hin h _

/-- **A free slot is read one way throughout**: `choose` is the output's parity with slot `k` fixed or with it
    flipped, sound under that reading for every run whose inputs relate as that row says. -/
theorem choose_sound (c : Ctx) (k : ℕ) (ns : List Node) : ∃ p, (p = .even ∨ p = .odd) ∧
    ∀ {inp : ℕ → Val × Val} {x y : ℕ → Val}, (∀ j, Holds ((c.row.set k p).getD j .mixed) (inp j).1 (inp j).2) →
      Executes { c with row := c.row.set k p } inp ns x y →
      Holds (choose c k ns) (x (ns.length - 1)) (y (ns.length - 1)) := by
  unfold choose
  dsimp only
  split
  · exact ⟨.even, Or.inl rfl, fun hin h => output_sound hin h⟩
  · exact ⟨.odd, Or.inr rfl, fun hin h => output_sound hin h⟩

end TensorEngine.Core.Flip
