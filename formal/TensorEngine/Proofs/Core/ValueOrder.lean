/- Semantics of the finite-real instruction DAG. Two executions (possibly different weights,
   inputs and moving buffers) and an arbitrary affine slice at fixed draw. Tensor coordinates
   not used by a node are ignored. As in ScalarAffine the layout supplies linear maps, not
   an assertion that the composite is affine. G is the explicit genericity premise, needed
   ONLY to turn first into a nonzero variation. -/
import TensorEngine.Core.ValueOrder
import TensorEngine.Proofs.Core.ScalarJet
import Mathlib.LinearAlgebra.BilinearMap
import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.Module.Pi
import Mathlib.Algebra.BigOperators.GroupWithZero.Finset

namespace TensorEngine.Core.ValueOrder

abbrev Tensor := (Nat → Nat) → ℝ
abbrev Val (X : Type) := Sum Bool X → Tensor
variable {X : Type} [AddCommGroup X] [Module ℝ X]

structure Slice (X : Type) where
  a : X
  b : X
  generic : Prop

abbrev start (v : Val X) := v (.inl false)
abbrev finish (v : Val X) := v (.inl true)
def Flat (v : Val X) := ∀ x : X, v (.inr x) = v (.inr 0)
def Affine (v : Val X) := ∃ L : X →ₗ[ℝ] Tensor, ∀ x, v (.inr x) = L x + v (.inr 0)
def Diff (s : Slice X) (v : Val X) := v (.inr s.a) ≠ v (.inr s.b)

def Shape (s : Slice X) (d : Degree) (v : Val X) : Prop :=
  (d = .fixed → Flat v) ∧ (d ≠ .other → Affine v) ∧ (d = .first → s.generic → Diff s v)

variable {s : Slice X} {v w u : Val X} {a b : Fact}

theorem flat_shape (h : Flat v) : Shape s .fixed v :=
  ⟨fun _ => h, fun _ => ⟨0, fun x => by simpa using h x⟩, by simp⟩

def Held (v : Val X) := Flat v ∧ start v = finish v
def Positive (v : Val X) := Held v ∧ ∀ e c, 0 < v e c

structure Holds (s : Slice X) (a : Fact) (v : Val X) : Prop where
  step : Scalar.Sound a.jet (start v) (finish v) 0 0
  shape : Shape s a.degree v
  pos : ∀ _ : a.positive, Positive v
  visible : ∀ k, a.visible = some k → ∀ e c, c k = 0 → v e c ≠ 0
  vanishes : ∀ k, a.vanishes = some k → ∀ c, c k = 0 → start v c = 0

/-- Linear maps include picks, broadcasts, reductions, permutations and the identity
    (also Stop and one-step Fold). Padding contributes the fixed offset. -/
def MapLaw (s : Slice X) (q : Rat) (v u : Val X) :=
  ∃ (L : Tensor →ₗ[ℝ] Tensor) (z : Tensor), (q = 0 → z = 0) ∧
    (∀ e, u e = L (v e) + z) ∧
    (s.generic → Diff s v → L (v (.inr s.a) - v (.inr s.b)) ≠ 0)

def AddLaw (s : Slice X) (v w u : Val X) :=
  ∃ L M : Tensor →ₗ[ℝ] Tensor, (∀ e, u e = L (v e) + M (w e)) ∧
    (s.generic → Diff s v ∨ Diff s w →
      L (v (.inr s.a) - v (.inr s.b)) + M (w (.inr s.a) - w (.inr s.b)) ≠ 0)

def MulLaw (s : Slice X) (v w u : Val X) :=
  ∃ B : Tensor →ₗ[ℝ] Tensor →ₗ[ℝ] Tensor, (∀ e, u e = B (v e) (w e)) ∧
    (s.generic → Diff s v → B (v (.inr s.a) - v (.inr s.b)) (w (.inr 0)) ≠ 0) ∧
    (s.generic → Diff s w → B (v (.inr 0)) (w (.inr s.a) - w (.inr s.b)) ≠ 0)

def Source (s : Slice X) (p : Port) (v : Val X) :=
  (p.now → start v = 0) ∧ (p.later → finish v = 0) ∧ (p.moved = false → start v = finish v) ∧
  (p.active → Affine v ∧ (s.generic → Diff s v)) ∧ (p.active = false → Flat v)

def Law (s : Slice X) (ps : Array Port) (f : Nat → Val X) (k : Nat) : Node → Prop
  | .source i => ∀ p, ps[i]? = some p → (p.hidden = "_" ∨ p.hidden = "zero") → Source s p (f k)
  | .literal q => Held (f k) ∧ (q = 0 → ∀ e, f k e = 0) ∧ (0 < q → Positive (f k))
  | .leaf m => Flat (f k) ∧ (m = false → start (f k) = finish (f k))
  | .size => Positive (f k)
  | .le i j => Held (f k) ∧ ∀ e c, f k e c = if c i ≤ c j then 1 else 0
  | .linear i q => MapLaw s q (f i) (f k)
  | .sum i j => AddLaw s (f i) (f j) (f k)
  | .mul i j => MulLaw s (f i) (f j) (f k)
  | .select c i j => (Held (f c) → AddLaw s (f i) (f j) (f k)) ∧
      ∀ e l, f c e l ≠ 0 → f k e l = f i e l
  | .prod axis i => ∃ n : Nat, ∀ e c,
      f k e c = ∏ r ∈ Finset.range (n+1), f i e (Function.update c axis r)
  | .unary i => ∃ g : Tensor → Tensor, ∀ e, f k e = g (f i e)
  | .div i j | .pow j i => Positive (f j) → ∃ g : Tensor → Tensor → Tensor, ∀ e, f k e = g (f i e) (f j e)
  | .unknown => True

theorem leaf {m : Bool} (h : Flat v) (eq : m = false → start v = finish v) :
    Holds s (constant false m) v :=
  ⟨⟨by simp [constant], by simp [constant], fun p => eq (by simpa [constant] using p), fun _ => rfl⟩,
   flat_shape h, by simp [constant], by simp [constant], by simp [constant]⟩

theorem mapped {q : Rat} (h : Holds s a v) (law : MapLaw s q v u) :
    Holds s { jet := a.jet.map (q == 0), degree := a.degree } u := by
  obtain ⟨L,z,hz,rfl',nonzero⟩ := law
  have eq : u = fun e => L (v e) + z := funext rfl'
  subst u
  refine ⟨h.step.map (fun x => L x + z) (fun _ => 0) (by simpa using hz) rfl, ⟨?_,?_,?_⟩,
    by simp, by simp, by simp⟩
  · intro d x
    simp [h.shape.1 d x]
  · intro d
    obtain ⟨M,hm⟩ := h.shape.2.1 d
    exact ⟨L.comp M, fun x => by simp [hm x, add_assoc]⟩
  · intro d g eq
    apply nonzero g (h.shape.2.2 d g)
    rw [map_sub, sub_eq_zero]
    exact add_right_cancel eq

theorem added (h : Holds s a v) (t : Holds s b w) (law : AddLaw s v w u) :
    Holds s (add a b) u := by
  obtain ⟨L,M,eq,nz⟩ := law
  have : u = fun e => L (v e) + M (w e) := funext eq
  subst u
  refine ⟨h.step.join t.step (fun x y => L x + M y) (fun _ _ => 0) (by simp) rfl, ⟨?_,?_,?_⟩,
    by simp [add], by simp [add], by simp [add]⟩
  · intro d x
    have e : a.degree = .fixed ∧ b.degree = .fixed := by
      change a.degree.plus b.degree = .fixed at d
      revert d
      cases a.degree <;> cases b.degree <;> decide
    simp [h.shape.1 e.1 x, t.shape.1 e.2 x]
  · intro d
    have e : a.degree ≠ .other ∧ b.degree ≠ .other := by
      change a.degree.plus b.degree ≠ .other at d
      revert d
      cases a.degree <;> cases b.degree <;> decide
    obtain ⟨P,hp⟩ := h.shape.2.1 e.1
    obtain ⟨Q,hq⟩ := t.shape.2.1 e.2
    exact ⟨L.comp P + M.comp Q, fun x => by simp [hp x, hq x, add_add_add_comm]⟩
  · intro d g bad
    have e : a.degree = .first ∨ b.degree = .first := by
      change a.degree.plus b.degree = .first at d
      revert d
      cases a.degree <;> cases b.degree <;> decide
    apply nz g (e.imp (fun p => h.shape.2.2 p g) (fun p => t.shape.2.2 p g))
    rw [map_sub, map_sub, sub_add_sub_comm, sub_eq_zero]
    exact bad

theorem multiplied (h : Holds s a v) (t : Holds s b w) (law : MulLaw s v w u) :
    Holds s { jet := a.jet.bilinear b.jet, degree := a.degree.times b.degree } u := by
  obtain ⟨B,eq,left,right⟩ := law
  have : u = fun e => B (v e) (w e) := funext eq
  subst u
  refine ⟨?_,?_,by simp, by simp, by simp⟩
  · simpa only [map_zero, LinearMap.zero_apply, add_zero] using
      h.step.bilinear t.step (fun x y => B x y) (by simp) (by simp)
  · change Shape s (a.degree.times b.degree) _
    by_cases av : a.degree = .fixed
    · have deg : a.degree.times b.degree = b.degree := by
        rw [av]
        rfl
      rw [deg]
      refine ⟨fun d x => by simp [h.shape.1 av x, t.shape.1 d x], ?_, ?_⟩
      · intro d
        obtain ⟨L,hl⟩ := t.shape.2.1 d
        exact ⟨(B (v (.inr 0))).comp L, fun x => by simp [h.shape.1 av x, hl x]⟩
      · intro d g bad
        apply right g (t.shape.2.2 d g)
        rw [map_sub, sub_eq_zero]
        simpa [h.shape.1 av s.a, h.shape.1 av s.b] using bad
    by_cases bw : b.degree = .fixed
    · have deg : a.degree.times b.degree = a.degree := by
        rw [bw]
        cases a.degree <;> rfl
      rw [deg]
      refine ⟨fun d => (av d).elim, ?_, ?_⟩
      · intro d
        obtain ⟨L,hl⟩ := h.shape.2.1 d
        exact ⟨(B.flip (w (.inr 0))).comp L, fun x => by simp [t.shape.1 bw x, hl x]⟩
      · intro d g bad
        apply left g (h.shape.2.2 d g)
        rw [map_sub, LinearMap.sub_apply, sub_eq_zero]
        simpa [t.shape.1 bw s.a, t.shape.1 bw s.b] using bad
    have deg : a.degree.times b.degree = .other := by
      revert av bw
      cases a.degree <;> cases b.degree <;> decide
    simp [deg, Shape]

theorem held (h : Holds s a v) (d : a.degree = .fixed) (e : a.jet.same) : Held v :=
  ⟨h.shape.1 d, h.step.same e⟩

theorem fixedBinary (h : Holds s a v) (t : Holds s b w)
    (d : a.degree = .fixed) (e : a.jet.same) (pos : b.positive)
    (law : Positive w → ∃ g : Tensor → Tensor → Tensor, ∀ i, u i = g (v i) (w i)) :
    Holds s (constant false) u := by
  obtain ⟨g,eq⟩ := law (t.pos pos)
  obtain ⟨hv,ev⟩ := held h d e
  obtain ⟨hw,ew⟩ := (t.pos pos).1
  apply leaf
  · intro x
    rw [eq, hv, hw, eq]
  · intro _
    unfold start finish at *
    rw [eq, ev, ew, eq]

theorem selected {c : Val X} {r : Fact} (hc : Holds s r c) (h : Holds s a v) (t : Holds s b w)
    (law : AddLaw s v w u) (yes : ∀ e l, c e l ≠ 0 → u e l = v e l) :
    Holds s { add a b with vanishes := if a.jet.now then r.visible else none } u := by
  have H := added h t law
  refine ⟨H.step,H.shape,H.pos,H.visible,?_⟩
  intro k hk l hl
  change (if a.jet.now then r.visible else none) = some k at hk
  split at hk
  · rename_i hn
    rw [start, yes _ _ (hc.visible k hk _ l hl)]
    exact congrFun (h.step.now hn) l
  · contradiction

theorem product (h : Holds s a v) (k n : Nat)
    (eq : ∀ e c, u e c = ∏ r ∈ Finset.range (n+1), v e (Function.update c k r)) :
    Holds s { jet := { now := a.vanishes == some k, same := a.jet.same }, degree := .other } u := by
  refine ⟨⟨?_, by simp, ?_, fun _ => rfl⟩, by simp [Shape], by simp, by simp, by simp⟩
  · intro hk
    funext c
    rw [start, eq]
    apply Finset.prod_eq_zero (i := 0) (Finset.mem_range.mpr (Nat.zero_lt_succ n))
    exact h.vanishes k (by simpa using hk) _ (by simp)
  · intro hs
    have H := h.step.same hs
    unfold start finish at *
    funext c
    rw [eq, eq, H]

variable {ps : Array Port} {f : Nat → Val X}

theorem transfer_sound {st : Array (Option Fact)} {n : Node}
    (prev : ∀ i b, st[i]?.join = some b → Holds s b (f i))
    (law : Law s ps f st.size n) (ok : transfer ps st n = some a) : Holds s a (f st.size) := by
  cases n <;> simp only [Law] at law <;> simp [transfer, Option.bind_eq_some_iff, guard] at ok
  case source i =>
    obtain ⟨p,hp,domain,rfl⟩ := ok
    obtain ⟨x,y,z,act,fix⟩ := law p hp (or_iff_not_imp_left.mpr domain)
    refine ⟨⟨x,y,fun e => z (by simpa using e),fun _ => rfl⟩,?_,by simp,by simp,by simp⟩
    cases ea : p.active
    · exact flat_shape (fix ea)
    · exact ⟨by simp, fun _ => (act ea).1, fun _ => (act ea).2⟩
  case literal q =>
    subst a
    exact ⟨⟨fun h => law.2.1 (by simpa [constant] using h) _,
      fun h => law.2.1 (by simpa [constant] using h) _, fun _ => law.1.2, fun _ => rfl⟩,
      flat_shape law.1.1, fun p => law.2.2 (by simpa using p), by simp [constant], by simp [constant]⟩
  case leaf =>
    subst a
    exact leaf law.1 law.2
  case size =>
    subst a
    exact ⟨(leaf (s := s) (m := false) law.1.1 (fun _ => law.1.2)).step, flat_shape law.1.1,
      fun _ => law, by simp [constant], by simp [constant]⟩
  case le i j =>
    subst a
    refine ⟨(leaf (s := s) (m := false) law.1.1 (fun _ => law.1.2)).step, flat_shape law.1.1,
      by simp [constant], ?_, by simp [constant]⟩
    intro k hk e c hc
    obtain rfl : i = k := by simpa using hk
    simp [law.2, hc]
  case linear =>
    obtain ⟨_,h,rfl⟩ := ok
    exact mapped (prev _ _ h) law
  case sum =>
    obtain ⟨_,h,_,t,rfl⟩ := ok
    exact added (prev _ _ h) (prev _ _ t) law
  case mul =>
    obtain ⟨_,h,_,t,rfl⟩ := ok
    exact multiplied (prev _ _ h) (prev _ _ t) law
  case prod =>
    obtain ⟨_,h,rfl⟩ := ok
    obtain ⟨n,eq⟩ := law
    exact product (prev _ _ h) _ n eq

  case select =>
    obtain ⟨_,hc,⟨d,e⟩,_,h,_,t,rfl⟩ := ok
    have H := prev _ _ hc
    exact selected H (prev _ _ h) (prev _ _ t) (law.1 (held H d e)) law.2
  case unary =>
    obtain ⟨_,h,⟨d,e⟩,rfl⟩ := ok
    obtain ⟨hv,ev⟩ := held (prev _ _ h) d e
    obtain ⟨g,eq⟩ := law
    apply leaf
    · intro x
      rw [eq, hv, eq]
    · intro _
      unfold start finish at *
      rw [eq, ev, eq]
  all_goals
    obtain ⟨_,h,_,t,⟨d,e,p⟩,rfl⟩ := ok
    exact fixedBinary (prev _ _ h) (prev _ _ t) d e p law

def Laws (s : Slice X) (ps : Array Port) (f : Nat → Val X) (ns : List Node) :=
  ∀ l n r, ns = l ++ n :: r → Law s ps f l.length n

theorem sweep_sound {ns : List Node} (laws : Laws s ps f ns) :
    (sweep ps ns).size = ns.length ∧ ∀ i c, (sweep ps ns)[i]?.join = some c → Holds s c (f i) := by
  induction ns using List.reverseRecOn with
  | nil => simp [sweep]
  | append_singleton pre n ih =>
    obtain ⟨len,prev⟩ := ih (fun l a r eq => laws l a (r ++ [n]) (by simp [eq]))
    have eq : sweep ps (pre ++ [n]) = (sweep ps pre).push (transfer ps (sweep ps pre) n) := by
      simp [sweep, List.foldl_append]
    rw [eq]
    refine ⟨by simp [len], ?_⟩
    intro i c
    rw [Array.getElem?_push]
    split
    · subst i
      apply transfer_sound prev
      rw [len]
      exact laws pre n [] rfl
    · exact prev _ _

/-- At the actual output, not a chosen ancestor: finite zero, equality, affine slice and
    independence; on the generic stratum a nonzero first coefficient on the line a → b. -/
theorem read_sound {ns : List Node} (laws : Laws s ps f ns) (ok : read ps ns = some a) :
    let y := f (ns.length - 1)
    (a.jet.now → ∀ c, start y c = 0) ∧ (a.jet.same → start y = finish y) ∧
    (a.degree ≠ .other → Affine y) ∧ (a.degree = .fixed → ∀ x z, y (.inr x) = y (.inr z)) ∧
    (a.degree = .first → s.generic → ∃ d : Tensor, d ≠ 0 ∧
      ∀ t : ℝ, y (.inr (s.a + t • (s.b - s.a))) = y (.inr s.a) + t • d) := by
  obtain ⟨len,all⟩ := sweep_sound laws
  rw [read, Array.back?_eq_getElem?, len] at ok
  have H := all _ _ ok
  refine ⟨fun p c => congrFun (H.step.now p) c, H.step.same, H.shape.2.1, ?_, ?_⟩
  · intro p x z
    exact (H.shape.1 p x).trans (H.shape.1 p z).symm
  · intro p g
    obtain ⟨L,eq⟩ := H.shape.2.1 (by simp [p])
    refine ⟨L (s.b - s.a), ?_, fun t => ?_⟩
    · rw [map_sub, sub_ne_zero]
      intro h
      apply H.shape.2.2 p g
      rw [eq s.a, eq s.b, h]
    · rw [eq, eq s.a, map_add, map_smul, add_right_comm]

#print axioms read_sound
end TensorEngine.Core.ValueOrder
