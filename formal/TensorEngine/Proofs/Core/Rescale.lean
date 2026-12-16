/- Soundness of the rescaling decision (`Core/Rescale.lean`, the `scalar.rescale` reply `Primitive.rescaling` reads).

   Two executions of a program at once, one per `Pair` field: `x` as run, `y` with each slot s (an input, the
   parameter) multiplied by exp ℓ_s. Each node is a kernel of the law its `Rule` names (`Step`): a sum is positively
   homogeneous of degree one in its operands jointly, a product in each, a top-k indicator invariant, an entrywise
   power p of degree p, a function not known homogeneous only deterministic. A floor node is its floored operand in the
   eps-free reading (`erased`), else the kernel itself. A loop's state starts at zero.
   `rescale_erased`: in the eps-free reading the output scales by exp (deg · ℓ) wherever the ties vanish.
   `rescale_exact`: so does the kernel's output where, besides, every premise form vanishes. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import TensorEngine.Core.Rescale

namespace TensorEngine.Core.Rescale

open Scalar

/-- f · ℓ over `dim` coordinates. -/
noncomputable def dot (dim : Nat) (f : Form) (ℓ : Nat → ℝ) : ℝ :=
  ∑ i ∈ Finset.range dim, ((f.get i : ℚ) : ℝ) * ℓ i

theorem get_range {dim i : Nat} (h : i < dim) (F : Nat → Rat) : Form.get ((List.range dim).map F) i = F i := by
  simp [Form.get, h]

theorem dot_lin (dim : Nat) (a : Rat) (f : Form) (b : Rat) (g : Form) (ℓ : Nat → ℝ) :
    dot dim (lin dim a f b g) ℓ = a * dot dim f ℓ + b * dot dim g ℓ := by
  unfold dot
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [lin, get_range (Finset.mem_range.mp hi)]
  push_cast
  ring

theorem dot_unit {dim i : Nat} (h : i < dim) (ℓ : Nat → ℝ) : dot dim (unit dim i) ℓ = ℓ i := by
  unfold dot
  rw [Finset.sum_eq_single i]
  · rw [unit, get_range h]
    simp
  · intro j hj ne
    rw [unit, get_range (Finset.mem_range.mp hj)]
    simp [ne]
  · intro hi
    exact absurd (Finset.mem_range.mpr h) hi

theorem dot_nil (dim : Nat) (ℓ : Nat → ℝ) : dot dim (nil dim) ℓ = 0 := by
  unfold dot
  refine Finset.sum_eq_zero fun i hi => ?_
  rw [nil, get_range (Finset.mem_range.mp hi)]
  simp

theorem dot_subst {dim st : Nat} (h : st < dim) (s c : Form) (ℓ : Nat → ℝ) :
    dot dim (subst dim st s c) ℓ = dot dim c (Function.update ℓ st (dot dim s ℓ)) := by
  rw [subst, dot_lin]
  generalize dot dim s ℓ = r
  unfold dot
  have key : ∀ i ∈ Finset.range dim, ((c.get i : ℚ) : ℝ) * Function.update ℓ st r i =
      ((((drop dim st c).get i : ℚ) : ℝ) * ℓ i) + if i = st then ((c.get st : ℚ) : ℝ) * r else 0 := by
    intro i hi
    rw [drop, get_range (Finset.mem_range.mp hi)]
    by_cases e : i = st
    · subst e
      simp
    · simp [e, Function.update_of_ne e]
  rw [Finset.sum_congr rfl key, Finset.sum_add_distrib, Finset.sum_ite_eq' (Finset.range dim) st,
    if_pos (Finset.mem_range.mpr h)]
  push_cast
  ring

theorem dot_reduce {dim : Nat} {basis : List (Nat × Form)} {ℓ : Nat → ℝ} (h : ∀ r ∈ basis, dot dim r.2 ℓ = 0)
    (f : Form) : dot dim (reduce dim basis f) ℓ = dot dim f ℓ := by
  induction basis generalizing f with
  | nil => rfl
  | cons r rs ih =>
    change dot dim (reduce dim rs (lin dim 1 f (-(f.get r.1)) r.2)) ℓ = _
    rw [ih (fun q hq => h q (List.mem_cons_of_mem _ hq)), dot_lin, h r List.mem_cons_self]
    ring

theorem dot_zeros {dim : Nat} {f : Form} (h : f.all (· == 0)) (ℓ : Nat → ℝ) : dot dim f ℓ = 0 := by
  unfold dot
  refine Finset.sum_eq_zero fun i _ => ?_
  have : f.get i = 0 := by
    unfold Form.get
    rw [List.getD_eq_getElem?_getD]
    cases e : f[i]? with
    | none => rfl
    | some a =>
      have := List.all_eq_true.mp h a (List.mem_of_getElem? e)
      simpa using this
  simp [this]

variable {V : Type} [AddCommGroup V] [Module ℝ V]

/-- A node's value as run (`x`) and with the slots rescaled (`y`). -/
structure Pair (V : Type) where
  x : V
  y : V

def Holds (dim : Nat) (ℓ : Nat → ℝ) : Val → Pair V → Prop
  | .zero, p => p.x = 0 ∧ p.y = 0
  | .form f, p => p.y = Real.exp (dot dim f ℓ) • p.x
  | .top, _ => True

/-- Positively homogeneous of degree one in its operands jointly. -/
def Joint (f : List V → V) : Prop := ∀ c : ℝ, 0 < c → ∀ us, f (us.map (c • ·)) = c • f us

/-- Positively homogeneous of degree one in each operand, zero at a zero operand. -/
def Multi (f : List V → V) : Prop :=
  (∀ us, (0 : V) ∈ us → f us = 0) ∧
  ∀ (cs : List ℝ) us, cs.length = us.length → (∀ c ∈ cs, 0 < c) → f (List.zipWith (· • ·) cs us) = cs.prod • f us

/-- Positively homogeneous of degree p. -/
def Power (p : ℝ) (f : V → V) : Prop := ∀ c : ℝ, 0 < c → ∀ u, f (c • u) = c ^ p • f u

def Invariant (f : V → V) : Prop := ∀ c : ℝ, 0 < c → ∀ u, f (c • u) = f u

/-- Degree one in its branches jointly at a fixed condition. -/
def Select (f : V → V → V → V) : Prop := ∀ c : ℝ, 0 < c → ∀ g a b, f g (c • a) (c • b) = c • f g a b

/-- Node `k`'s kernel law, its operands read from `v`; `erased`: the eps-free reading of floors. -/
def Step (env : Env) (ℓ : Nat → ℝ) (erased : Bool) (state : Pair V) (v : Nat → Pair V) (k : Nat) (n : Node) : Prop :=
  let a := fun (i : Nat) => v (n.args.getD i k)
  let xs := n.args.map fun i => (v i).x
  let ys := n.args.map fun i => (v i).y
  let z := v k
  match classify env k n with
  | .slot i => z.y = Real.exp (ℓ i) • z.x
  | .fixed => z.y = z.x
  | .zero => z.x = 0 ∧ z.y = 0
  | .invariant => ∃ f, Invariant f ∧ z.x = f (a 0).x ∧ z.y = f (a 0).y
  | .state => z = state
  | .joint => ∃ f, Joint f ∧ z.x = f xs ∧ z.y = f ys
  | .select => ∃ f, Select f ∧ z.x = f (a 0).x (a 1).x (a 2).x ∧ z.y = f (a 0).y (a 1).y (a 2).y
  | .product => ∃ f, Multi f ∧ z.x = f xs ∧ z.y = f ys
  | .square => ∃ f, Multi f ∧ z.x = f [(a 0).x, (a 0).x] ∧ z.y = f [(a 0).y, (a 0).y]
  | .quotient => ∃ f g, Multi f ∧ Power (-1) g ∧ z.x = f [(a 0).x, g (a 1).x] ∧ z.y = f [(a 0).y, g (a 1).y]
  | .power p => ∃ f, Power p f ∧ z.x = f (a 0).x ∧ z.y = f (a 0).y
  | .floor m summed => if erased then z = v m else
      if summed then ∃ f, Joint f ∧ z.x = f xs ∧ z.y = f ys else ∃ f : List V → V, z.x = f xs ∧ z.y = f ys
  | .pinned => ∃ f : List V → V, z.x = f xs ∧ z.y = f ys
  | .loop => False

section Laws

variable {dim : Nat} {ℓ : Nat → ℝ}

theorem holds_fixed {p : Pair V} (h : p.y = p.x) : Holds dim ℓ (.form (nil dim)) p := by
  simp [Holds, dot_nil, h]

/-- A value held fixed by its forms vanishing. -/
theorem fixed_of {val : Val} {p : Pair V} (h : Holds dim ℓ val p) (top : val.isTop = false)
    (zero : ∀ f, val = .form f → dot dim f ℓ = 0) : p.y = p.x := by
  cases val with
  | zero => rw [h.1, h.2]
  | form f => rw [h, zero f rfl, Real.exp_zero, one_smul]
  | top => simp [Val.isTop] at top

theorem forms_mem {vs : List Val} {f : Form} : f ∈ forms vs ↔ Val.form f ∈ vs := by
  unfold forms
  simp only [List.mem_filterMap]
  constructor
  · rintro ⟨v, hv, e⟩
    cases v <;> simp_all
  · intro h
    exact ⟨_, h, rfl⟩

theorem not_top {vs : List Val} (h : hasTop vs = false) {v : Val} (hv : v ∈ vs) : v.isTop = false := by
  unfold hasTop at h
  exact Bool.eq_false_iff.mpr fun e => by simp [List.any_eq_false.mp h v hv] at e

/-- Operands pinned (`pins`): each pair unchanged. -/
theorem pinned_pairs {ps : List (Val × Pair V)} (h : ∀ q ∈ ps, Holds dim ℓ q.1 q.2)
    (top : hasTop (ps.map Prod.fst) = false) (ties : ∀ c ∈ forms (ps.map Prod.fst), dot dim c ℓ = 0) :
    ps.map (·.2.y) = ps.map (·.2.x) := by
  refine List.map_congr_left fun q hq => fixed_of (h q hq) (not_top top (List.mem_map_of_mem hq)) fun f e => ?_
  exact ties f (forms_mem.mpr (e ▸ List.mem_map_of_mem hq))

/-- Operands scaling alike (`joint`): all zero, or each scaled by exp of the result's form. -/
theorem joint_pairs {ps : List (Val × Pair V)} (h : ∀ q ∈ ps, Holds dim ℓ q.1 q.2)
    (ties : ∀ c ∈ (joint dim (ps.map Prod.fst)).ties, dot dim c ℓ = 0) :
    match (joint dim (ps.map Prod.fst)).val with
    | .zero => ∀ q ∈ ps, q.2.x = 0 ∧ q.2.y = 0
    | .form f => ∀ q ∈ ps, q.2.y = Real.exp (dot dim f ℓ) • q.2.x
    | .top => True := by
  unfold joint at ties ⊢
  cases top : hasTop (ps.map Prod.fst)
  case true => simp only [top, ite_true]
  simp only [top, Bool.false_eq_true, ite_false] at ties ⊢
  cases e : forms (ps.map Prod.fst) with
  | nil =>
    simp only
    intro q hq
    have hq' := h q hq
    cases e' : q.1 with
    | zero => rw [e'] at hq'; exact hq'
    | form g => exact absurd (e ▸ forms_mem.mpr (e' ▸ List.mem_map_of_mem hq)) List.not_mem_nil
    | top => exact absurd (e' ▸ not_top top (List.mem_map_of_mem hq)) (by simp [Val.isTop])
  | cons f gs =>
    simp only [e] at ties
    simp only
    intro q hq
    have hq' := h q hq
    cases e' : q.1 with
    | zero => rw [e'] at hq'; simp [hq'.1, hq'.2]
    | form g =>
      rw [e'] at hq'
      have mem : g ∈ f :: gs := e ▸ forms_mem.mpr (e' ▸ List.mem_map_of_mem hq)
      rcases List.mem_cons.mp mem with rfl | mem
      · exact hq'
      · have := ties _ (List.mem_map_of_mem mem)
        rw [dot_lin] at this
        rw [hq', show dot dim g ℓ = dot dim f ℓ by push_cast at this; linarith]
    | top => exact absurd (e' ▸ not_top top (List.mem_map_of_mem hq)) (by simp [Val.isTop])

theorem joint_zero {f : List V → V} (hf : Joint f) {us : List V} (h : ∀ u ∈ us, u = 0) : f us = 0 := by
  have e := hf 2 two_pos us
  rw [List.map_congr_left (fun u hu => by rw [h u hu, smul_zero] : ∀ u ∈ us, (2 : ℝ) • u = u), List.map_id'] at e
  have : (2 - 1 : ℝ) • f us = 0 := by rw [sub_smul, one_smul, ← e, sub_self]
  simpa using this

theorem select_zero {f : V → V → V → V} (hf : Select f) (g : V) : f g 0 0 = 0 := by
  have e := hf 2 two_pos g 0 0
  rw [smul_zero] at e
  have : (2 - 1 : ℝ) • f g 0 0 = 0 := by rw [sub_smul, one_smul, ← e, sub_self]
  simpa using this

theorem power_holds {p : ℚ} {f : V → V} (hf : Power (p : ℝ) f) {val : Val} {u : Pair V}
    (h : Holds dim ℓ val u) : Holds dim ℓ (power dim p val) ⟨f u.x, f u.y⟩ := by
  cases val with
  | zero =>
    obtain ⟨hx, hy⟩ := h
    simp only [power, hx, hy]
    split
    · rename_i pos
      have e := hf 2 two_pos 0
      rw [smul_zero] at e
      have lt : (1 : ℝ) < 2 ^ (p : ℝ) := Real.one_lt_rpow (by norm_num) (by exact_mod_cast pos)
      have : ((2 : ℝ) ^ (p : ℝ) - 1) • f 0 = 0 := by rw [sub_smul, one_smul, ← e, sub_self]
      have z := (smul_eq_zero.mp this).resolve_left (by linarith)
      exact ⟨z, z⟩
    · exact holds_fixed rfl
  | form g =>
    simp only [power, Holds] at h ⊢
    rw [h, hf _ (Real.exp_pos _), ← Real.exp_mul, dot_lin]
    congr 2
    ring
  | top => trivial

/-- A product (`product`) of pairs under a `Multi` kernel. -/
theorem product_holds {ps : List (Val × Pair V)} (h : ∀ q ∈ ps, Holds dim ℓ q.1 q.2) {f : List V → V}
    (hf : Multi f) : Holds dim ℓ (product dim (ps.map Prod.fst)) ⟨f (ps.map (·.2.x)), f (ps.map (·.2.y))⟩ := by
  unfold product
  split
  · rename_i hz
    obtain ⟨q, hq, e⟩ := List.any_eq_true.mp hz
    obtain ⟨q', hq', rfl⟩ := List.mem_map.mp hq
    cases e' : q'.1 <;> rw [e'] at e <;> simp at e
    have := h q' hq'
    rw [e'] at this
    exact ⟨hf.1 _ (List.mem_map.mpr ⟨q', hq', this.1⟩), hf.1 _ (List.mem_map.mpr ⟨q', hq', this.2⟩)⟩
  split
  · trivial
  rename_i hz top
  simp only [Bool.not_eq_true] at hz top
  -- every operand is a form: y = exp (dot g) x
  have formOf : ∀ q ∈ ps, ∃ g, q.1 = .form g := fun q hq => by
    cases e : q.1 with
    | zero => exact absurd (List.any_eq_true.mpr ⟨_, List.mem_map_of_mem hq, by simp [e]⟩) (by simp [hz])
    | form g => exact ⟨g, rfl⟩
    | top => exact absurd (e ▸ not_top top (List.mem_map_of_mem hq)) (by simp [Val.isTop])
  let cs := ps.map fun q => Real.exp (match q.1 with | .form g => dot dim g ℓ | _ => 0)
  have ys : ps.map (·.2.y) = List.zipWith (· • ·) cs (ps.map (·.2.x)) := by
    simp only [cs, List.zipWith_map, List.zipWith_self]
    refine List.map_congr_left fun q hq => ?_
    obtain ⟨g, e⟩ := formOf q hq
    have := h q hq
    rw [e] at this ⊢
    exact this
  simp only [Holds]
  rw [ys, hf.2 cs _ (by simp [cs]) (by simp [cs, Real.exp_pos])]
  congr 1
  -- the product of exponentials is the exponential of the summed form
  have sum : ∀ (qs : List (Val × Pair V)) (acc : Form), (∀ q ∈ qs, ∃ g, q.1 = .form g) →
      Real.exp (dot dim acc ℓ) * (qs.map fun q => Real.exp (match q.1 with | .form g => dot dim g ℓ | _ => 0)).prod =
      Real.exp (dot dim ((forms (qs.map Prod.fst)).foldl (lin dim 1 · 1 ·) acc) ℓ) := by
    intro qs
    induction qs with
    | nil => intro acc _; simp [forms]
    | cons q qs ih =>
      intro acc hqs
      obtain ⟨g, e⟩ := hqs q List.mem_cons_self
      have rest := ih (lin dim 1 acc 1 g) fun q hq => hqs q (List.mem_cons_of_mem _ hq)
      simp only [List.map_cons, List.prod_cons, e, forms, List.filterMap_cons, List.foldl_cons] at rest ⊢
      rw [← rest, dot_lin, Real.exp_add, Rat.cast_one, one_mul, one_mul]
      ring
  have := sum ps (nil dim) formOf
  rw [dot_nil, Real.exp_zero, one_mul] at this
  exact this.symm

end Laws

section Transfer

variable {env : Env} {ℓ : Nat → ℝ} {erased : Bool} {state : Pair V} {v : Nat → Pair V} {vals : List Val}
  {n : Node}

theorem pins_holds {dim : Nat} {ps : List (Val × Pair V)} (h : ∀ q ∈ ps, Holds dim ℓ q.1 q.2)
    (ties : ∀ c ∈ (pins dim (ps.map Prod.fst)).ties, dot dim c ℓ = 0) {z : Pair V} {f : List V → V}
    (hx : z.x = f (ps.map (·.2.x))) (hy : z.y = f (ps.map (·.2.y))) :
    Holds dim ℓ (pins dim (ps.map Prod.fst)).val z := by
  unfold pins at ties ⊢
  split
  · trivial
  rename_i top
  simp only [Bool.not_eq_true] at top
  exact holds_fixed (by rw [hx, hy, pinned_pairs h top ties])

theorem joint_holds {dim : Nat} {ps : List (Val × Pair V)} (h : ∀ q ∈ ps, Holds dim ℓ q.1 q.2)
    (ties : ∀ c ∈ (joint dim (ps.map Prod.fst)).ties, dot dim c ℓ = 0) {z : Pair V} {f : List V → V} (hf : Joint f)
    (hx : z.x = f (ps.map (·.2.x))) (hy : z.y = f (ps.map (·.2.y))) :
    Holds dim ℓ (joint dim (ps.map Prod.fst)).val z := by
  have pairs := joint_pairs h ties
  revert pairs
  cases (joint dim (ps.map Prod.fst)).val with
  | zero =>
    intro pairs
    exact ⟨hx ▸ joint_zero hf fun u hu => by
        obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hu; exact (pairs q hq).1,
      hy ▸ joint_zero hf fun u hu => by obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hu; exact (pairs q hq).2⟩
  | form g =>
    intro pairs
    simp only [Holds]
    rw [hy, hx, ← hf _ (Real.exp_pos _), List.map_map]
    exact congrArg f (List.map_congr_left fun q hq => pairs q hq)
  | top => intro; trivial

/-- The operands of `n` as (value, pair). -/
def operands (vals : List Val) (v : Nat → Pair V) (n : Node) : List (Val × Pair V) :=
  n.args.map fun i => (vals.getD i .top, v i)

theorem operands_fst : (operands vals v n).map Prod.fst = n.args.map fun i => vals.getD i .top := by
  simp [operands, List.map_map, Function.comp_def]

theorem operands_x : (operands vals v n).map (·.2.x) = n.args.map fun i => (v i).x := by
  simp [operands, List.map_map, Function.comp_def]

theorem operands_y : (operands vals v n).map (·.2.y) = n.args.map fun i => (v i).y := by
  simp [operands, List.map_map, Function.comp_def]

theorem transfer_holds (prior : ∀ i, Holds env.dim ℓ (vals.getD i .top) (v i))
    (hs : Holds env.dim ℓ (.form (unit env.dim env.state)) state) (hst : env.state < env.dim)
    (slots : ∀ i, classify env vals.length n = .slot i → i < env.dim)
    (step : Step env ℓ erased state v vals.length n)
    (ties : ∀ c ∈ (transfer env vals n).ties, dot env.dim c ℓ = 0)
    (mode : erased = true → env.erase = true)
    (prem : erased = false → ∀ p ∈ (transfer env vals n).premises, dot env.dim p ℓ = 0) :
    Holds env.dim ℓ (transfer env vals n).val (v vals.length) := by
  have ops : ∀ q ∈ operands vals v n, Holds env.dim ℓ q.1 q.2 := by
    intro q hq
    obtain ⟨i, _, rfl⟩ := List.mem_map.mp hq
    exact prior i
  have arg : ∀ i, Holds env.dim ℓ (vals.getD (n.args.getD i vals.length) .top) (v (n.args.getD i vals.length)) :=
    fun i => prior _
  unfold transfer at ties prem ⊢
  unfold Step at step
  simp only at ties prem step ⊢
  revert ties prem step slots
  cases classify env vals.length n with
  | slot i =>
    intro slots step _ _
    simp only [Holds]
    rw [dot_unit (slots i rfl), step]
  | fixed => intro _ step _ _; exact holds_fixed step
  | zero => intro _ step _ _; exact step
  | state => intro _ step _ _; rw [step]; exact hs
  | invariant =>
    intro _ step _ _
    obtain ⟨f, hf, hx, hy⟩ := step
    have a0 := arg 0
    revert a0
    cases vals.getD (n.args.getD 0 vals.length) .top with
    | zero => intro a0; exact holds_fixed (by rw [hx, hy, a0.1, a0.2])
    | form g => intro a0; exact holds_fixed (by rw [hx, hy, a0, hf _ (Real.exp_pos _)])
    | top => intro; trivial
  | joint =>
    intro _ step _ ties
    obtain ⟨f, hf, hx, hy⟩ := step
    rw [← operands_fst (v := v)] at ties ⊢
    exact joint_holds ops ties hf (by rw [operands_x]; exact hx) (by rw [operands_y]; exact hy)
  | pinned =>
    intro _ step _ ties
    obtain ⟨f, hx, hy⟩ := step
    rw [← operands_fst (v := v)] at ties ⊢
    exact pins_holds ops ties (by rw [operands_x]; exact hx) (by rw [operands_y]; exact hy)
  | product =>
    intro _ step _ _
    obtain ⟨f, hf, hx, hy⟩ := step
    have := product_holds ops hf
    rw [operands_fst, operands_x, operands_y, ← hx, ← hy] at this
    exact this
  | square =>
    intro _ step _ _
    obtain ⟨f, hf, hx, hy⟩ := step
    have := product_holds (ps := [(_, _), (_, _)]) (by simp [arg 0]) hf
    simp only [List.map_cons, List.map_nil, ← hx, ← hy] at this
    exact this
  | quotient =>
    intro _ step _ _
    obtain ⟨f, g, hf, hg, hx, hy⟩ := step
    have inv := power_holds (p := -1) (by simpa using hg) (arg 1)
    have := product_holds (ps := [(_, _), (_, _)]) (by simp [arg 0, inv]) hf
    simp only [List.map_cons, List.map_nil, ← hx, ← hy] at this
    exact this
  | power p =>
    intro _ step _ _
    obtain ⟨f, hf, hx, hy⟩ := step
    have := power_holds hf (arg 0)
    rw [← hx, ← hy] at this
    exact this
  | select =>
    intro _ step _ ties
    obtain ⟨f, hf, hx, hy⟩ := step
    split
    · trivial
    rename_i top
    simp only [List.mem_append] at ties
    have g0 : (v (n.args.getD 0 vals.length)).y = (v (n.args.getD 0 vals.length)).x := by
      refine fixed_of (arg 0) (not_top (by simpa using top) List.mem_singleton_self) fun c e => ?_
      exact ties c (Or.inl (by simp [pins, top, forms, e]))
    have pairs := joint_pairs (ps := [(_, v (n.args.getD 1 vals.length)), (_, v (n.args.getD 2 vals.length))])
      (by simp [arg 1, arg 2]) (fun c hc => ties c (Or.inr hc))
    simp only [List.map_cons, List.map_nil] at pairs ⊢
    revert pairs
    cases (joint env.dim [vals.getD (n.args.getD 1 vals.length) .top,
      vals.getD (n.args.getD 2 vals.length) .top]).val with
    | zero =>
      intro pairs
      simp only [List.mem_cons, List.mem_singleton, forall_eq_or_imp, forall_eq, List.not_mem_nil,
        or_false] at pairs
      exact ⟨by rw [hx, pairs.1.1, pairs.2.1, select_zero hf], by rw [hy, pairs.1.2, pairs.2.2, select_zero hf]⟩
    | form c =>
      intro pairs
      simp only [List.mem_cons, List.mem_singleton, forall_eq_or_imp, forall_eq, List.not_mem_nil,
        or_false] at pairs
      simp only [Holds]
      rw [hy, hx, pairs.1, pairs.2, g0, hf _ (Real.exp_pos _)]
    | top => intro; trivial
  | floor m summed =>
    intro _ step prem ties
    cases hmode : env.erase with
    | false =>
      have e : erased = false := by cases erased <;> simp_all
      simp only [hmode, Bool.not_false, ite_true, e] at step ties ⊢
      rw [← operands_fst (v := v)] at ties ⊢
      cases summed with
      | true =>
        obtain ⟨f, hf, hx, hy⟩ := step
        exact joint_holds ops ties hf (by rw [operands_x]; exact hx) (by rw [operands_y]; exact hy)
      | false =>
        obtain ⟨f, hx, hy⟩ := step
        exact pins_holds ops ties (by rw [operands_x]; exact hx) (by rw [operands_y]; exact hy)
    | true =>
      simp only [hmode, Bool.not_true] at step ties prem ⊢
      have am := prior m
      revert am ties prem
      cases vals.getD m .top with
      | top => intros; trivial
      | zero =>
        intro am ties _
        cases erased with
        | true =>
          simp only [ite_true] at step
          rw [← operands_fst (v := v)]
          unfold pins
          split
          · trivial
          · exact holds_fixed (by rw [step, am.1, am.2])
        | false =>
          simp only [Bool.false_eq_true, ite_false] at step
          rw [← operands_fst (v := v)] at ties ⊢
          have det : ∃ f : List V → V, (v vals.length).x = f (n.args.map fun i => (v i).x) ∧
              (v vals.length).y = f (n.args.map fun i => (v i).y) := by
            cases summed <;> simp only [ite_true, Bool.false_eq_true, ite_false] at step
            · exact step
            · obtain ⟨f, _, hx, hy⟩ := step; exact ⟨f, hx, hy⟩
          obtain ⟨f, hx, hy⟩ := det
          exact pins_holds ops ties (by rw [operands_x]; exact hx) (by rw [operands_y]; exact hy)
      | form g =>
        intro am ties prem
        split
        · trivial
        rename_i top
        cases erased with
        | true => simp only [ite_true] at step; rw [step]; exact am
        | false =>
          simp only [Bool.false_eq_true, ite_false] at step
          have zero := prem rfl g List.mem_singleton_self
          have det : ∃ f : List V → V, (v vals.length).x = f (n.args.map fun i => (v i).x) ∧
              (v vals.length).y = f (n.args.map fun i => (v i).y) := by
            cases summed <;> simp only [ite_true, Bool.false_eq_true, ite_false] at step
            · exact step
            · obtain ⟨f, _, hx, hy⟩ := step; exact ⟨f, hx, hy⟩
          obtain ⟨f, hx, hy⟩ := det
          -- every operand unchanged: the floored one by its premise, the others pinned
          have same : ∀ i ∈ n.args, (v i).y = (v i).x := by
            intro i hi
            by_cases e : i = m
            · subst e
              exact fixed_of am rfl fun f h => by cases h; exact zero
            · have mem : i ∈ n.args.filter (· != m) := List.mem_filter.mpr ⟨hi, by simpa using e⟩
              have notTop : hasTop ((n.args.filter (· != m)).map fun i => vals.getD i .top) = false := by
                unfold pins at top; split at top <;> simp_all
              refine fixed_of (prior i) (not_top notTop (List.mem_map_of_mem mem)) fun c hc => ?_
              refine ties c ?_
              unfold pins
              simp only [notTop, Bool.false_eq_true, ite_false]
              exact forms_mem.mpr (hc ▸ List.mem_map_of_mem mem)
          simp only [Holds]
          rw [zero, Real.exp_zero, one_smul, hx, hy]
          exact congrArg f (List.map_congr_left fun i hi => same i hi)
  | loop => intro _ step; exact step.elim

end Transfer

section Sweep

/-- Every node's kernel law at its position in `prog`. -/
def Run (env : Env) (ℓ : Nat → ℝ) (erased : Bool) (state : Pair V) (v : Nat → Pair V) (prog : List Node) : Prop :=
  ∀ left n right, prog = left ++ n :: right → Step env ℓ erased state v left.length n

theorem sweep_snoc (env : Env) (prog : List Node) (n : Node) :
    sweep env (prog ++ [n]) = ((sweep env prog).1 ++ [(transfer env (sweep env prog).1 n).val],
      (sweep env prog).2.1 ++ (transfer env (sweep env prog).1 n).ties,
      (sweep env prog).2.2 ++ (transfer env (sweep env prog).1 n).premises) := by
  simp [sweep, List.foldl_append]

theorem sweep_length (env : Env) (prog : List Node) : (sweep env prog).1.length = prog.length := by
  induction prog using List.reverseRecOn with
  | nil => rfl
  | append_singleton p n ih => simp [sweep_snoc, ih]

theorem sweep_holds {env : Env} {ℓ : Nat → ℝ} {erased : Bool} {state : Pair V} {v : Nat → Pair V}
    {prog : List Node} (hs : Holds env.dim ℓ (.form (unit env.dim env.state)) state) (hst : env.state < env.dim)
    (slots : ∀ n k, (n, k) ∈ prog.zipIdx → ∀ i, classify env k n = .slot i → i < env.dim)
    (run : Run env ℓ erased state v prog) (ties : ∀ c ∈ (sweep env prog).2.1, dot env.dim c ℓ = 0)
    (mode : erased = true → env.erase = true)
    (prem : erased = false → ∀ p ∈ (sweep env prog).2.2, dot env.dim p ℓ = 0) :
    ∀ i, Holds env.dim ℓ ((sweep env prog).1.getD i .top) (v i) := by
  induction prog using List.reverseRecOn with
  | nil => intro i; simp [sweep, Holds]
  | append_singleton p n ih =>
    rw [sweep_snoc] at ties prem ⊢
    simp only [List.mem_append] at ties
    have old := ih (fun m k hk => slots m k (by simp [List.zipIdx_append, hk]))
      (fun l m r e => run l m (r ++ [n]) (by simp [e])) (fun c hc => ties c (Or.inl hc))
      (fun h p hp => prem h p (List.mem_append_left _ hp))
    have len := sweep_length env p
    intro i
    rcases lt_trichotomy i p.length with lt | rfl | gt
    · rw [List.getD_append _ _ _ _ (by omega)]
      exact old i
    · rw [List.getD_append_right _ _ _ _ (by omega), len, Nat.sub_self]
      simp only [List.getD_cons_zero]
      rw [← len]
      refine transfer_holds old hs hst (fun j hj => slots n p.length ?_ j (len ▸ hj)) ?_
        (fun c hc => ties c (Or.inr hc)) mode (fun h q hq => prem h q (List.mem_append_right _ hq))
      · simp [List.zipIdx_append]
      · have := run p n [] rfl
        rwa [← len] at this
    · rw [List.getD_eq_default _ _ (by simp [len]; omega)]
      trivial

end Sweep

/-- Either one run of the program, its last node observed, or a loop's output observed at every position: the body
    runs at each position from a state that starts at zero and is the next state of the position before. -/
inductive Execution (env : Env) (ℓ : Nat → ℝ) (erased : Bool) : List Node → Pair V → Prop
  | direct {p : List Node} {n : Node} {v : Nat → Pair V} :
      Run env ℓ erased ⟨0, 0⟩ v (p ++ [n]) → Execution env ℓ erased (p ++ [n]) (v p.length)
  | loop {p : List Node} {k j : Nat} {u : Nat → Pair V} {v : Nat → Nat → Pair V} :
      u 0 = ⟨0, 0⟩ → (∀ m, Run env ℓ erased (u m) (v m) p) → (∀ m, v m k = u (m + 1)) →
      ∀ m, Execution env ℓ erased (p ++ [⟨.loop, [k, j]⟩]) (v m j)

theorem step_congr {env : Env} {ℓ ℓ' : Nat → ℝ} {erased : Bool} {state : Pair V} {v : Nat → Pair V} {k : Nat}
    {n : Node} (same : ∀ i, classify env k n = .slot i → ℓ' i = ℓ i) (h : Step env ℓ erased state v k n) :
    Step env ℓ' erased state v k n := by
  unfold Step at h ⊢
  revert same h
  cases classify env k n with
  | slot i => intro same h; rw [same i rfl]; exact h
  | _ => exact fun _ h => h

theorem holds_unit_zero {dim : Nat} {ℓ : Nat → ℝ} {i : Nat} : Holds dim ℓ (.form (unit dim i)) (⟨0, 0⟩ : Pair V) := by
  simp [Holds]

/-- The shared argument of `rescale_erased` and `rescale_exact`. -/
theorem rescale_sound {arity : Nat} {homogeneous : List Nat} {erase erased : Bool} {prog : List Node} {r : Reply}
    (h : rescale arity homogeneous erase prog = some r) (ℓ : Nat → ℝ) (ties : ∀ t ∈ r.ties, dot (arity + 2) t ℓ = 0)
    (mode : erased = true → erase = true) (prem : erased = false → ∀ p ∈ r.premises, dot (arity + 2) p ℓ = 0)
    {o : Pair V} (run : Execution (Env.of arity homogeneous erase prog) ℓ erased prog o) :
    o.y = Real.exp (dot (arity + 2) r.degrees ℓ) • o.x := by
  set env := Env.of arity homogeneous erase prog with henv
  have hdim : env.dim = arity + 2 := rfl
  have hst : env.state < env.dim := by simp [env, Env.of]
  unfold rescale at h
  simp only [← henv] at h
  set sw := sweep env prog with hsw
  set basis := eliminate env.dim (env.state :: (List.range env.state).reverse) sw.2.1
  set s := (match basis.lookup env.state with
    | some r => lin env.dim (-1) (drop env.dim env.state r) 0 r
    | none => nil env.dim) with hs
  set tie := basis.filter (·.1 != env.state)
  split at h
  case h_2 => exact absurd h (by simp)
  rename_i f hout
  split at h
  case isFalse => exact absurd h (by simp)
  rename_i checks
  simp only [Option.some.injEq] at h
  subst h
  simp only [Bool.and_eq_true, List.all_eq_true] at checks
  obtain ⟨shape, cons⟩ := checks
  have tieZero : ∀ q ∈ tie, dot env.dim q.2 ℓ = 0 := fun q hq => ties q.2 (List.mem_map_of_mem hq)
  let ℓs := Function.update ℓ env.state (dot env.dim s ℓ)
  have solved : ∀ c, dot env.dim (reduce env.dim tie (subst env.dim env.state s c)) ℓ = dot env.dim c ℓs := by
    intro c
    rw [dot_reduce tieZero, dot_subst hst]
  have consZero : ∀ c ∈ sw.2.1, dot env.dim c ℓs = 0 := fun c hc => by
    rw [← solved]; exact dot_zeros (cons c hc) ℓ
  have premZero : erased = false → ∀ p ∈ sw.2.2, dot env.dim p ℓs = 0 := fun e p hp => by
    rw [← solved]; exact prem e _ (List.mem_map_of_mem hp)
  have slotsOk : ∀ n k, (n, k) ∈ prog.zipIdx → ∀ i, classify env k n = .slot i → i < env.state := by
    intro n k hk i hc
    have := List.all_eq_true.mp (Bool.and_eq_true _ _ ▸ shape).1 (n, k) hk
    simpa [hc] using this
  have transport : ∀ {st : Pair V} {w : Nat → Pair V} {p : List Node}, (∀ n k, (n, k) ∈ p.zipIdx → (n, k) ∈ prog.zipIdx) →
      Run env ℓ erased st w p → Run env ℓs erased st w p := by
    intro st w p sub run l n r e
    refine step_congr (fun i hc => ?_) (run l n r e)
    have lt := slotsOk n l.length (sub _ _ (by subst e; simp [List.zipIdx_append])) i hc
    exact Function.update_of_ne (by omega) _ _
  have mode' : erased = true → env.erase = true := mode
  have finish : ∀ val, output env.dim sw.1 = some f → sw.1.getLast? = some val → Holds env.dim ℓs val o →
      o.y = Real.exp (dot (arity + 2) (reduce env.dim tie (subst env.dim env.state s f)) ℓ) • o.x := by
    intro val hf last hv
    rw [← hdim, solved]
    unfold output at hf
    rw [last] at hf
    cases val with
    | form g => simp only [Option.some.injEq] at hf; subst hf; exact hv
    | zero => simp only [Option.some.injEq] at hf; obtain ⟨hx, hy⟩ := hv; rw [hx, hy, smul_zero]
    | top => simp at hf
  cases run with
  | @direct p n v r =>
    have all := sweep_holds holds_unit_zero hst (fun n k hk i hc => by have := slotsOk n k hk i hc; omega)
      (transport (fun _ _ h => h) r) consZero mode' premZero p.length
    have len := sweep_length env (p ++ [n])
    have last : sw.1.getLast? = some (sw.1.getD p.length .top) := by
      rw [List.getLast?_eq_getElem?, List.getD_eq_getElem?_getD, hsw, len]
      simp
    exact finish _ hout last all
  | @loop p k j u v start body next m =>
    have sub : ∀ n i, (n, i) ∈ p.zipIdx → (n, i) ∈ (p ++ [⟨.loop, [k, j]⟩]).zipIdx := fun n i h => by
      simp [List.zipIdx_append, h]
    rw [hsw, sweep_snoc] at consZero premZero hout
    simp only [List.mem_append] at consZero premZero
    set swp := sweep env p
    have bodyHolds : ∀ m, Holds env.dim ℓs (.form (unit env.dim env.state)) (u m) →
        ∀ i, Holds env.dim ℓs (swp.1.getD i .top) (v m i) := fun m hu =>
      sweep_holds hu hst (fun n i hk c hc => by have := slotsOk n i (sub n i hk) c hc; omega)
        (transport sub (body m)) (fun c hc => consZero c (Or.inl hc)) mode'
        (fun e q hq => premZero e q (Or.inl hq))
    have classLoop : classify env swp.1.length ⟨.loop, [k, j]⟩ = .loop := rfl
    have loopVal : (transfer env swp.1 ⟨.loop, [k, j]⟩).val = match swp.1.getD k .top with
        | .top => .top
        | _ => swp.1.getD j .top := by
      unfold transfer
      simp only [classLoop]
      cases swp.1.getD k .top <;> rfl
    have outTop : (swp.1.getD k .top).isTop = false := by
      unfold output at hout
      simp only [List.getLast?_append, List.getLast?_singleton, Option.some_or, loopVal] at hout
      revert hout
      cases swp.1.getD k .top <;> simp
    have states : ∀ m, Holds env.dim ℓs (.form (unit env.dim env.state)) (u m) := by
      intro m
      induction m with
      | zero => rw [start]; exact holds_unit_zero
      | succ m ih =>
        have hk := bodyHolds m ih k
        rw [next m] at hk
        revert hk outTop
        have tieLoop : ∀ g, swp.1.getD k .top = .form g → dot env.dim g ℓs = ℓs env.state := by
          intro g e
          have := consZero _ (Or.inr (by unfold transfer; simp only [classLoop]; rw [e]; exact List.mem_singleton_self))
          rw [dot_lin, dot_unit hst] at this
          push_cast at this
          linarith
        revert tieLoop
        cases swp.1.getD k .top with
        | zero => intro _ hk _; obtain ⟨hx, hy⟩ := hk; simp [Holds, hx, hy]
        | form g => intro tieLoop hk _; simp only [Holds] at hk ⊢; rw [hk, tieLoop g rfl, dot_unit hst]
        | top => intro _ _ h; simp at h
    have last : (swp.1 ++ [(transfer env swp.1 ⟨.loop, [k, j]⟩).val]).getLast? =
        some (transfer env swp.1 ⟨.loop, [k, j]⟩).val := by simp
    refine finish _ (by rw [hsw, sweep_snoc]; exact hout) (by rw [hsw, sweep_snoc]; exact last) ?_
    rw [loopVal]
    revert outTop
    cases swp.1.getD k .top <;> intro outTop
    · exact bodyHolds m (states m) j
    · exact bodyHolds m (states m) j
    · simp at outTop

/-- In the eps-free reading (`erase`), the output scales by exp (deg · ℓ) wherever every tie vanishes on ℓ. -/
theorem rescale_erased {arity : Nat} {homogeneous : List Nat} {prog : List Node} {r : Reply}
    (h : rescale arity homogeneous true prog = some r) (ℓ : Nat → ℝ) (ties : ∀ t ∈ r.ties, dot (arity + 2) t ℓ = 0)
    {o : Pair V} (run : Execution (Env.of arity homogeneous true prog) ℓ true prog o) :
    o.y = Real.exp (dot (arity + 2) r.degrees ℓ) • o.x :=
  rescale_sound h ℓ ties (fun _ => rfl) (fun e => absurd e (by simp)) run

/-- The kernel's own output scales by exp (deg · ℓ) wherever every tie and every premise form vanishes on ℓ. -/
theorem rescale_exact {arity : Nat} {homogeneous : List Nat} {erase : Bool} {prog : List Node} {r : Reply}
    (h : rescale arity homogeneous erase prog = some r) (ℓ : Nat → ℝ) (ties : ∀ t ∈ r.ties, dot (arity + 2) t ℓ = 0)
    (premises : ∀ p ∈ r.premises, dot (arity + 2) p ℓ = 0)
    {o : Pair V} (run : Execution (Env.of arity homogeneous erase prog) ℓ false prog o) :
    o.y = Real.exp (dot (arity + 2) r.degrees ℓ) • o.x :=
  rescale_sound h ℓ ties (fun e => absurd e (by simp)) (fun _ => premises) run

end TensorEngine.Core.Rescale
