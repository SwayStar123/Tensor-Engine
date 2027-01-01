/- Scalar interpretation of a tensor program. Tensor sets range over all entries
   and all shapes covered by the same input facts. None is a masked entry. -/
import Mathlib.Data.List.Induction
import TensorEngine.Core.ScalarTerm
import TensorEngine.Proofs.Core.Scalar
import TensorEngine.Proofs.Core.Step

namespace TensorEngine.Core.Scalar

abbrev Values := Nat → Option ℝ → Prop

def Contains (r : Range) : Option ℝ → Prop
  | none => r.finite = false
  | some x => r.masked = false ∧ Holds r.sign x ∧
    ∀ a b, r.bounds = some (a,b) → (a : ℝ) ≤ x ∧ x ≤ (b : ℝ)

def Models (st : Array Fact) (v : Values) : Prop :=
  ∀ i y, v i y → Contains (atNode st i).range y

theorem any_real (x : ℝ) : Holds {} x := by constructor <;> simp
theorem zero_holds : Holds zero 0 := by constructor <;> simp [zero]
theorem positive_holds {x : ℝ} (h : 0 < x) : Holds positive x :=
  ⟨fun _ => h.le, by simp [positive], fun _ => h, by simp [positive]⟩

theorem unknown_contains (x) : Contains unknown x := by
  cases x with
  | none => rfl
  | some x => exact ⟨rfl, any_real x, by simp [unknown]⟩

theorem plain {s : Sign} {x : ℝ} {f : Bool} (h : Holds s x) :
    Contains ⟨s,f,false,none⟩ (some x) := ⟨rfl,h,by simp⟩

theorem Holds.left {a b : Sign} {x : ℝ} (h : Holds a x) : Holds (a.join b) x := by
  constructor <;> intro ok
  · exact h.nn (Bool.and_eq_true_iff.mp ok).1
  · exact h.np (Bool.and_eq_true_iff.mp ok).1
  · exact h.pos (Bool.and_eq_true_iff.mp ok).1
  · exact h.neg (Bool.and_eq_true_iff.mp ok).1

theorem Holds.right {a b : Sign} {x : ℝ} (h : Holds b x) : Holds (a.join b) x := by
  constructor <;> intro ok
  · exact h.nn (Bool.and_eq_true_iff.mp ok).2
  · exact h.np (Bool.and_eq_true_iff.mp ok).2
  · exact h.pos (Bool.and_eq_true_iff.mp ok).2
  · exact h.neg (Bool.and_eq_true_iff.mp ok).2

theorem join_sound {a b : Fact} {x} (h : Contains a.range x ∨ Contains b.range x) :
    Contains (cat a b).range x := by
  cases x with
  | none =>
    rcases h with l | r
    · change a.range.finite = false at l
      simp [Contains, cat, l]
    · change b.range.finite = false at r
      simp [Contains, cat, r]
  | some x =>
    rcases h with l | r
    · exact plain l.2.1.left
    · exact plain r.2.1.right

theorem Holds.clamp {a b : Sign} {x y : ℝ} (h : Holds a x) (g : Holds b y) :
    Holds (clampSign a b) (max x y) := by
  constructor <;> simp only [clampSign, Bool.or_eq_true, Bool.and_eq_true]
  · exact fun p => p.elim (fun q => (h.nn q).trans (le_max_left ..)) (fun q => (g.nn q).trans (le_max_right ..))
  · exact fun p => max_le (h.np p.1) (g.np p.2)
  · exact fun p => p.elim (fun q => (h.pos q).trans_le (le_max_left ..)) (fun q => (g.pos q).trans_le (le_max_right ..))
  · exact fun p => max_lt (h.neg p.1) (g.neg p.2)

def Rounded (p : Precision) (q : ℚ) (x : ℝ) : Prop :=
  (0 ≤ q → 0 ≤ x) ∧ (q ≤ 0 → x ≤ 0) ∧ (p.halfUlp < q → 0 < x) ∧ (q < -p.halfUlp → x < 0)

theorem normFloor_sound {a : Fact} {p q} {x y : ℝ} (h : Holds a.sign x) (r : Rounded p q y) :
    Contains (normFloor q p a).range (some (max x y)) :=
  plain (h.clamp (literal_sound r))

theorem roundEven_sign {x : ℝ} : (0 ≤ x → 0 ≤ Step.roundEven x) ∧ (x ≤ 0 → Step.roundEven x ≤ 0) := by
  have f0 := Int.floor_le x
  have f1 := Int.lt_floor_add_one x
  have z : ∀ n : ℤ, (n : ℝ) < 0 → (n : ℝ) + 1 ≤ 0 := fun n h => by
    have : n < 0 := by exact_mod_cast h
    have : (n : ℝ) ≤ -1 := by exact_mod_cast (show n ≤ -1 by omega)
    linarith
  constructor <;> intro hx <;> unfold Step.roundEven
  · have : (0 : ℝ) ≤ ⌊x⌋ := by exact_mod_cast Int.floor_nonneg.mpr hx
    split_ifs <;> linarith
  · split_ifs
    · linarith
    · exact z _ (by linarith)
    · linarith
    · exact z _ (by linarith)

theorem indicator_contains (c : Prop) [Decidable c] :
    Contains { sign := { nn := true }, bounds := some (0, 1) } (some (if c then (1 : ℝ) else 0)) := by
  refine ⟨rfl, ⟨fun _ => by split_ifs <;> norm_num, nofun, nofun, nofun⟩, fun a b e => ?_⟩
  simp only [Option.some.injEq, Prod.mk.injEq] at e
  obtain ⟨rfl, rfl⟩ := e
  split_ifs <;> norm_num

theorem sign_contains {s : Sign} {x y : ℝ} (hs : Holds s x) (nn : 0 ≤ x → 0 ≤ y) (np : x ≤ 0 → y ≤ 0) :
    Contains { sign := { nn := s.nn, np := s.np } } (some y) :=
  ⟨rfl, ⟨fun p => nn (hs.nn p), fun p => np (hs.np p), nofun, nofun⟩, nofun⟩

/-- The step leaves' ranges (`activation`) hold of their real semantics (`Step.sem`): an indicator lies in [0, 1], a
    rounding keeps its input's weak sign. -/
theorem step_activation_sound {fn : String} (h : (Step.leaf fn).isSome) {r : Range} {x : ℝ}
    (hx : Contains r (some x)) : Contains (activation fn r) (some (Step.sem fn x)) := by
  obtain ⟨-, hs, -⟩ := hx
  unfold Step.leaf at h
  split at h
  all_goals (try simp only [Option.isSome_none, Bool.false_eq_true] at h)
  all_goals simp only [activation, Step.sem, ite_true, ite_false, String.reduceEq]
  · exact indicator_contains _
  · exact indicator_contains _
  · exact indicator_contains _
  · exact indicator_contains _
  · exact sign_contains hs (fun p => by exact_mod_cast Int.floor_nonneg.mpr p)
      (fun p => by exact_mod_cast Int.floor_nonpos p)
  · exact sign_contains hs (fun p => by exact_mod_cast Int.ceil_nonneg p)
      (fun p => by exact_mod_cast Int.ceil_le.mpr (by simpa using p))
  · exact sign_contains hs roundEven_sign.1 roundEven_sign.2
  · refine sign_contains hs (fun p => ?_) (fun p => ?_) <;> split_ifs
    · exact_mod_cast Int.floor_nonneg.mpr p
    · simp [le_antisymm p ‹_›]
    · exact_mod_cast Int.ceil_le.mpr (by simpa using p)

/-- The non-algebraic table is a kernel contract: for each admitted input the
    activation gives the stated sign and interval, including underflow. A step leaf
    executes its real semantics (`Step.sem`), whose ranges are proved, not assumed. -/
structure Kernel where
  act : String → ℝ → ℝ
  steps : ∀ fn, (Step.leaf fn).isSome → act fn = Step.sem fn
  laws : ∀ fn r x, (Step.leaf fn).isNone → Contains r (some x) → Contains (activation fn r) (some (act fn x))

theorem Kernel.sound (K : Kernel) (fn : String) (r : Range) (x : ℝ) (hx : Contains r (some x)) :
    Contains (activation fn r) (some (K.act fn x)) := by
  cases h : Step.leaf fn with
  | none => exact K.laws fn r x (by simp [h]) hx
  | some _ =>
    rw [K.steps fn (by simp [h])]
    exact step_activation_sound (by simp [h]) hx

def RoundProduct (x y z : ℝ) : Prop := (0 ≤ x*y → 0 ≤ z) ∧ (x*y ≤ 0 → z ≤ 0)

/-- Each term of an einsum reads one entry per factor. -/
inductive ProductOf (v : Values) : List Nat → ℝ → Prop
  | unit : ProductOf v [] 1
  | snoc {args i x y z} : ProductOf v args x → v i (some y) → RoundProduct x y z →
      ProductOf v (args ++ [i]) z

def factors (st : Array Fact) (args : List Nat) : Fact :=
  args.foldl (fun a b => product st.size b a (atNode st b)) { range := { sign := positive } }

theorem product_sound {v st} (h : Models st v) {args y} (p : ProductOf v args y) :
    Holds (factors st args).sign y := by
  induction p with
  | unit => exact positive_holds zero_lt_one
  | @snoc args i x y z _ hy r ih =>
    rw [factors, List.foldl_append, List.foldl_cons, List.foldl_nil]
    exact ih.mul (h i _ hy).2.1 r

theorem cat_sound {v st} (h : Models st v) (a : Fact) (args : List Nat) (x)
    (hx : Contains a.range x ∨ ∃ i ∈ args, v i x) :
    Contains (args.foldl (fun acc k => cat acc (atNode st k)) a).range x := by
  induction args generalizing a with
  | nil => simpa using hx
  | cons i rest ih =>
    apply ih
    rcases hx with l | ⟨j,hj,hx⟩
    · exact Or.inl (join_sound (.inl l))
    rcases List.mem_cons.mp hj with rfl | m
    · exact Or.inl (join_sound (.inr (h _ _ hx)))
    · exact Or.inr ⟨_,m,hx⟩

theorem Holds.scale {s : Sign} {x c : ℝ} (h : Holds s x) (p : 0 < c) : Holds s (x*c) :=
  ⟨fun l => mul_nonneg (h.nn l) p.le, fun l => mul_nonpos_of_nonpos_of_nonneg (h.np l) p.le,
    fun l => mul_pos (h.pos l) p, fun l => mul_neg_of_neg_of_pos (h.neg l) p⟩

/-- A supplied statistic belongs to this very row after conversion and reduction.
    Without it, use all summands, or the selected nonempty subrow on the same axis. -/
def Row (v : Values) (st : Array Fact) (env : Env) (i : Nat) (axes : List Nat)
    (groups : Nat) (mean : Bool) (x : ℝ) : Prop :=
  (∃ xs : List ℝ, xs ≠ [] ∧ (∀ z ∈ xs, v (source (atNode st) i axes groups) (some z)) ∧
    x = xs.sum * (if mean then (xs.length : ℝ)⁻¹ else 1)) ∧
  (∀ s, env.measured = some st.size → env.statistic = some s → Holds s x)

theorem row_sound {v st} (h : Models st v) {env i axes groups mean x}
    (l : Bool) (row : Row v st env i axes groups mean x) :
    Contains (reduce (atNode st) i axes mean l groups
      (if env.measured == some st.size then env.statistic else none)).range (some x) := by
  obtain ⟨⟨xs,ne,all,rfl⟩,measured⟩ := row
  have hh := sum_sound xs ne (fun z hz => (h _ _ (all z hz)).2.1)
  have hc : (0 : ℝ) < (if mean then (xs.length : ℝ)⁻¹ else 1) := by
    split
    · exact inv_pos.mpr (by exact_mod_cast List.length_pos_iff.mpr ne)
    · exact zero_lt_one
  have hs := hh.scale hc
  unfold reduce
  apply plain
  split
  · split
    · rename_i eq
      cases he : env.statistic with
      | none => exact hs
      | some s => exact measured s (by simpa using eq) he
    · exact hs
  · exact hs

/-- Entry semantics at one program counter. All index and group witnesses
    refer to the same entry in the kernel; actual alignment is a codec premise. -/
def Exec (K : Kernel) (env : Env) (st : Array Fact) (v : Values) (n : Node) (out : Option ℝ) : Prop :=
  let i := n.args.getD 0 st.size
  let j := n.args.getD 1 st.size
  match n.op with
  | .input k r =>
    let sign := if env.zeros.getD k false then zero else if env.measured == some st.size then env.row.getD r.sign else r.sign
    Contains {r with sign} out
  | .param k _ => ∃ x, out = some x ∧ (env.zeros.getD k false → x = 0)
  | .const q => ∃ x, out = some x ∧ Rounded env.precision q x
  | .epsilon => ∃ x : ℝ, out = some x ∧ 0 < x
  | .mask => out = none
  | .leaf sign _ => ∃ x, out = some x ∧ Holds sign x
  | .draw | .state | .loop => ∃ x, out = some x
  | .partialSel _ | .sel _ | .relation .. => out = some 0 ∨ out = some 1
  | .co "where" => v j out ∨ v (n.args.getD 2 st.size) out
  | .co "add" => ∃ x y, v i (some x) ∧ v j (some y) ∧ out = some (x+y)
  | .co "sub" => ∃ x y, v i (some x) ∧ v j (some y) ∧ out = some (x-y)
  | .co "mul" => ∃ x y z, v i (some x) ∧ v j (some y) ∧ out = some z ∧ RoundProduct x y z
  | .sharedMul => ∃ x z, v i (some x) ∧ v j (some x) ∧ out = some z ∧ RoundProduct x x z
  | .co "div" => ∃ x y z, v i (some x) ∧ v j (some y) ∧ out = some z ∧ RoundProduct x y⁻¹ z
  -- a positive base to a real power: its rounding nonnegative (it may underflow to 0), finite (overflow presumed away)
  | .co "pow" => ∃ a b, v i a ∧ v j b ∧ ∀ x y, a = some x → b = some y → 0 < x → ∃ z, out = some z ∧ 0 ≤ z
  | .co "rsqrt" => ∃ x : ℝ, out = some x ∧ 0 < x
  | .co fn => ∃ x, v i (some x) ∧ out = some (K.act fn x)
  | .clamp q => ∃ x y, v i (some x) ∧ Rounded env.precision q y ∧ out = some (max x y)
  | .red how axes _ _ groups nonempty =>
    nonempty && (how == "mean" || how == "sum") →
      ∃ x, out = some x ∧ Row v st env i axes groups (how == "mean") x
  | .ein => ∃ xs : List ℝ, xs ≠ [] ∧ (∀ t ∈ xs, ProductOf v n.args t) ∧ out = some xs.sum
  | .alias | .stop | .copy | .radix => v i out
  | .fold => if i == j then ∃ x, out = some x else v i out
  | .cat => v i out ∨ ∃ k ∈ n.args.drop 1, v k out
  | .patch => v i out ∨ out = some 0
  | .unsupported => True

theorem Holds.inv {a x} (h : Holds a x) : Holds a x⁻¹ :=
  ⟨fun p => inv_nonneg.mpr (h.nn p), fun p => inv_nonpos.mpr (h.np p),
    fun p => inv_pos.mpr (h.pos p), fun p => inv_lt_zero.mpr (h.neg p)⟩

theorem model_sign {st v} (h : Models st v) {i x} (hx : v i (some x)) :
    Holds (atNode st i).sign x := (h i _ hx).2.1

/-- A positive finite base to a finite power is nonnegative and finite (`power`); else nothing is claimed. -/
theorem power_sound {x y : Fact} {a b out : Option ℝ} (ha : Contains x.range a) (hb : Contains y.range b)
    (hz : ∀ p q, a = some p → b = some q → 0 < p → ∃ z, out = some z ∧ 0 ≤ z) :
    Contains (power x y).range out := by
  unfold power
  by_cases hs : (x.safe && y.safe && x.sign.pos && x.range.finite && y.range.finite) = true
  · rw [ite_eq_left hs]
    simp only [Bool.and_eq_true] at hs
    obtain ⟨⟨⟨⟨_, _⟩, hpos⟩, hfa⟩, hfb⟩ := hs
    cases a with
    | none => simp [Contains, hfa] at ha
    | some p =>
      cases b with
      | none => simp [Contains, hfb] at hb
      | some q =>
        obtain ⟨z, rfl, hpz⟩ := hz p q rfl rfl (ha.2.1.pos hpos)
        exact plain ⟨fun _ => hpz, by simp, by simp, by simp⟩
  · rw [ite_eq_right hs]
    exact unknown_contains _

theorem transfer_sound {K env st v n out} (model : Models st v) (exec : Exec K env st v n out) :
    Contains (transfer env st n).range out := by
  rcases n with ⟨op,args⟩
  cases op with
  | input => exact exec
  | param k fixed =>
    obtain ⟨x,rfl,h⟩ := exec
    simp only [transfer]
    apply plain
    split
    · rename_i e
      rw [h e]
      exact zero_holds
    · exact any_real _
  | const =>
    obtain ⟨x,rfl,h⟩ := exec
    exact plain (literal_sound h)
  | epsilon =>
    obtain ⟨x,rfl,h⟩ := exec
    exact plain (positive_holds h)
  | mask =>
    change out = none at exec
    subst out
    rfl
  | leaf =>
    obtain ⟨x,rfl,h⟩ := exec
    exact plain h
  | draw | state | loop =>
    obtain ⟨x,rfl⟩ := exec
    exact plain (any_real _)
  | partialSel | sel | relation =>
    simp only [Exec] at exec
    rcases exec with rfl | rfl <;>
      simp [Contains, transfer] <;> constructor <;> simp
  | sharedMul =>
    obtain ⟨x,z,_,_,rfl,h⟩ := exec
    exact plain ⟨fun _ => h.1 (mul_self_nonneg _), by simp, by simp, by simp⟩
  | clamp =>
    obtain ⟨x,y,h,r,rfl⟩ := exec
    exact normFloor_sound (model_sign model h) r
  | red how axes loc one groups ne =>
    simp only [Exec] at exec
    simp only [transfer]
    split
    · rename_i yes
      obtain ⟨x,rfl,row⟩ := exec yes
      exact row_sound model loc row
    · exact unknown_contains _
  | ein =>
    obtain ⟨xs,ne,h,rfl⟩ := exec
    have sound := sum_sound xs ne (fun x hx => product_sound model (h x hx))
    cases args using List.reverseRecOn with
    | nil => exact plain sound
    | append_singleton =>
      simp only [transfer, factors, List.foldl_append, List.foldl_cons, List.foldl_nil] at sound ⊢
      exact plain sound
  | «alias» | stop | copy | radix => exact model _ _ exec
  | fold =>
    simp only [transfer, Exec] at *
    split at exec
    · rename_i eq
      obtain ⟨x,rfl⟩ := exec
      simp only [eq, ite_true]
      exact plain (any_real _)
    · rename_i ne
      simp only [ne]
      exact model _ _ exec
  | cat =>
    simp only [Exec] at exec
    exact cat_sound model _ _ _ (exec.imp_left (model _ _))
  | patch =>
    simp only [Exec] at exec
    rcases exec with h | rfl
    · simpa only [cat, transfer, Bool.and_true, Fact.sign] using
        (join_sound (a := atNode st _) (b := {range := {sign := zero}}) (.inl (model _ _ h)))
    · exact plain zero_holds.right
  | unsupported => exact unknown_contains _
  | co fn =>
    simp only [Exec, transfer] at *
    split at exec <;> try contradiction
    · rename_i h
      injection h with e
      subst fn
      exact join_sound (a := atNode st (args.getD 1 st.size)) (b := atNode st (args.getD 2 st.size))
        (exec.imp (model _ _) (model _ _))
    · rename_i h
      injection h with e
      subst fn
      obtain ⟨x,y,a,b,rfl⟩ := exec
      exact plain ((model_sign model a).add (model_sign model b))
    · rename_i h
      injection h with e
      subst fn
      obtain ⟨x,y,a,b,rfl⟩ := exec
      rw [sub_eq_add_neg]
      exact plain ((model_sign model a).add (model_sign model b).flip)
    · rename_i h
      injection h with e
      subst fn
      obtain ⟨x,y,z,a,b,rfl,r⟩ := exec
      exact plain ((model_sign model a).mul (model_sign model b) r)
    · rename_i h
      injection h with e
      subst fn
      obtain ⟨x,y,z,a,b,rfl,r⟩ := exec
      exact plain ((model_sign model a).mul (model_sign model b).inv r)
    · rename_i h
      injection h with e
      subst fn
      obtain ⟨a,b,ha,hb,hz⟩ := exec
      exact power_sound (model _ _ ha) (model _ _ hb) hz
    · rename_i h
      injection h with e
      subst fn
      obtain ⟨x,rfl,hx⟩ := exec
      exact plain (positive_holds hx)
    · rename_i e
      injection e with eq
      subst fn
      obtain ⟨x,hx,rfl⟩ := exec
      split <;> try contradiction
      all_goals rename_i hname
      all_goals injection hname with name
      all_goals subst_vars
      all_goals try contradiction
      split
      · exact K.sound _ _ _ (model _ _ hx)
      · exact unknown_contains _

def Executes (K : Kernel) (env : Env) (program : List Node) (v : Values) : Prop :=
  ∀ left n right, program = left ++ n :: right →
    ∀ x, v left.length x → Exec K env (facts env left) v n x

theorem facts_size (env : Env) (ns : List Node) : (facts env ns).size = ns.length := by
  induction ns using List.reverseRecOn with
  | nil => rfl
  | append_singleton xs x ih =>
    simp [facts, List.foldl_append] at ih ⊢
    exact ih

/-- All entries at all program counters, with exact-real addition and reduction,
    sign-preserving (possibly underflowing) products, and the activation contract. -/
theorem facts_sound {K env ns v} (h : Executes K env ns v) : Models (facts env ns) v := by
  induction ns using List.reverseRecOn with
  | nil =>
    intro i x _
    simp [facts, atNode, top, unknown_contains]
  | append_singleton xs n ih =>
    have prev := ih (fun l a r eq => h l a (r ++ [n]) (by simp [eq]))
    have eq : facts env (xs ++ [n]) =
        (facts env xs).push (transfer env (facts env xs) n) := by simp [facts, List.foldl_append]
    intro i x hx
    rw [eq, atNode, Array.getElem?_push]
    split
    · rename_i e
      rw [facts_size] at e
      subst i
      exact transfer_sound prev (h xs n [] rfl x hx)
    · exact prev _ _ hx

end TensorEngine.Core.Scalar
