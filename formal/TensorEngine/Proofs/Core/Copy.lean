/- Each projected node denotes the slices of one tensor along one label.
   A support certificate says which sources have to be constant for those
   slices to agree. Applied to the reverse program, the sources include the
   cotangent: a constant Jacobian and a constant forward value are distinct.
   The codec and the local slicing laws of the executed kernels are trusted. -/
import TensorEngine.Core.Copy
import TensorEngine.Proofs.Core.TermEval

namespace TensorEngine.Core.Copy

variable {A : Type}

def Constant (x : Nat → A) := ∀ i j, x i = x j

def Same (xs : List Nat) := ∀ i ∈ xs, ∀ j ∈ xs, i = j

private theorem same {xs : List Nat} (h : uniform xs) : Same xs := by
  simp only [uniform, List.all_eq_true, beq_iff_eq] at h
  exact fun i hi j hj => (h i hi).trans (h j hj).symm

/-- Slice law of a shared map. The reindexing may read different positions in
    different slices (a gather, groups or radix digits), but the combining
    function and number of reads must be independent of the output slice. -/
def Shared (v : Nat → Nat → A) (k : Nat) (args : List Nat) :=
  ∃ (f : (Nat → A) → A) (operand : Nat → Nat) (index : Nat → Nat → Nat),
    (∀ j, operand j ∈ args) ∧ ∀ i, v k i = f (fun j => v (operand j) (index i j))

/-- The empty map is a literal broadcast. For transport the ordinary bilinear
    law is supplemented by factorisation through the column sum on a
    source-constant value. The fixed_sums contract supplies one sum for
    every target, not merely a sum independent of the op's inputs. -/
def Law (v : Nat → Nat → A) (fixed : Nat → Prop) (k : Nat) : Slice → Prop
  | .port s shared => shared = true ∨ fixed s → Constant (v k)
  | .table rows => Same rows → Constant (v k)
  | .gather n ids a _ => ∃ (size : Nat) (index : Nat → Int), (n = 0 ∨ n = size) ∧
      (∀ i, index i ∈ ids) ∧ ∀ i, v k i = v a (coordinate size (index i)).toNat
  | .regroup args _ _ => Constant (v k) ∨ Shared v k args
  | .apply args => Constant (v k) ∨ Shared v k args
  | .join parts args => Same parts → Constant (v k) ∨ Shared v k args
  | .transport w t s exactSum =>
    Shared v k [w, t] ∧ ∃ (sums : Nat → A) (scale : A → A → A),
      (exactSum = true → Constant sums) ∧
      (Constant (v s) → ∀ i, v k i = scale (sums i) (v t i))
  | .unknown => True

variable {v : Nat → Nat → A} {fixed : Nat → Prop} {k : Nat}

private theorem Shared.constant {args : List Nat} (h : Shared v k args)
    (hc : ∀ a ∈ args, Constant (v a)) : Constant (v k) := by
  obtain ⟨f, op, idx, mem, eq⟩ := h
  intro i j
  rw [eq, eq]
  exact congrArg f (funext fun l => hc _ (mem l) _ _)

def Holds (v : Nat → Nat → A) (fixed : Nat → Prop) (st : Array (List Nat)) :=
  ∀ i, (∀ s ∈ read st i, fixed s) → Constant (v i)

private theorem local_sound {st : Array (List Nat)} {n : Slice}
    (h : Holds v fixed st) (bad : ¬fixed 0) (law : Law v fixed st.size n)
    (ok : ∀ s ∈ support (read st) n, fixed s) : Constant (v st.size) := by
  have map (args : List Nat) (m : Constant (v st.size) ∨ Shared v st.size args)
      (all : ∀ s ∈ (args.flatMap (read st)).eraseDups, fixed s) : Constant (v st.size) :=
    m.elim id fun hm => hm.constant fun i hi => h i fun s hs =>
      all s (List.mem_eraseDups.mpr (List.mem_flatMap.mpr ⟨i, hi, hs⟩))
  cases n with
  | unknown => exact (bad (ok 0 (by simp [support]))).elim
  | port s b =>
    apply law
    cases b <;> simp_all [support]
  | table rows =>
    simp only [support] at ok
    split at ok
    · exact law (same ‹_›)
    · exact (bad (ok 0 (by simp))).elim
  | gather n ids a warn =>
    obtain ⟨size, index, extent, mem, val⟩ := law
    intro i j
    rw [val, val]
    simp only [support] at ok
    split at ok
    · rename_i eq
      simp only [sameIndex, List.all_eq_true, beq_iff_eq] at eq
      have e := (eq _ (mem i)).trans (eq _ (mem j)).symm
      by_cases zero : n = 0
      · simp only [zero, ↓reduceIte] at e
        rw [e]
      · rw [← extent.resolve_left zero]
        simp [zero] at e
        rw [e]
    · apply h a
      split at ok
      · exact fun s hs => ok s (List.mem_cons_of_mem _ hs)
      · exact ok
  | regroup args splitAxis pieces =>
    apply map args law
    simp only [support, regroup] at ok
    split at ok
    · exact ok
    · exact fun s hs => ok s (List.mem_cons_of_mem _ hs)
  | apply args => exact map args law ok
  | join parts args =>
    simp only [support] at ok
    split at ok
    · exact map args (law (same ‹_›)) ok
    · exact (bad (ok 0 (by simp))).elim
  | transport w t s b =>
    simp only [support] at ok
    split at ok
    · rename_i eq
      simp only [Bool.and_eq_true, List.isEmpty_iff] at eq
      obtain ⟨sums, scale, uniformSum, factor⟩ := law.2
      have image := factor (h s (by simp [eq.2]))
      intro i j
      rw [image i, image j, uniformSum eq.1 i j, h t ok i j]
    · apply map [w, t] (.inr law.1)
      simpa using ok

/-- Kernel laws in program order. -/
inductive Execution (v : Nat → Nat → A) (fixed : Nat → Prop) : List Slice → Prop
  | nil : Execution v fixed []
  | snoc {ns n} : Execution v fixed ns → Law v fixed ns.length n → Execution v fixed (ns ++ [n])

private theorem size_fold (ns : List Slice) : (ns.foldl step #[]).size = ns.length := by
  induction ns using List.reverseRecOn <;> simp_all [step]

theorem support_sound {ns : List Slice} (run : Execution v fixed ns) (bad : ¬fixed 0) :
    Holds v fixed (ns.foldl step #[]) := by
  induction run with
  | nil =>
    intro i ok
    exact (bad (ok 0 (by simp [read]))).elim
  | @snoc ns n _ law ih =>
    have size := size_fold ns
    simp only [List.foldl_append, List.foldl_cons, List.foldl_nil, step]
    intro i ok
    by_cases eq : i = (ns.foldl step #[]).size
    · subst i
      apply local_sound ih bad (n := n) (by rwa [size])
      simpa [read] using ok
    · apply ih
      simpa [read, Array.getElem?_push, eq] using ok

/- A common experiment on the inputs, shared by all branches and every
   output coordinate. In the two uniform assignments each free dense entry
   goes from 1 to 2, holding the same positive free weights. A contrast
   instead reads two coordinates of one assignment, differing only on one
   nontrivial axis. The external port, placement and kernel contracts and
   the lowering to these typed queries are not verified here. -/
inductive Probe where
  | low | high
  | axis (i : Nat) (second : Bool)

abbrev Reading := Probe → ℝ

def Change (down : Bool) (x : Reading) : Prop :=
  if down then x .high < x .low else x .low < x .high

structure Models (p : Path) (x : Reading) : Prop where
  pos : p.pos → 0 < x .high
  direction : ∀ d, p.direction = some d → Change d x
  factor : ∀ s, p.factor = some s → x .high = x .low ∧ (if s then x .low < 0 else 0 < x .low)

/-- Only a free port gets the two distinct uniform readings. -/
theorem source_sound {free pos : Bool} (x : Reading)
    (port : free → x .low = 1 ∧ x .high = 2) (high : pos → 0 < x .high) :
    Models (source free pos) x := by
  refine ⟨high, ?_, by simp [source]⟩
  intro d h
  cases free <;> simp [source] at h
  obtain ⟨lo, hi⟩ := port rfl
  subst d
  simp [Change, lo, hi]

/-- The factor remains fixed across the assignments. Its base value
    can be multiplied by an arbitrary positive shape-dependent scale. -/
theorem literal_sound (q : ℚ) {c : ℝ} (pos : 0 < c) :
    Models (literal q) (fun _ => (q : ℝ) * c) := by
  refine ⟨?_, by simp [literal], ?_⟩
  · intro h
    have hq : 0 < q := of_decide_eq_true h
    exact mul_pos (by exact_mod_cast hq) pos
  · intro s hs
    by_cases zero : q = 0
    · simp [literal, zero] at hs
    simp [literal, zero] at hs
    subst s
    refine ⟨rfl, ?_⟩
    by_cases h : q < 0
    · simpa [h] using mul_neg_of_neg_of_pos (show (q : ℝ) < 0 by exact_mod_cast h) pos
    · have hq : 0 < q := lt_of_le_of_ne (le_of_not_gt h) (Ne.symm zero)
      simpa [h] using mul_pos (show 0 < (q : ℝ) by exact_mod_cast hq) pos

/-- Top has no requirements on its value. Unknown nodes propagate
    every incoming reduction, including with no possible source IDs. -/
theorem inheritPaths_sound (ps : List Path) (v : Reading) :
    ((inheritPaths ps).reduced = true ↔ ∃ p ∈ ps, p.reduced = true) ∧
    Models (inheritPaths ps) v := by
  simp [inheritPaths]
  exact ⟨by simp, by simp, by simp⟩

private theorem increasing_sound {f : Term.Fn} (h : increasing (some f)) :
    StrictMono (fun x : ℝ => f.apply [x]) := by
  cases f <;> simp [increasing] at h
  · exact Real.exp_strictMono
  · exact strictMono_id
  · exact tanh_strictMono
  · intro x y lt
    simpa only [Term.Fn.apply, Ops.sigmoid_real] using Real.sigmoid_strictMono lt

/-- An actual unary kernel inherits a strict direction only from a
    strictly moving operand. Unknown operations keep the mark but no
    claim of movement follows from the set of possible dependencies. -/
theorem scalar_sound (f : Term.Fn) {p : Path} {x : Reading} (hx : Models p x) :
    (scalar (some f) [p]).reduced = p.reduced ∧
    Models (scalar (some f) [p]) (fun i => f.apply [x i]) := by
  refine ⟨rfl, ?_, ?_, by simp [scalar, zeroed]⟩
  · intro h
    simp only [scalar, Bool.and_eq_true] at h
    have eq : f = .rsqrt := by
      have test := h.1
      cases f <;> first | rfl | contradiction
    subst f
    exact div_pos one_pos (Real.sqrt_pos.mpr (hx.pos h.2))
  · intro d h
    simp only [scalar] at h
    split at h
    · rename_i ok
      have m := increasing_sound ok
      have hd := hx.direction d h
      cases d <;> exact m hd
    · contradiction

theorem negate_sound {p : Path} {x : Reading} (hx : Models p x) :
    Models (negate p) (-x) := by
  refine ⟨by simp [negate, zeroed], ?_, ?_⟩
  · intro d h
    obtain ⟨s, hs, rfl⟩ := Option.map_eq_some_iff.mp h
    have hd := hx.direction s hs
    cases s <;> exact neg_lt_neg hd
  · intro d h
    obtain ⟨s, hs, rfl⟩ := Option.map_eq_some_iff.mp h
    have hf := hx.factor s hs
    cases s <;> simp_all [Pi.neg_apply]

private theorem scale_change {d s : Bool} {x y : Reading}
    (h : Change d x) (c : y .high = y .low ∧ (if s then y .low < 0 else 0 < y .low)) :
    Change (d != s) (x * y) := by
  cases d <;> cases s <;> simp [Change, c.1] at h c ⊢
  all_goals first | exact mul_lt_mul_of_pos_right h c | exact mul_lt_mul_of_neg_right h c

/-- A product gets an order witness only by scaling with a nonzero
    constant of known sign. Neither factor's support suffices. -/
theorem multiply_sound {p q : Path} {x y : Reading} (hx : Models p x) (hy : Models q y) :
    Models (multiply p q) (x * y) := by
  refine ⟨?_, ?_, by simp [multiply, inheritPaths]⟩
  · intro h
    have h' := Bool.and_eq_true _ _ |>.mp h
    exact mul_pos (hx.pos h'.1) (hy.pos h'.2)
  · intro d h
    cases hs : p.factor with
    | some s =>
      simp only [multiply, hs] at h
      obtain ⟨v, hv, rfl⟩ := Option.map_eq_some_iff.mp h
      rw [mul_comm]
      exact scale_change (hy.direction v hv) (hx.factor s hs)
    | none =>
      cases ht : q.factor with
      | none => simp [multiply, hs, ht] at h
      | some t =>
        simp only [multiply, hs, ht] at h
        obtain ⟨v, hv, rfl⟩ := Option.map_eq_some_iff.mp h
        exact scale_change (hx.direction v hv) (hy.factor t ht)

/-- For any monotone rounding fixing the integer endpoints, every
    executed coordinate of the certified interval is an input coordinate. -/
theorem inside_sound {lo hi : ℚ} (ok : inside lo hi) (n : ℕ)
    (rounding : ℚ → ℤ) (mono : Monotone rounding)
    (zero : rounding 0 = 0) (last : rounding n = n)
    (i : ℤ) (nonneg : 0 ≤ i) (bound : i < rounding (n * hi) - rounding (n * lo)) :
    0 ≤ i + rounding (n * lo) ∧ i + rounding (n * lo) < n := by
  obtain ⟨hl, _, hr⟩ := of_decide_eq_true ok
  have hn : (0 : ℚ) ≤ n := by positivity
  have first := mono (mul_nonneg hn hl)
  have stop := mono (mul_le_mul_of_nonneg_left hr hn)
  rw [zero] at first
  rw [mul_one, last] at stop
  omega

/-- A restriction cannot reuse a two-coordinate witness. For a pure
    reindexing apply this with the reading at the selected coordinate. -/
theorem move_sound {p out : Path} {inserts : Bool} {x : Reading}
    (ok : move p inserts = some out) (read : inserts = false → Models p x) :
    p.contrast = false ∧ Models out x := by
  cases hc : p.contrast <;> cases he : inserts <;> simp [move, hc, he] at ok
  · subst out
    have h := read he
    exact ⟨rfl, h.pos, h.direction, h.factor⟩
  · subst out
    exact ⟨rfl, by simp [zeroed], by simp [zeroed], by simp [zeroed]⟩

/-- Positivity of a joined output holds for any choice of block. -/
theorem joined_sound {ps : List Path} {p out : Path} {deps : List Nat} {x : Reading}
    (ok : joined ps deps = some out) (choice : p ∈ ps) (hx : Models p x) :
    Models out x := by
  simp only [joined] at ok
  split at ok
  · contradiction
  rw [← Option.some.inj ok]
  refine ⟨?_, by simp [inheritPaths], by simp [inheritPaths]⟩
  intro h
  simp only [Bool.and_eq_true, List.all_eq_true] at h
  exact hx.pos (h.2 _ choice)

/-- Any positive multiple of a nonempty sum (in particular its mean)
    preserves a strict common change and a common positive value. -/
theorem reduce_sound {p out : Path} {deps : List Nat} {n : Nat} [NeZero n]
    (ok : reduce p deps = some out) (x : Fin n → Reading) (hx : ∀ i, Models p (x i))
    {c : ℝ} (pos : 0 < c) :
    out.reduced = (deps.isEmpty || p.reduced) ∧
    Models out (fun j => c * ∑ i, x i j) := by
  simp only [reduce] at ok
  split at ok
  · contradiction
  rw [← Option.some.inj ok]
  refine ⟨rfl, ?_, ?_, by simp⟩
  · exact fun h => mul_pos pos (Finset.sum_pos (fun i _ => (hx i).pos h) Finset.univ_nonempty)
  · intro d hd
    have step := fun i => (hx i).direction d hd
    cases d <;> apply mul_lt_mul_of_pos_left _ pos <;>
      exact Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => step i

/-- A nonempty contraction of positive factors at the high assignment,
    with a nonnegative selector having a hit if present, is positive.
    Contractions never certify strict change from support. -/
theorem contract_sound {args : List (Bool × Path)} {n : Nat}
    (value : Fin args.length → Fin n → Reading)
    (ordinary : ∀ j, args[j].1 = false → ∀ i, Models args[j].2 (value j i))
    (hot : ∀ j, args[j].1 → ∀ i, 0 ≤ value j i .high)
    (hit : ∃ i, ∀ j, args[j].1 → 0 < value j i .high) :
    ((contract args).reduced = true ↔ ∃ a ∈ args, a.2.reduced = true) ∧
    Models (contract args) (fun k => ∑ i, ∏ j, value j i k) := by
  refine ⟨by simp [contract, inheritPaths], ?_, by simp [contract, inheritPaths],
    by simp [contract, inheritPaths]⟩
  intro ok
  simp only [contract, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true] at ok
  have pos (j : Fin args.length) (h : args[j].1 = false) (i : Fin n) :=
    (ordinary j h i).pos ((ok.2 _ (List.get_mem args j)).resolve_left (by simpa using h))
  obtain ⟨i, hi⟩ := hit
  apply Finset.sum_pos'
  · intro k _
    apply Finset.prod_nonneg
    intro j _
    cases h : args[j].1
    · exact (pos j h k).le
    · exact hot j h k
  · refine ⟨i, Finset.mem_univ _, Finset.prod_pos fun j _ => ?_⟩
    cases h : args[j].1
    · exact pos j h i
    · exact hi j h

/-- The two readings on an axis are of the SAME assignment. The free
    port has two assignable entries only on a certified nontrivial axis.
    Only exact constancy, never the converse of support, constrains shifts. -/
structure Positioned (p : Path) (axes : List Axis) (x : Reading) : Prop where
  free : p.direct → ∀ i : Nat, ∀ a, axes[i]? = some a → 1 < a.1 →
    x (.axis i false) ≠ x (.axis i true)
  flat : ∀ i : Nat, ∀ a, axes[i]? = some a → a.2 = true →
    x (.axis i false) = x (.axis i true)

theorem variesApart_sound {p q : Path} {l r : List Axis} {x y : Reading}
    (ok : variesApart p l r) (hx : Positioned p l x) (hy : Positioned q r y) :
    ∃ i, x (.axis i false) + y (.axis i false) ≠ x (.axis i true) + y (.axis i true) := by
  simp only [variesApart, Bool.and_eq_true, List.any_eq_true, decide_eq_true_eq] at ok
  obtain ⟨direct, pair, mem, size, flat⟩ := ok
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp mem
  obtain ⟨ha, hb⟩ := List.getElem?_zip_eq_some.mp hi
  refine ⟨i, ?_⟩
  rw [hy.flat i _ hb flat]
  exact fun h => hx.free direct i _ ha size (add_right_cancel h)

private theorem sum_models {p q : Path} {x y : Reading} (hx : Models p x) (hy : Models q y) :
    Models (sumPath p q) (x + y) := by
  refine ⟨?_, ?_, by simp [sumPath, inheritPaths]⟩
  · intro h
    simp only [sumPath, Bool.and_eq_true] at h
    exact add_pos (hx.pos h.1) (hy.pos h.2)
  · intro d h
    simp only [sumPath] at h
    split at h
    · rename_i he
      have hx' := hx.direction d h
      have hy' := hy.direction d ((beq_iff_eq.mp he).symm.trans h)
      cases d <;> exact add_lt_add hx' hy'
    · contradiction

/-- For an accepted marked addition of readings satisfying their local
    certificates on common assignments, at least one actual real sum is
    nonzero. This is not a theorem about formal components or independence,
    nor a verification of the graph-to-query translation. -/
theorem route_sound {p q out : Path} {l r : List Axis} {x y : Reading}
    (ok : route p q l r = some out) (mark : p.reduced || q.reduced)
    (hx : Models p x) (hy : Models q y) (ax : Positioned p l x) (ay : Positioned q r y) :
    Models out (x + y) ∧ ∃ i, x i + y i ≠ 0 := by
  have sum := sum_models hx hy
  have marked : (sumPath p q).reduced = true := by simpa [sumPath, inheritPaths] using mark
  simp only [route] at ok
  split at ok
  · rw [← Option.some.inj ok]
    refine ⟨sum, ?_⟩
    rename_i cert
    simp only [marked, Bool.not_true, Bool.false_or, Bool.or_eq_true, Option.isSome_iff_exists] at cert
    rcases cert with pos | ⟨d, h⟩
    · exact ⟨.high, (sum.pos pos).ne'⟩
    · have change := sum.direction d h
      by_contra! zero
      cases d <;> simp [Change, zero] at change
  · split at ok
    · rw [← Option.some.inj ok]
      refine ⟨⟨sum.pos, sum.direction, sum.factor⟩, ?_⟩
      rename_i cert
      by_contra! zero
      rcases Bool.or_eq_true_iff.mp cert with h | h
      · obtain ⟨i, ne⟩ := variesApart_sound h ax ay
        exact ne ((zero _).trans (zero _).symm)
      · obtain ⟨i, ne⟩ := variesApart_sound h ay ax
        apply ne
        simpa [add_comm] using (zero (.axis i false)).trans (zero (.axis i true)).symm
    · contradiction

/-- Under the graph incidence counts, follow an exclusive edge back to
    either a single-use first move here or an incoming exclusive edge. -/
theorem exclusive_sound {uses paramUses : Nat} {first : Bool} {parents : List Bool}
    (h : exclusive uses paramUses first parents) :
    uses = 1 ∧ ((paramUses = 1 ∧ first = true) ∨ true ∈ parents) := by
  simpa [exclusive] using h

/-- Equal slices on each axis imply equality on their product, by changing one coordinate at a time. -/
private theorem fibre {x : (Nat → Nat) → A} {axes : List Nat}
    (each : ∀ i ∈ axes, ∀ p q, (∀ j, j ≠ i → p j = q j) → x p = x q)
    (p q : Nat → Nat) (agree : ∀ j, j ∉ axes → p j = q j) : x p = x q := by
  induction axes generalizing p with
  | nil => exact congrArg x (funext fun j => agree j (by simp))
  | cons i axes ih =>
    let r := fun j => if j = i then q j else p j
    refine (each i (by simp) p r (fun j hj => by simp [r, hj])).trans ?_
    apply ih (fun j hj => each j (by simp [hj]))
    intro j hj
    by_cases h : j = i
    · simp [r, h]
    · simpa [r, h] using agree j (by simp [hj, h])

/-- The index map's centring contract is invariance under arbitrary shifts constant on each
    reduction fibre. For a covered operand, evaluate at zero with all other operands fixed.
    Coordinates can be extended to Nat by clamping on each nonempty axis. -/
theorem covered_sound {R B : Type} [AddZeroClass R] {axes copies : List Nat}
    (x : (Nat → Nat) → R) (F : ((Nat → Nat) → R) → B)
    (shift : ∀ u d, (∀ p q, (∀ j, j ∉ axes → p j = q j) → d p = d q) → F (u + d) = F u)
    (slices : ∀ i ∈ copies, ∀ p q, (∀ j, j ≠ i → p j = q j) → x p = x q)
    (ok : covered axes copies) : F x = F 0 ∧ ∀ u, F (u + x) = F u := by
  simp only [covered, Bool.and_eq_true, List.all_eq_true, List.contains_iff_mem] at ok
  have all := fun u => shift u x (fibre fun i hi => slices i (ok.2 i hi))
  exact ⟨by simpa using all 0, all⟩

/-- On a copied fibre, every shared coordinate jet J maps a constant
    perturbation to a constant perturbation. J may be the executed directional
    derivative, or the finite difference for a shift of the input. -/
theorem covered_scalar {B C : Type} {axes copies : List Nat}
    (J : A → B → C) (x : (Nat → Nat) → A) (d : (Nat → Nat) → B)
    (slices : ∀ i ∈ copies, ∀ p q, (∀ j, j ≠ i → p j = q j) → x p = x q)
    (ok : covered axes copies)
    (shift : ∀ p q, (∀ j, j ∉ axes → p j = q j) → d p = d q)
    (p q : Nat → Nat) (agree : ∀ j, j ∉ axes → p j = q j) :
    J (x p) (d p) = J (x q) (d q) := by
  simp only [covered, Bool.and_eq_true, List.all_eq_true, List.contains_iff_mem] at ok
  rw [fibre (fun i hi => slices i (ok.2 i hi)) p q agree, shift p q agree]

/-- A simultaneous permutation acts on the entire evaluation state (including
    inputs and storage). A kernel step appends one value to this state. Its
    contract is naturality for arbitrary relabellings respecting its local
    indices, or matching the stored and used actions on a port. -/
def Respects (axis : Nat) : Action → Prop
  | .symmetric => True
  | .indexed axes => axis ∉ axes
  | .port s u => (s = axis ↔ u = axis)
  | .table a rows => a = axis → Same rows

theorem permute_sound (axis : Nat) (π : A → A) (ops : List (Action × (A → A)))
    (law : ∀ op ∈ ops, Respects axis op.1 → ∀ x, op.2 (π x) = π (op.2 x))
    (ok : (ops.map Prod.fst).all (allows axis)) (x : A) :
    ops.foldl (fun a op => op.2 a) (π x) = π (ops.foldl (fun a op => op.2 a) x) := by
  induction ops generalizing x with
  | nil => rfl
  | cons op ops ih =>
    simp only [List.map_cons, List.all_cons, Bool.and_eq_true] at ok
    have localLaw : Respects axis op.1 := by
      have h := ok.1
      generalize op.fst = a at h ⊢
      cases a <;> simp [allows, Respects] at h ⊢ <;> try assumption
      · exact fun eq => same (h.resolve_left (by simp [eq]))
    simp only [List.foldl_cons, law op (by simp) localLaw]
    exact ih (fun o ho => law o (by simp [ho])) ok.2 _

variable {R : Type} [CommRing R]

def evalNode (g w : R) (v : Nat → R) : Pull → R
  | .seed => g
  | .neg x => -v x
  | .add x y => v x + v y
  | .weight x => v x * w

def value (st : Array R) (i : Nat) := st[i]?.getD 0

def eval (g w : R) (ns : List Pull) := ns.foldl (fun st n => st.push (evalNode g w (value st) n)) #[]

private theorem linear_sound {st : Array Coeff} {g w : R} {v : Nat → R}
    (ih : ∀ i a b, coeff st i = some (a,b) → v i = g * (a + b * w))
    {n : Pull} {a b : Int} (h : linear st n = some (a,b)) :
    evalNode g w v n = g * (a + b * w) := by
  cases n with
  | seed =>
    simp [linear] at h
    obtain ⟨rfl, rfl⟩ := h
    simp [evalNode]
  | neg x =>
    obtain ⟨⟨c,d⟩, eq, e⟩ := Option.map_eq_some_iff.mp h
    simp at e
    obtain ⟨rfl, rfl⟩ := e
    simp [evalNode, ih x c d eq]
    ring
  | add x y =>
    cases hx : coeff st x with
    | none => simp [linear, hx] at h
    | some p =>
      cases hy : coeff st y with
      | none => simp [linear, hx, hy] at h
      | some q =>
        obtain ⟨c,d⟩ := p
        obtain ⟨e,f⟩ := q
        simp [linear, hx, hy] at h
        obtain ⟨rfl, rfl⟩ := h
        simp [evalNode, ih x c d hx, ih y e f hy]
        ring
  | weight x =>
    cases hx : coeff st x with
    | none => simp [linear, hx] at h
    | some p =>
      obtain ⟨c,d⟩ := p
      by_cases hd : d = 0
      · subst d
        simp [linear, hx] at h
        obtain ⟨rfl, rfl⟩ := h
        simp [evalNode, ih x c 0 hx, mul_assoc]
      · simp [linear, hx, hd] at h

private theorem coefficients_sound (g w : R) (ns : List Pull) :
    ∀ i a b, coeff (coefficients ns) i = some (a,b) → value (eval g w ns) i = g * (a + b * w) := by
  induction ns using List.reverseRecOn with
  | nil => simp [coeff, coefficients]
  | append_singleton ns n ih =>
    have size : (eval g w ns).size = (coefficients ns).size := by
      clear ih
      induction ns using List.reverseRecOn <;> simp_all [eval, coefficients]
    intro i a b h
    have cs : coefficients (ns ++ [n]) = (coefficients ns).push (linear (coefficients ns) n) := by
      simp [coefficients]
    have vs : eval g w (ns ++ [n]) = (eval g w ns).push (evalNode g w (value (eval g w ns)) n) := by
      simp [eval]
    rw [cs] at h
    rw [vs]
    by_cases e : i = (coefficients ns).size
    · simp [coeff, e] at h
      rw [e, ← size]
      simpa [value] using linear_sound ih h
    · apply (show value _ i = value (eval g w ns) i by simp [value, Array.getElem?_push, size, e]).trans
      exact ih i a b (by simpa [coeff, Array.getElem?_push, e] using h)

/-- The selected adjoint applied at δw is exactly the Jacobian variation
    times the original seed, up to sign. No cancellation premise is needed. -/
theorem anchor_sound {ns : List Pull} {x y : Nat} (h : anchor ns x y) (g w δ : R) :
    value (eval g (w + δ) ns) x - value (eval g w ns) x = value (eval g δ ns) y ∨
    value (eval g (w + δ) ns) x - value (eval g w ns) x = -value (eval g δ ns) y := by
  simp only [anchor] at h
  split at h
  · rename_i a b d hx hy
    simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    rw [coefficients_sound g _ ns x _ _ hx, coefficients_sound g w ns x _ _ hx,
        coefficients_sound g δ ns y _ _ hy]
    rcases h.2 with rfl | rfl
    · left
      ring
    · right
      simp
      ring
  · contradiction

open TensorEngine.Core.Term

/-- On the smooth evaluable fragment, a constant adjoint slice kills
    every contrast between two of its coordinates. As in `support_sound`
    the codec supplies the projection, here of the input VJP; stopped
    operands stay fixed in both derivatives. -/
theorem contrast_zero {t : Valued} (ht : t.evaluable) (env : Env ℝ) (hs : t.Smooth env)
    {dy : Tensor ℝ} (hdy : Reads dy (· ∈ t.labelsOf t.term.root))
    {n i : Nat} {ls : List Nat} (hn : n < t.term.nodes.size) (leaf : t.nd n = .input i ls)
    {ns : List Slice} {slices : Nat → Nat → ℝ} (run : Execution slices fixed ns) (bad : ¬fixed 0)
    (ok : ∀ s ∈ read (ns.foldl step #[]) k, fixed s)
    (c : Nat → Coord) (inside : ∀ j l, l ∈ ls → c j l < env.ext l)
    (project : ∀ j, slices k j = t.vjpInput env dy i (ls.map (c j))) (a b : Nat) :
    HasDerivAt (fun s =>
      pair env.ext (t.labelsOf t.term.root) dy (t.evalHeld env (env.shift (Dir.single i (ls.map (c a))) s)) -
      pair env.ext (t.labelsOf t.term.root) dy (t.evalHeld env (env.shift (Dir.single i (ls.map (c b))) s))) 0 0 := by
  have deriv := fun j => t.vjpInput_hasDerivAt ht env hs hdy hn leaf (inside j)
  have h := (deriv a).sub (deriv b)
  rwa [← project, ← project, support_sound run bad k ok a b, sub_self] at h

end TensorEngine.Core.Copy
