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

/- Readings are shared by all branches at every coordinate. The common
   low assignment sets free data and free ordinary weights to zero; high
   sets them strictly positive. Fixed entries do not move. An axis probe
   reads two coordinates on one assignment. Domain, layout, feasibility
   of these assignments and the graph-to-query translation are premises. -/
inductive Probe where
  | low | high
  | axis (i : Nat) (second : Bool)

abbrev Reading := Probe → ℝ

def Change (down : Bool) (x : Reading) : Prop :=
  if down then x .high < x .low else x .low < x .high

def Starts (z : Bool) (a : ℝ) : Prop := if z then a = 0 else 0 < a

def ConstantSign (s : Bool) (x : Reading) :=
  (∀ i, x i = x .low) ∧ (if s then x .low < 0 else 0 < x .low)

structure Models (p : Path) (x : Reading) : Prop where
  pos : p.pos → 0 < x .high
  base : p.pos → Starts p.startsZero (x .low)
  zero : p.zero → ∀ i, x i = 0
  direction : ∀ d, p.direction = some d → Change d x
  factor : ∀ s, p.factor = some s → ConstantSign s x

variable {p q : Path} {x y : Reading}

private theorem Models.change (hx : Models p x) {d} (h : trend p = some d) : Change d x := by
  unfold trend at h
  split at h
  · rename_i cert
    obtain ⟨hp, hz⟩ := Bool.and_eq_true _ _ |>.mp cert
    have low := hx.base hp
    simp [Starts, hz] at low
    cases h
    simpa [Change, low] using hx.pos hp
  · exact hx.direction d h

private theorem Models.held (hx : Models p x) (h : Copy.fixed p) (i : Probe) : x i = x .low := by
  rcases Bool.or_eq_true_iff.mp h with z | f
  · rw [hx.zero z i, hx.zero z .low]
  obtain ⟨s, hs⟩ := Option.isSome_iff_exists.mp f
  exact (hx.factor s hs).1 i

/-- Only sources admitting the common low/high assignments get this certificate. -/
theorem source_sound {free pos : Bool} (x : Reading)
    (low : pos → x .low = 0) (high : pos → 0 < x .high) :
    Models (source free pos) x := by
  refine ⟨high, ?_, by simp [source], by simp [source], by simp [source]⟩
  intro h
  change pos = true at h
  simp [source, Starts, h, low h]

/-- A fixed scale of known sign may include a positive shape-dependent factor. -/
theorem literal_sound (q : ℚ) {c : ℝ} (pos : 0 < c) :
    Models (literal q) (fun _ => (q : ℝ) * c) := by
  have high (h : 0 < q) := mul_pos (show 0 < (q : ℝ) by exact_mod_cast h) pos
  refine ⟨fun h => high (of_decide_eq_true h), fun h => high (of_decide_eq_true h),
    ?_, by simp [literal], ?_⟩
  · simp [literal]
    rintro rfl
    simp
  · intro s hs
    by_cases zero : q = 0
    · simp [literal, zero] at hs
    simp [literal, zero] at hs
    subst s
    refine ⟨fun _ => rfl, ?_⟩
    by_cases h : q < 0
    · simpa [h] using mul_neg_of_neg_of_pos (show (q : ℝ) < 0 by exact_mod_cast h) pos
    · simpa [h] using high (lt_of_le_of_ne (le_of_not_gt h) (Ne.symm zero))

/-- Opaque nodes inherit marks but no variation or sign certificate. -/
theorem inheritPaths_sound (ps : List Path) (v : Reading) :
    ((inheritPaths ps).reduced = true ↔ ∃ p ∈ ps, p.reduced = true) ∧
    Models (inheritPaths ps) v := by
  simp [inheritPaths]
  constructor <;> simp

private theorem increasing_sound {f : Term.Fn} (h : increasing (some f)) :
    StrictMono (fun x : ℝ => f.apply [x]) := by
  cases f <;> simp [increasing] at h
  · exact Real.exp_strictMono
  · exact strictMono_id
  · exact tanh_strictMono
  · intro x y lt
    simpa only [Term.Fn.apply, Ops.sigmoid_real] using Real.sigmoid_strictMono lt

private theorem image_pos {f : Term.Fn} (h : (scalar (some f) [p]).pos) (hx : Models p x) :
    0 < f.apply [x .high] ∧ 0 < f.apply [x .low] := by
  simp only [scalar, Bool.or_eq_true, Bool.and_eq_true, Bool.not_eq_true'] at h
  rcases h with (h | h) | ⟨⟨h, hp⟩, hz⟩
  · have eq : f = .sigmoid := by cases f <;> first | rfl | contradiction
    subst f
    simp only [Term.Fn.apply, Ops.sigmoid_real]
    exact ⟨Real.sigmoid_pos _, Real.sigmoid_pos _⟩
  · have eq : f = .exp := by cases f <;> first | rfl | contradiction
    subst f
    exact ⟨Real.exp_pos _, Real.exp_pos _⟩
  · have eq : f = .rsqrt := by cases f <;> first | rfl | contradiction
    subst f
    have low := hx.base hp
    simp [Starts, hz] at low
    exact ⟨div_pos one_pos (Real.sqrt_pos.mpr (hx.pos hp)), div_pos one_pos (Real.sqrt_pos.mpr low)⟩

/-- Strict change transfers through an increasing executed kernel.
    Knowing only an image sign does not give a strict change. -/
theorem scalar_sound (f : Term.Fn) (hx : Models p x) :
    (scalar (some f) [p]).reduced = p.reduced ∧
    Models (scalar (some f) [p]) (fun i => f.apply [x i]) := by
  refine ⟨rfl, fun h => (image_pos h hx).1, fun h => (image_pos h hx).2,
    by simp [scalar, forget], ?_, by simp [scalar, forget]⟩
  intro d h
  simp only [scalar] at h
  split at h
  · rename_i ok
    have m := increasing_sound ok
    have hd := hx.change h
    cases d <;> exact m hd
  · contradiction

theorem negate_sound (hx : Models p x) : Models (negate p) (-x) := by
  refine ⟨by simp [negate, forget], by simp [negate, forget], ?_, ?_, ?_⟩
  · intro hz i
    simp [hx.zero hz i]
  · intro d h
    obtain ⟨s, hs, rfl⟩ := Option.map_eq_some_iff.mp h
    have hd := hx.change hs
    cases s <;> exact neg_lt_neg hd
  · intro d h
    obtain ⟨s, hs, rfl⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨eq, sign⟩ := hx.factor s hs
    refine ⟨fun i => by simp [eq i], ?_⟩
    cases s <;> simpa using sign

private theorem scale_change {d s : Bool} (h : Change d x) (c : ConstantSign s y) :
    Change (d != s) (x * y) := by
  obtain ⟨eq, sign⟩ := c
  cases d <;> cases s <;> simp [Change, eq .high] at h sign ⊢
  all_goals first | exact mul_lt_mul_of_pos_right h sign | exact mul_lt_mul_of_neg_right h sign

private theorem starts_mul {a b : Bool} {u v : ℝ} (hu : Starts a u) (hv : Starts b v) :
    Starts (a || b) (u * v) := by
  cases a <;> cases b <;> simp [Starts] at hu hv ⊢ <;> first | exact mul_pos hu hv | simp [hu, hv]

/-- Products inherit a strict direction from a fixed scale, or
    witness zero to positive motion by their two endpoint signs. -/
theorem multiply_sound (hx : Models p x) (hy : Models q y) (l r : Bool) :
    Models (multiply p q l r) (x * y) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro h
    have h' := Bool.and_eq_true _ _ |>.mp h
    exact mul_pos (hx.pos h'.1) (hy.pos h'.2)
  · intro h
    have h' := Bool.and_eq_true _ _ |>.mp h
    exact starts_mul (hx.base h'.1) (hy.base h'.2)
  · intro h i
    rcases Bool.or_eq_true_iff.mp h with a | b
    · simp [hx.zero a i]
    · simp [hy.zero b i]
  · intro d h
    cases hs : p.factor with
    | some s =>
      simp only [multiply, hs] at h
      obtain ⟨v, hv, rfl⟩ := Option.map_eq_some_iff.mp h
      rw [mul_comm]
      exact scale_change (hy.change hv) (hx.factor s hs)
    | none =>
      cases ht : q.factor with
      | none => simp [multiply, hs, ht] at h
      | some t =>
        simp only [multiply, hs, ht] at h
        obtain ⟨v, hv, rfl⟩ := Option.map_eq_some_iff.mp h
        exact scale_change (hx.change hv) (hy.factor t ht)
  · intro d h
    simp only [multiply, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨s, hs, t, ht, rfl⟩ := h
    obtain ⟨ex, sx⟩ := hx.factor s hs
    obtain ⟨ey, sy⟩ := hy.factor t ht
    refine ⟨fun i => by simp [ex i, ey i], ?_⟩
    cases s <;> cases t <;> simp at sx sy ⊢ <;>
      first | exact mul_pos sx sy | exact mul_pos_of_neg_of_neg sx sy |
        exact mul_neg_of_pos_of_neg sx sy | exact mul_neg_of_neg_of_pos sx sy

/-- Monotone rounding fixing the integer endpoints puts every read
    of the certified unit-stride interval inside the source. -/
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

/-- A restriction cannot reuse a two-coordinate witness. A pure
    reindexing keeps pointwise certificates on the selected entry.
    A surviving total belongs to the supplied kept list; the projection
    must ensure those labels really carry whole fibres. -/
theorem move_sound {out : Path} {inserts : Bool} {kept : List Nat}
    (ok : move p inserts kept = some out) (read : inserts = false → Models p x) :
    p.contrast = false ∧ Models out x ∧
      (out.total ≠ 0 → p.total = out.total ∧ out.total ∈ kept) := by
  cases hc : p.contrast <;> cases he : inserts <;> simp [move, hc, he] at ok
  · subst out
    have h := read he
    refine ⟨rfl, ⟨h.pos, h.base, h.zero, h.direction, h.factor⟩, ?_⟩
    by_cases h : p.total ∈ kept <;> simp [h]
  · subst out
    refine ⟨rfl, ?_, by simp [forget]⟩
    constructor <;> simp [forget]

/-- A fixed positive total is preserved under a positive scalar multiplier
    common to all entries. The scalar flags mean rank-zero operands. -/
theorem total_scale {n axis : Nat} {l r : Bool} (v w : Fin n → Reading)
    (cert : (multiply p q l r).total = axis) (nz : axis ≠ 0)
    (left : p.total = axis → ConstantSign false (fun k => ∑ i, v i k))
    (right : q.total = axis → ConstantSign false (fun k => ∑ i, w i k))
    (sv : l → ∃ c, Models p c ∧ ∀ i, v i = c)
    (sw : r → ∃ c, Models q c ∧ ∀ i, w i = c) :
    ConstantSign false (fun k => ∑ i, v i k * w i k) := by
  simp only [multiply] at cert
  split at cert
  · rename_i h
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨c, hc, eq⟩ := sv h.1
    have factor := hc.factor false h.2
    have total := right cert
    simp only [eq, ← Finset.mul_sum]
    exact ⟨fun j => congrArg₂ (· * ·) (factor.1 j) (total.1 j), mul_pos factor.2 total.2⟩
  split at cert
  · rename_i h
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨c, hc, eq⟩ := sw h.1
    have factor := hc.factor false h.2
    have total := left cert
    simp only [eq, ← Finset.sum_mul]
    exact ⟨fun j => congrArg₂ (· * ·) (total.1 j) (factor.1 j), mul_pos total.2 factor.2⟩
  exact False.elim (nz cert.symm)

/-- Concatenating whole fibres along the certified axis adds their
    constant positive totals. No statement about other axes. -/
theorem total_join {ps : List Path} {out : Path} {deps : List Nat} {axis : Nat}
    (ok : joined ps deps axis = some out) (nz : out.total ≠ 0)
    (sizes : Fin ps.length → Nat)
    (v : (i : Fin ps.length) → Fin (sizes i) → Reading)
    (totals : ∀ i, ps[i].total = axis → ConstantSign false (fun k => ∑ j, v i j k)) :
    out.total = axis ∧ ConstantSign false (fun k => ∑ i, ∑ j, v i j k) := by
  simp only [joined] at ok
  split at ok
  · contradiction
  rw [← Option.some.inj ok] at nz ⊢
  split at nz
  · rename_i h
    have e := h
    simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff,
      List.all_eq_true, beq_iff_eq] at e
    have : Nonempty (Fin ps.length) := Fin.pos_iff_nonempty.mp (List.length_pos_iff.mpr e.1)
    have each := fun i => totals i (e.2 _ (List.get_mem ps i))
    refine ⟨by simp [h], fun k => Finset.sum_congr rfl fun i _ => (each i).1 k, ?_⟩
    exact Finset.sum_pos (fun i _ => (each i).2) Finset.univ_nonempty
  contradiction

/-- Entrywise witnesses for any selected part of a concatenation. -/
theorem joined_sound {ps : List Path} {out : Path} {deps : List Nat} {axis : Nat}
    (ok : joined ps deps axis = some out) (choice : p ∈ ps) (hx : Models p x) :
    Models out x := by
  simp only [joined] at ok
  split at ok
  · contradiction
  rw [← Option.some.inj ok]
  refine ⟨?_, ?_, by simp [inheritPaths], by simp [inheritPaths], by simp [inheritPaths]⟩
  · intro h
    simp only [Bool.and_eq_true, List.all_eq_true] at h
    exact hx.pos (h.1.2 _ choice)
  · intro h
    simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', List.all_eq_true] at h
    have eq : (ps.all Path.startsZero) = p.startsZero := by
      rcases h.2 with z | z
      · exact (List.all_eq_true.mpr z).trans (z _ choice).symm
      · have : p.startsZero = false := by
          cases hpos : p.startsZero
          · rfl
          · exact False.elim (Bool.false_ne_true (z.symm.trans (List.any_eq_true.mpr ⟨p,choice,hpos⟩)))
        simp [this]
        exact ⟨p, choice, this⟩
    rw [eq]
    exact hx.base (h.1.2 _ choice)

/-- Sum and mean over nonempty fibres. A fixed-total certificate
    applies only if the actual reduction axis is the certified axis. -/
theorem reduce_sound {out : Path} {deps : List Nat} {n axis : Nat} [NeZero n]
    (ok : reduce p deps axis = some out) (v : Fin n → Reading) (hv : ∀ i, Models p (v i))
    (total : axis ≠ 0 → p.total = axis → ConstantSign false (fun k => ∑ i, v i k))
    {c : ℝ} (pos : 0 < c) :
    out.reduced = (deps.isEmpty || p.reduced) ∧
    Models out (fun j => c * ∑ i, v i j) := by
  simp only [reduce] at ok
  split at ok
  · contradiction
  rw [← Option.some.inj ok]
  refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
  · exact fun h => mul_pos pos (Finset.sum_pos (fun i _ => (hv i).pos h) Finset.univ_nonempty)
  · intro h
    have step := fun i => (hv i).base h
    cases hz : p.startsZero <;> simp [Starts, hz] at step ⊢
    · exact mul_pos pos (Finset.sum_pos (fun i _ => step i) Finset.univ_nonempty)
    · simp [step]
  · intro hz k
    simp [fun i => (hv i).zero hz k]
  · intro d hd
    have step := fun i => (hv i).direction d hd
    cases d <;> apply mul_lt_mul_of_pos_left _ pos <;>
      exact Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => step i
  · intro s h
    split at h
    · rename_i cert
      simp only [Bool.and_eq_true, bne_iff_ne, beq_iff_eq] at cert
      have eq := total cert.1 cert.2
      cases h
      exact ⟨fun j => congrArg (c * ·) (eq.1 j), mul_pos pos eq.2⟩
    · contradiction

/-- For an actual contraction of nonempty fibres, each positive
    ordinary factor has certified endpoint signs. A selector is
    nonnegative with a hit at both assignments. A zero ordinary factor
    at low makes the whole contraction zero there. -/
theorem contract_sound {args : List (Bool × Path)} {n : Nat}
    (value : Fin args.length → Fin n → Reading)
    (ordinary : ∀ j, args[j].1 = false → ∀ i, Models args[j].2 (value j i))
    (hot : ∀ j, args[j].1 → ∀ i k, 0 ≤ value j i k)
    (hit : ∀ k, ∃ i, ∀ j, args[j].1 → 0 < value j i k) :
    ((contract args).reduced = true ↔ ∃ a ∈ args, a.2.reduced = true) ∧
    Models (contract args) (fun k => ∑ i, ∏ j, value j i k) := by
  have good (k : Probe) (h : ∀ j, args[j].1 = false → ∀ i, 0 < value j i k) :
      0 < ∑ i, ∏ j, value j i k := by
    obtain ⟨i, hi⟩ := hit k
    apply Finset.sum_pos'
    · intro r _
      apply Finset.prod_nonneg
      intro j _
      cases hj : args[j].1
      · exact (h j hj r).le
      · exact hot j hj r k
    · refine ⟨i, Finset.mem_univ _, Finset.prod_pos fun j _ => ?_⟩
      cases hj : args[j].1
      · exact h j hj i
      · exact hi j hj
  have pos (ok : (contract args).pos) (j : Fin args.length) (h : args[j].1 = false) :
      args[j].2.pos = true := by
    simp only [contract, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true] at ok
    exact (ok.2 _ (List.get_mem args j)).resolve_left (by simpa using h)
  refine ⟨by simp [contract, inheritPaths], ?_, ?_, by simp [contract, inheritPaths],
    by simp [contract, inheritPaths], by simp [contract, inheritPaths]⟩
  · exact fun ok => good .high (fun j h i => (ordinary j h i).pos (pos ok j h))
  · intro ok
    unfold Starts
    split
    · rename_i someZero
      simp only [contract, List.any_eq_true, Bool.and_eq_true, Bool.not_eq_true'] at someZero
      obtain ⟨a, ha, notHot, z⟩ := someZero
      obtain ⟨j, rfl⟩ := List.mem_iff_get.mp ha
      apply Finset.sum_eq_zero
      intro i _
      apply Finset.prod_eq_zero (Finset.mem_univ j)
      have h := (ordinary j notHot i).base (pos ok j notHot)
      have hz : args[j].2.startsZero = true := z
      rw [hz] at h
      exact h
    · rename_i nz
      apply good
      intro j h i
      have z : args[j].2.startsZero = false := by
        cases hz : args[j].2.startsZero
        · rfl
        · exact False.elim (nz (List.any_eq_true.mpr ⟨_, List.get_mem args j,
            Bool.and_eq_true _ _ |>.mpr ⟨by simpa using h, hz⟩⟩))
      have low := (ordinary j h i).base (pos ok j h)
      rw [z] at low
      exact low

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

private theorem starts_add {a b : Bool} {u v : ℝ} (hu : Starts a u) (hv : Starts b v) :
    Starts (a && b) (u + v) := by
  cases a <;> cases b <;> simp [Starts] at hu hv ⊢ <;> linarith

private theorem sum_models (hx : Models p x) (hy : Models q y) :
    Models (sumPath p q) (x + y) := by
  refine ⟨?_, ?_, by simp [sumPath, inheritPaths], ?_, ?_⟩
  · intro h
    simp only [sumPath, Bool.and_eq_true] at h
    exact add_pos (hx.pos h.1) (hy.pos h.2)
  · intro h
    simp only [sumPath, Bool.and_eq_true] at h
    exact starts_add (hx.base h.1) (hy.base h.2)
  · intro d h
    simp only [sumPath] at h
    split at h
    · rename_i he
      simpa [Change, hx.held he .high] using hy.change h
    split at h
    · rename_i he
      simpa [Change, hy.held he .high] using hx.change h
    split at h
    · rename_i he
      have hx' := hx.change h
      have hy' := hy.change ((beq_iff_eq.mp he).symm.trans h)
      cases d <;> exact add_lt_add hx' hy'
    · contradiction
  · intro s h
    simp only [sumPath] at h
    split at h
    · rename_i hz
      have eq : x = 0 := funext (hx.zero hz)
      rw [eq, zero_add]
      exact hy.factor s h
    split at h
    · rename_i hz
      have eq : y = 0 := funext (hy.zero hz)
      rw [eq, add_zero]
      exact hx.factor s h
    split at h
    · rename_i same
      obtain ⟨ex, sx⟩ := hx.factor s h
      obtain ⟨ey, sy⟩ := hy.factor s ((beq_iff_eq.mp same).symm.trans h)
      refine ⟨fun i => congrArg₂ (· + ·) (ex i) (ey i), ?_⟩
      cases s <;> simp at sx sy ⊢ <;> linarith
    · contradiction

/-- An accepted marked addition of readings satisfying their local
    certificates on common assignments is either a signed nonzero
    constant or differs on two probes. In particular it cannot vanish
    identically. The codec, DAG translation and common feasibility of
    the port/kernel readings are hypotheses, not proved by this result. -/
theorem route_sound {out : Path} {l r : List Axis}
    (ok : route p q l r = some out) (mark : p.reduced || q.reduced)
    (hx : Models p x) (hy : Models q y) (ax : Positioned p l x) (ay : Positioned q r y) :
    Models out (x + y) ∧
    ((∃ s, ConstantSign s (x + y)) ∨ ∃ i j, x i + y i ≠ x j + y j) := by
  have sum := sum_models hx hy
  have marked : (sumPath p q).reduced = true := by simpa [sumPath, inheritPaths] using mark
  simp only [route] at ok
  split at ok
  · rw [← Option.some.inj ok]
    refine ⟨sum, ?_⟩
    rename_i cert
    simp only [marked, Bool.not_true, Bool.false_or, Bool.or_eq_true, Option.isSome_iff_exists] at cert
    rcases cert with ⟨s, h⟩ | ⟨d, h⟩
    · exact Or.inl ⟨s, sum.factor s h⟩
    · have change := sum.direction d h
      right
      refine ⟨.low, .high, ?_⟩
      cases d
      · exact ne_of_lt change
      · exact ne_of_gt change
  · split at ok
    · rw [← Option.some.inj ok]
      refine ⟨⟨sum.pos, sum.base, sum.zero, sum.direction, sum.factor⟩, Or.inr ?_⟩
      rename_i cert
      rcases Bool.or_eq_true_iff.mp cert with h | h
      · obtain ⟨i, ne⟩ := variesApart_sound h ax ay
        exact ⟨_, _, ne⟩
      · obtain ⟨i, ne⟩ := variesApart_sound h ay ax
        exact ⟨.axis i false, .axis i true, by simpa [add_comm] using ne⟩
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
