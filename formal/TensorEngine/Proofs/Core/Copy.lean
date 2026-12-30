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

/-- Source and mark transport through any scalar node, with no
    assumption of independence between two deterministic evaluations. -/
theorem scalar_sound (f : Option Term.Fn) (xs : Origin) :
    (∀ k, k ∈ sources (scalar f xs) ↔ ∃ a ∈ xs, k ∈ sources a) ∧
    ((scalar f xs).reduced = true ↔ ∃ a ∈ xs, a.reduced = true) ∧
    ((scalar f xs).pos → positive xs ∧
      ∃ g, f = some g ∧ ∀ z : ℝ, 0 < z → 0 < g.apply [z]) := by
  refine ⟨?_, ?_, ?_⟩
  · simp [scalar, sources, Function.comp_def]
  · simp [scalar]
  · intro h
    simp only [scalar, Bool.and_eq_true] at h
    have eq : f = some .rsqrt := by
      have test := h.1
      cases f with
      | none => contradiction
      | some g => cases g <;> first | rfl | contradiction
    refine ⟨h.2, .rsqrt, eq, ?_⟩
    intro z hz
    exact div_pos one_pos (Real.sqrt_pos.mpr hz)

/-- The witness is at one common assignment to the free inputs and
    parameters, not a separate choice of values for each summand. -/
theorem positive_sound {xs : Origin} (ok : positive xs)
    (value : Fin xs.length → ℝ) (law : ∀ i, xs[i].pos → 0 < value i) :
    0 < ∑ i, value i := by
  simp only [positive, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff,
    List.all_eq_true] at ok
  have : Nonempty (Fin xs.length) := Fin.pos_iff_nonempty.mp (List.length_pos_iff.mpr ok.1)
  exact Finset.sum_pos (fun i _ => law i (ok.2 _ (List.get_mem xs i))) Finset.univ_nonempty

/-- The selected branch may be different at each reduced index.
    A positive aggregate covers every such selection on a nonempty fibre. -/
theorem aggregate_sound (xs : Choices) (deps : List Nat) {n : Nat} [NeZero n]
    (part : Fin n → Origin) (choice : ∀ i, part i ∈ xs)
    (value : Fin n → ℝ) (law : ∀ i, positive (part i) → 0 < value i) :
    (∀ k, k ∈ sources (aggregate xs deps) ↔ ∃ x ∈ xs, ∃ a ∈ x, k ∈ sources a) ∧
    ((aggregate xs deps).reduced = true ↔ deps = [] ∨ ∃ x ∈ xs, ∃ a ∈ x, a.reduced = true) ∧
    ((aggregate xs deps).pos → 0 < ∑ i, value i) := by
  refine ⟨?_, ?_, ?_⟩
  · intro k
    change k ∈ sources (scalar none xs.flatten) ↔ _
    rw [(scalar_sound _ _).1]
    simp only [List.mem_flatten]
    grind
  · change (deps.isEmpty || (scalar none xs.flatten).reduced) = true ↔ _
    rw [Bool.or_eq_true, (scalar_sound _ _).2.1]
    simp only [List.mem_flatten, show deps.isEmpty = true ↔ deps = [] by cases deps <;> simp]
    grind
  · intro ok
    simp only [aggregate, Bool.and_eq_true, List.all_eq_true] at ok
    exact Finset.sum_pos (fun i _ => law i (ok.2 _ (choice i))) Finset.univ_nonempty

/-- Unresolved block provenance survives an accepted aggregation.
    If any contribution was marked, or this reduction marks it, every
    possible piece has the positive certificate required by aggregate_sound. -/
theorem reduce_sound {xs out : Choices} {deps : List Nat}
    (ok : reduce xs deps = some out)
    (block : ∃ x ∈ xs, ∃ a ∈ x, a.block = true) :
    out = [[aggregate xs deps]] ∧ (aggregate xs deps).block = true ∧
    (deps = [] ∨ (∃ x ∈ xs, ∃ a ∈ x, a.reduced = true) →
      ∀ x ∈ xs, positive x = true) := by
  have hb : xs.flatten.any Ray.block = true := by
    simp only [List.any_eq_true, List.mem_flatten]
    grind
  have keep : (aggregate xs deps).block = true := hb
  simp only [reduce, hb, Bool.not_true, Bool.and_false, Bool.false_eq_true, ite_false, keep,
    Bool.true_and] at ok
  split at ok
  · contradiction
  rename_i checked
  refine ⟨(Option.some.inj ok).symm, keep, ?_⟩
  intro marked
  have mark : (aggregate xs deps).reduced = true := by
    change (deps.isEmpty || (scalar none xs.flatten).reduced) = true
    rw [Bool.or_eq_true, (scalar_sound _ _).2.1]
    simp only [List.mem_flatten, show deps.isEmpty = true ↔ deps = [] by cases deps <;> simp]
    grind
  have pos : (aggregate xs deps).pos = true := by simpa [mark] using checked
  simp only [aggregate, Bool.and_eq_true, List.all_eq_true] at pos
  exact pos.2

/-- At the same assignment, each ordinary factor is positive. A lookup
    has a nonnegative selector with a hit in the contraction fibre. No
    contraction, including one with unit weights, loses an input mark. -/
theorem contract_sound {args : List (Bool × Choices)} {n : Nat}
    (value : Fin args.length → Fin n → ℝ)
    (ordinary : ∀ j, args[j].1 = false → args[j].2 ≠ [] →
      (∀ x ∈ args[j].2, positive x = true) → ∀ i, 0 < value j i)
    (hot : ∀ j, args[j].1 → ∀ i, 0 ≤ value j i)
    (hit : ∃ i, ∀ j, args[j].1 → 0 < value j i) :
    ((contract args).reduced = true ↔ ∃ a ∈ (args.flatMap Prod.snd).flatten, a.reduced = true) ∧
    ((contract args).pos → 0 < ∑ i, ∏ j, value j i) := by
  refine ⟨(scalar_sound none _).2.1, ?_⟩
  intro ok
  simp only [contract, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true',
    List.isEmpty_eq_false_iff] at ok
  have pos (j : Fin args.length) (h : args[j].1 = false) :=
    ordinary j h (ok.2 _ (List.get_mem args j)).1
      ((ok.2 _ (List.get_mem args j)).2.resolve_left (by simpa using h))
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

private theorem increasing_sound {f : Term.Fn} (h : increasing (some f)) :
    StrictMono (fun x : ℝ => f.apply [x]) := by
  cases f <;> simp [increasing] at h
  · exact Real.exp_strictMono
  · exact strictMono_id
  · exact tanh_strictMono
  · intro x y lt
    simpa only [Term.Fn.apply, Ops.sigmoid_real] using Real.sigmoid_strictMono lt

def signed (flip : Bool) (x : ℝ) := if flip then -x else x

/-- On two ordered readings of the underlying monomial, the signed
    change of the actual unary kernel has the recorded direction. An
    outer sign and positive scaling include subtraction and copied means.
    Two changes with the same direction cannot cancel. -/
theorem ordered_sound {f : Term.Fn} {xs : Origin} (h : (scalar (some f) xs).ordered)
    (flip : Bool) {c x y : ℝ} (pos : 0 < c) (lt : x < y) :
    (∃ a k, xs = [a] ∧ a.powers = [(k, 1)]) ∧
    let value := fun z => c * signed flip (f.apply [signed (xs.any Ray.negative) z])
    0 < signed ((scalar (some f) xs).negative != flip) (value y - value x) := by
  have facts := h
  simp only [scalar, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at facts
  obtain ⟨⟨⟨⟨⟨inc, one⟩, key⟩, powers⟩, _⟩, _⟩ := facts
  obtain ⟨a, ha⟩ := List.length_eq_one_iff.mp one
  obtain ⟨k, hk⟩ := List.length_eq_one_iff.mp key
  refine ⟨⟨a, k, ha, ?_⟩, ?_⟩
  · simpa only [hk, List.map_cons, List.map_nil] using powers a (by simp [ha])
  have mono := increasing_sound inc
  have neg : (scalar (some f) xs).negative = xs.any Ray.negative := by
    change ((scalar (some f) xs).ordered && xs.any Ray.negative) = xs.any Ray.negative
    rw [h, Bool.true_and]
  dsimp only
  rw [neg]
  cases hd : xs.any Ray.negative <;> cases flip <;> simp only [signed, Bool.false_eq_true,
    ite_true, ite_false, bne_self_eq_false, Bool.false_bne, Bool.true_bne, Bool.not_false,
    mul_neg, neg_sub, neg_sub_neg] <;> apply sub_pos.mpr <;> apply mul_lt_mul_of_pos_left _ pos
  all_goals first | exact mono lt | exact mono (neg_lt_neg lt)

/-- A direct free port can be assigned unequal entries on a nontrivial
    axis. Even a shift depending on the entire input cannot cancel them
    both if it is constant along that axis. No converse to support_sound. -/
theorem variesApart_sound {a b : Ray} (ok : variesApart a b)
    (shift : ((Nat → Nat) → ℝ) → (Nat → Nat) → ℝ)
    (fixed : ∀ i : Nat, b.profile[i]? = some false → ∀ x p q,
      (∀ j, j ≠ i → p j = q j) → shift x p = shift x q) :
    a.direct = true ∧ ∃ i : Nat, a.profile[i]? = some true ∧ b.profile[i]? = some false ∧
      ∃ (x : (Nat → Nat) → ℝ) (p : Nat → Nat), x p + shift x p ≠ 0 := by
  simp only [variesApart, Bool.and_eq_true, List.any_eq_true, Bool.not_eq_true'] at ok
  obtain ⟨direct, ⟨u, v⟩, mem, hu, hv⟩ := ok
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp mem
  obtain ⟨ha, hb⟩ := List.getElem?_zip_eq_some.mp hi
  change u = true at hu
  change v = false at hv
  subst u v
  let x := fun p : Nat → Nat => (p i : ℝ)
  let p := fun _ : Nat => 0
  let q := fun j : Nat => if j = i then 1 else 0
  refine ⟨direct, i, ha, hb, x, ?_⟩
  have eq := fixed i hb x p q (fun j hj => by simp [p, q, hj])
  by_contra! h
  have hp := h p
  have hq := h q
  rw [← eq] at hq
  simp [x, p, q] at hp hq
  linarith

/-- The signed coordinate of one summand along a reference ray. -/
def component (x : Ray) (gain : Ray → ℝ) (y : Ray) :=
  if x.powers = y.powers ∧ x.profile = y.profile then
    (if x.negative = y.negative then gain y else -gain y)
  else 0

/-- An accepted marked formal sum has a common positivity witness or
    checks scalar pairs before deduplication, and has a formal component positive for any
    positive ray magnitudes. Neither property asserts independence of
    numerical activations or verifies the DAG projection. -/
theorem route_sound {x y out : Origin} {left right : List Bool}
    (ok : route x y left right = some out)
    (marked : ∃ a ∈ located x left ++ located y right, a.reduced = true)
    (gain : Ray → ℝ) (pos : ∀ a, 0 < gain a) :
    (positive (located x left ++ located y right) = true ∨
    (located x left ++ located y right).Pairwise (fun a b =>
      (a.indirect = true ∨ b.indirect = true) →
      (a.block = true ∨ b.block = true ∨ (sources a = [] ∧ sources b = []) ∨
        ∃ k ∈ sources a, k ∈ sources b) →
        variesApart a b = true ∨ variesApart b a = true ∨
          (a.ordered = true ∧ b.ordered = true ∧ a.negative = b.negative))) ∧
    ∃ a ∈ out, 0 < (out.map (component a gain)).sum := by
  let terms := located x left ++ located y right
  let rays := terms.eraseDups
  have mark : rays.any Ray.reduced = true := by simpa [rays, terms] using marked
  change (if rays.any Ray.reduced && ((!positive terms && !decide (terms.Pairwise fun a b => compatible a b = true)) ||
          rays.all (fun a => rays.any (opposes a))) then none else some rays) = some out at ok
  split at ok
  · contradiction
  rename_i accept
  rw [← Option.some.inj ok]
  simp only [mark, Bool.true_and, Bool.or_eq_true, not_or] at accept
  refine ⟨?_, ?_⟩
  · by_cases hp : positive terms = true
    · exact Or.inl hp
    have good : terms.Pairwise (fun a b => compatible a b = true) := by
      simpa [hp] using accept.1
    refine Or.inr (good.imp ?_)
    intro a b hab hi shared
    have hc : common a b = true := by simpa [common, or_assoc] using shared
    rcases hi with hi | hi <;> simpa [compatible, hi, hc, or_assoc, and_assoc] using hab
  have sep := accept.2
  simp only [List.all_eq_true, List.any_eq_true] at sep
  push Not at sep
  obtain ⟨a, ha, lone⟩ := sep
  have nonneg : ∀ b ∈ rays, 0 ≤ component a gain b := by
    intro b hb
    unfold component
    split
    · rename_i same
      have agree : a.negative = b.negative := by
        simpa [opposes, same.1, same.2] using lone b hb
      rw [ite_eq_left agree]
      exact (pos b).le
    · exact le_rfl
  have ha' : 0 < component a gain a := by simpa [component] using pos a
  refine ⟨a, ha, ha'.trans_le (List.single_le_sum ?_ _ (List.mem_map.mpr ⟨a, ha, rfl⟩))⟩
  intro v hv
  obtain ⟨b, hb, rfl⟩ := List.mem_map.mp hv
  exact nonneg b hb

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
