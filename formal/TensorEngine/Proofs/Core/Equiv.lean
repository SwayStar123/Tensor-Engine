import TensorEngine.Core.Initial
import TensorEngine.Core.Homogeneous
import TensorEngine.Core.Translation
import TensorEngine.Core.Equiv
import TensorEngine.Proofs.Core.Support

namespace TensorEngine.Core.Equiv.Sign

open Support

variable {R : Type*} [CommRing R] [Algebra ℚ R]

def Holds (s : Sign) (v w : R) : Prop :=
  match s with
  | .unknown => True
  | .zero => v = 0 ∧ w = 0
  | .odd => w = -v
  | .even => w = v

/-- At every node, not just the root. The kernel contract is Support's interpretation:
    reductions and moves are linear maps, products are pointwise on broadcast entries,
    contractions bilinear and the named odd and even functions satisfy their equations. -/
theorem sign_sound (c : Code) (I : Interp R)
    (hi : ∀ k (hk : k < c.ops.reverse.length), I.Parity k c.ops.reverse[k])
    (i : ℕ) (σ τ : ℕ → ℤ) (hs : Signs σ) (ht : Signs τ) (h : τ 0 = -σ 0) :
    Holds (c.sign i) ((values I σ c.ops.reverse).getD (c.ref i) 0)
      ((values I τ c.ops.reverse).getD (c.ref i) 0) := by
  have inv := run_sound I c.ops.reverse inv_nil (by simpa using hi) c.sound
  obtain ⟨f, hf⟩ := inv.has (c.ref i)
  dsimp only at hf
  rw [hf σ hs, hf τ ht]
  have one (ρ : ℕ → ℤ) : sgn ρ 1 = ρ 0 := sgn_gen ρ 0
  unfold Code.sign classify
  split <;> simp_all [Holds, sgn_zero]

omit [Algebra ℚ R] in
/-- A validated state parity at the zero start and after a step holds at any scan length. -/
theorem scan_sound (s : Sign) (step other : ℕ → R → R)
    (preserves : ∀ i a b, Holds s a b → Holds s (step i a) (other i b)) (is : List ℕ) :
    Holds s (is.foldl (fun x i => step i x) 0) (is.foldl (fun x i => other i x) 0) := by
  suffices ∀ a b, Holds s a b → Holds s (is.foldl (fun x i => step i x) a)
      (is.foldl (fun x i => other i x) b) from this 0 0 (by cases s <;> simp [Holds])
  induction is with
  | nil => exact fun _ _ h => h
  | cons i _ ih => exact fun a b h => ih _ _ (preserves i a b h)

/-- The two evaluations of the support program on a flipped and an
    unflipped input, with the functional equations of its atoms. -/
def Represents (c : Code) (i : ℕ) (x y : R) : Prop :=
  ∃ (I : Interp R) (σ τ : ℕ → ℤ),
    (∀ k (hk : k < c.ops.reverse.length), I.Parity k c.ops.reverse[k]) ∧
    Signs σ ∧ Signs τ ∧ τ 0 = -σ 0 ∧
    (values I σ c.ops.reverse).getD (c.ref i) 0 = x ∧
    (values I τ c.ops.reverse).getD (c.ref i) 0 = y

lemma Represents.sound {c : Code} {i : ℕ} {x y : R} (h : Represents c i x y) :
    Holds (c.sign i) x y := by
  obtain ⟨I, σ, τ, parity, hs, ht, flip, rfl, rfl⟩ := h
  exact sign_sound c I parity i σ τ hs ht flip

theorem result_sound (p : Program) (inputs : Array Sign) (x y : R)
    (sem : ∀ w : Witness p inputs, witness p inputs = some w → Represents w.code p.t.root x y) :
    Holds (result p inputs) x y := by
  cases h : witness p inputs with
  | none => simp [result, h, Holds]
  | some w => simpa [result, h] using (sem w h).sound

/-- At the transpose read the evaluation includes the extra contraction
    against the history. It is not the parity of the matrix slot alone. -/
theorem corrected_sound (y x w fed : Sign) (own : Bool) (a b : R)
    (sem : ∀ c, correction y x w fed own = some c → Represents c 0 a b) :
    Holds (corrected y x w fed own) a b := by
  cases h : correction y x w fed own with
  | none => simp [corrected, h, Holds]
  | some c => simpa [corrected, h] using (sem c h).sound

theorem oddSlots_sound {p : Program} {j : ℕ} (declared : j ∈ oddSlots p) (x y : R)
    (sem : ∀ w : Witness p ((Array.replicate p.count .even).set! j .odd),
      witness p _ = some w → Represents w.code p.t.root x y) : y = -x := by
  have odd := (List.mem_filter.mp declared).2
  simp only [beq_iff_eq] at odd
  have h := result_sound p _ x y sem
  rw [odd] at h
  exact h

/-- The closure check on the compiled body proves preservation of the
    proposed state character. Zero matches both choices of character. -/
theorem feedback_sound {p : Program} {inputs : Array Sign} (w : Witness p inputs)
    {ls args slots : List ℕ} {state nx out : ℕ}
    (loop : Term.Node.recur ls args state slots nx out ∈ p.t.nodes.toList)
    (left right : ℕ → R → R)
    (step : ∀ i a b, Holds w.state a b → Represents w.code nx (left i a) (right i b)) (is : List ℕ) :
    Holds w.state (is.foldl (fun x i => left i x) 0) (is.foldl (fun x i => right i x) 0) := by
  have closure := w.inductiveStep
  unfold closed at closure
  have ok := List.all_eq_true.mp closure _ loop
  simp only [Bool.or_eq_true, beq_iff_eq] at ok
  apply scan_sound
  intro i a b hab
  have h := (step i a b hab).sound
  rcases ok with (u | same) | zero
  · rw [u]
    trivial
  · rwa [same] at h
  · rw [zero] at h
    obtain ⟨hl,hr⟩ := h
    rw [hl,hr]
    cases w.state <;> simp [Holds]

omit [Algebra ℚ R] in
theorem spread_sound (s : Sign) (x y : R) (h : Holds s x y) :
    Holds (ownMixed s) x y := by
  cases s <;> simp_all [Holds, ownMixed]

/-- On parameter-free paths the init action is the compiled sign action.
    A growing reduction can only forget a local character. -/
theorem initial_constant_sound (p : Program) (xs : Array Sign) (law : Law)
    (own : Bool) (w fed : Sign) (x y : R)
    (noParam : p.param = false) (src : (projection p).source = .constant)
    (sem : ∀ a : Witness p xs, witness p xs = some a → Represents a.code p.t.root x y) :
    Holds (initial p law own xs w fed) x y := by
  have h := result_sound p xs x y sem
  simp [initial, src, noParam]
  split
  · exact spread_sound _ _ _ h
  · exact h

end TensorEngine.Core.Equiv.Sign

namespace TensorEngine.Core.Equiv

/-- Slot log-factors are arbitrary rationals, including the zero assignment.
    Kernel actions operate on whole tensors, including reductions changing type. -/
abbrev Logs := ℕ → ℚ

def evaluate (u : Logs) (f : Form) := (f.map fun (j,a) => a * u j).sum

lemma evaluate_append (u : Logs) (x y : Form) :
    evaluate u (x ++ y) = evaluate u x + evaluate u y := by
  simp [evaluate]

lemma evaluate_times (u : Logs) (q : ℚ) (x : Form) :
    evaluate u (times q x) = q * evaluate u x := by
  induction x with
  | nil => simp [evaluate, times]
  | cons a xs ih =>
    change (q * a.2) * u a.1 + evaluate u (times q xs) = q * (a.2 * u a.1 + evaluate u xs)
    rw [ih, mul_add, mul_assoc]

namespace Weight

def Admits (x : Weight) (u : Logs) := ∀ f ∈ x.ties, evaluate u f = 0

variable {U V W : Type*} {A : ℚ → U → U} {B : ℚ → V → V} {C : ℚ → W → W}
  {x y : Weight} {f : Logs → U} {g : Logs → V}

def Sound (x : Weight) (A : ℚ → U → U) (f : Logs → U) :=
  ∀ u, x.Admits u → f u = A (evaluate u x.degree) (f 0)

theorem input_sound (j : ℕ) (a : U) (h : A 0 a = a) :
    Sound {degree := [(j,1)]} A (fun u => A (u j) a) := by
  intro u _
  simp [evaluate, h]

theorem power_sound (p : ℚ) (F : U → V) (eq : ∀ q a, F (A q a) = B (p*q) (F a))
    (hf : x.Sound A f) : (power x p).Sound B (fun u => F (f u)) := by
  intro u hu
  dsimp only
  rw [hf u hu, eq]
  simp [power, evaluate_times]

/-- A contraction or product, including a quotient after the reciprocal power. -/
theorem prod_sound (F : U → V → W) (eq : ∀ p q a b, F (A p a) (B q b) = C (p+q) (F a b))
    (hf : x.Sound A f) (hg : y.Sound B g) : (prod x y).Sound C (fun u => F (f u) (g u)) := by
  intro u hu
  dsimp only
  rw [hf u (fun t ht => hu t (List.mem_append_left _ ht)),
      hg u (fun t ht => hu t (List.mem_append_right _ ht)), eq]
  simp [prod, evaluate_append]

/-- Addition, subtraction and assembly of equal-degree parts. -/
theorem add_sound (F : U → V → W) (eq : ∀ p a b, F (A p a) (B p b) = C p (F a b))
    (hf : x.Sound A f) (hg : y.Sound B g) : (add x y).Sound C (fun u => F (f u) (g u)) := by
  intro u hu
  dsimp only
  have tie := hu _ List.mem_cons_self
  rw [evaluate_append, evaluate_times, neg_one_mul, ← sub_eq_add_neg, sub_eq_zero] at tie
  rw [hf u (fun t ht => hu t (List.mem_cons_of_mem _ (List.mem_append_left _ ht))),
      hg u (fun t ht => hu t (List.mem_cons_of_mem _ (List.mem_append_right _ ht))), ← tie, eq]
  rfl

theorem pin_sound (F : U → V) (idA : ∀ a, A 0 a = a) (idB : ∀ b, B 0 b = b)
    (hf : x.Sound A f) : (pin x).Sound B (fun u => F (f u)) := by
  intro u hu
  dsimp only
  rw [hf u (fun t ht => hu t (List.mem_cons_of_mem _ ht)), hu _ List.mem_cons_self, idA]
  exact (idB _).symm

/-- The state equation emitted by infer ties the next state to the
    proposed degree. Iterating then leaves only the readout degree. -/
theorem recurrence_sound (state next out : Weight) (u : Logs)
    (ties : Admits (prod out (power (add next state) 0)) u)
    (start : U) (steps : List ℕ) (left right : ℕ → U → U) (read read' : U → V)
    (zero : A (evaluate u state.degree) start = start)
    (step : ∀ i a, right i (A (evaluate u state.degree) a) = A (evaluate u next.degree) (left i a))
    (endStep : ∀ a, read' (A (evaluate u state.degree) a) = B (evaluate u out.degree) (read a)) :
    read' (steps.foldl (fun x i => right i x) start) =
      B (evaluate u out.degree) (read (steps.foldl (fun x i => left i x) start)) := by
  have eq := ties _ (List.mem_append_right _ List.mem_cons_self)
  rw [evaluate_append, evaluate_times, neg_one_mul, ← sub_eq_add_neg, sub_eq_zero] at eq
  have loop : ∀ a, steps.foldl (fun x i => right i x) (A (evaluate u state.degree) a) =
      A (evaluate u state.degree) (steps.foldl (fun x i => left i x) a) := by
    induction steps with
    | nil => exact fun _ => rfl
    | cons i is ih =>
      intro a
      simp only [List.foldl_cons, step, eq, ih]
  have result := loop start
  rw [zero] at result
  rw [result, endStep]

theorem quotient_invariant (hf : x.Sound A f) (hg : y.Sound B g)
    (div : U → V → W) (eq : ∀ q a b, div (A q a) (B q b) = div a b)
    (u : Logs) (hx : x.Admits u) (hy : y.Admits u)
    (same : evaluate u x.degree = evaluate u y.degree) :
    div (f u) (g u) = div (f 0) (g 0) := by
  rw [hf u hx, hg u hy, same, eq]

/-- Vary just one log-factor, leaving every other slot fixed. -/
def atSlot (j : ℕ) (q : ℚ) : Logs := fun i => if j == i then q else 0

lemma evaluate_slot (j : ℕ) (q : ℚ) (t : Form) :
    evaluate (atSlot j q) t = coeff t j * q := by
  induction t with
  | nil => simp [evaluate, coeff]
  | cons a t ih =>
    change a.2 * atSlot j q a.1 + evaluate (atSlot j q) t =
      ((if j == a.1 then a.2 else 0) + coeff t j) * q
    rw [add_mul, ih]
    by_cases h : j = a.1 <;> simp [atSlot, h]

theorem slot_sound (hf : x.Sound A f) (j : ℕ) (q : ℚ)
    (free : ∀ t ∈ x.ties, coeff t j = 0) :
    f (atSlot j q) = A (coeff x.degree j * q) (f 0) := by
  have can : x.Admits (atSlot j q) := by
    intro t ht
    rw [evaluate_slot, free t ht, zero_mul]
  rw [hf _ can, evaluate_slot]

/-- Reading a new scale through inheritAction can use neither a pinned
    coordinate nor a tie to a different slot. -/
theorem inherit_scale_sound (hf : x.Sound A f) (j : ℕ) (q : ℚ)
    (out own direct : List String) (wise scalar assumed : Bool)
    (newScale : "scale" ∉ direct)
    (reported : "scale" ∈ inheritAction out own direct wise scalar (coeff x.degree j)
      (x.ties.map (fun t => coeff t j)) assumed)
    (loss : U → V) (ignored : "scale" ∈ out → ∀ u v, loss (A u v) = loss v) :
    loss (f (atSlot j q)) = loss (f 0) := by
  by_cases free : (out.contains "scale" && !assumed && coeff x.degree j != 0 &&
      (x.ties.map (fun t => coeff t j)).all (· == 0)) = true
  · simp only [Bool.and_eq_true, List.contains_iff_mem, List.all_eq_true, beq_iff_eq, and_assoc] at free
    have ties : ∀ t ∈ x.ties, coeff t j = 0 := fun t ht => free.2.2.2 _ (List.mem_map_of_mem ht)
    rw [slot_sound hf j q ties, ignored free.1]
  · simp only [inheritAction, Bool.eq_false_iff.mpr free, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
      at reported
    split at reported <;> simp [newScale] at reported

end Weight

namespace Shift

variable {V : Type*} [AddCommGroup V] (K : AddSubgroup V) (δ : V) (scale : V →+ V)

/-- The subgroup K consists of translations constant on each selected fibre. -/
def Acts (s : Shift) (x y : V) : Prop :=
  match s with
  | .fixed => y = x
  | .same => y = x + δ
  | .translated => y - x ∈ K
  | .scaled => y = scale x
  | .unknown => True

theorem plus_sound (sub : Bool) (x y u v : V) (a b : Shift) (hd : δ ∈ K)
    (hx : Acts K δ scale a x u) (hy : Acts K δ scale b y v) :
    Acts K δ scale (plus sub a b) (if sub then x-y else x+y) (if sub then u-v else u+v) := by
  have move : ∀ s a b, Acts K δ scale s a b → s ≠ .unknown → s ≠ .scaled → b - a ∈ K := by
    intro s a b h t u
    cases s <;> simp_all [Acts]
  have trans : plus sub a b = .translated → (if sub then u-v else u+v) - (if sub then x-y else x+y) ∈ K := by
    intro c
    have hu := move a x u hx (by rintro rfl; cases b <;> cases sub <;> simp [plus] at c)
      (by rintro rfl; cases b <;> cases sub <;> simp [plus] at c)
    have hv := move b y v hy (by rintro rfl; cases a <;> cases sub <;> simp [plus] at c)
      (by rintro rfl; cases a <;> cases sub <;> simp [plus] at c)
    cases sub
    · change u + v - (x + y) ∈ K
      rw [add_sub_add_comm]
      exact K.add_mem hu hv
    · change u - v - (x - y) ∈ K
      rw [sub_sub_sub_comm]
      exact K.sub_mem hu hv
  cases sub <;> cases a <;> cases b <;> first
    | exact trans rfl
    | simp_all [Acts, plus, sub_eq_add_neg, add_assoc, add_comm, add_left_comm]
  all_goals abel

theorem centered (mean : V → V) (eq : ∀ x, mean (x + δ) = mean x + δ) (x : V) :
    x + δ - mean (x + δ) = x - mean x := by rw [eq, add_sub_add_right_eq_sub]

/-- A fixed linear operand (including a reindexing) transports any
    translation in the subgroup, not necessarily the original vector. -/
theorem transport {W : Type*} [AddCommGroup W] (L : AddSubgroup W)
    (F : V →+ W) (preserves : ∀ d ∈ K, F d ∈ L) (x y : V) (h : y - x ∈ K) :
    F y - F x ∈ L := by
  rw [← map_sub]
  exact preserves _ h

private lemma sameAction (s t : Shift) : (s == t) = true ↔ s = t := by
  cases s <;> cases t <;> constructor <;> intro h <;> first | rfl | cases h

/-- The stabilizer pull accepts a fixed result unconditionally. Any
    other transported translation needs the corresponding output action. -/
theorem pull_sound {Z : Type*} (loss : V → Z) (out : List String) (name : String)
    (inv : name ∈ out → ∀ v d, d ∈ K → loss (v + d) = loss v)
    (s : Shift) (x y : V) (hd : δ ∈ K) (h : Acts K δ scale s x y)
    (ok : (s == .fixed || (out.contains name && (s == .same || s == .translated))) = true) :
    loss y = loss x := by
  simp only [Bool.or_eq_true, Bool.and_eq_true, sameAction, List.contains_iff_mem] at ok
  rcases ok with rfl | ⟨declared, rfl | rfl⟩
  · exact congrArg loss h
  · change y = x + δ at h
    rw [h]
    exact inv declared x δ hd
  · have hi := inv declared x (y - x) h
    rwa [add_comm, sub_add_cancel] at hi

theorem normalized {W Z : Type*} (e : V → V) (total : V → W) (den : W → W)
    (div : V → W → Z) (shift : ∀ x, e (x + δ) = scale (e x))
    (sum : ∀ x, total (scale x) = den (total x))
    (ratio : ∀ x y, div (scale x) (den y) = div x y) (x : V) :
    div (e (x + δ)) (total (e (x + δ))) = div (e x) (total (e x)) := by
  rw [shift, sum, ratio]

end Shift

theorem fixed_of_equivariant {X Y : Type*} (P : X → X) (Q : Y → Y) (F : X → Y)
    (eq : ∀ x, F (P x) = Q (F x)) (x : X) (copies : P x = x) : Q (F x) = F x := by
  rw [← eq, copies]

/-- On a one-entry feature fibre every possible change is a shift
    by one constant per position. -/
theorem singleton_features {P I V Z : Type*} [Unique I] [AddCommGroup V]
    (loss : (P → I → V) → Z)
    (inv : ∀ (x : P → I → V) (d : P → V), loss (fun p i => x p i + d p) = loss x)
    (x y : P → I → V) : loss y = loss x := by
  let d := fun p => y p default - x p default
  have eq : (fun p i => x p i + d p) = y := by
    funext p i
    dsimp only [d]
    rw [Subsingleton.elim (default : I) i, add_comm, sub_add_cancel]
  rw [← eq, inv]

end TensorEngine.Core.Equiv

namespace TensorEngine.Core.Equiv.Shift

variable {V W : Type*} [AddCommGroup V] [AddCommGroup W]

/-- Over fibres on which the shift is constant, a mean and either extremum
    carry it unchanged. Summing can multiply it by the fibre length. -/
theorem reduce_sound (K : AddSubgroup V) (L : AddSubgroup W) (δ : V) (ε : W)
    (A : V →+ V) (B : W →+ W) (F : V → W) (how : String)
    (commute : ∀ x, F (A x) = B (F x))
    (const : ∀ x y, y - x ∈ K → F y - F x ∈ L)
    (same : how ≠ "sum" → ∀ x, F (x + δ) = F x + ε)
    (hd : δ ∈ K) (s : Shift) (x y : V) (h : Acts K δ A s x y) :
    Acts L ε B (reduce how s) (F x) (F y) := by
  cases s with
  | fixed => exact congrArg F h
  | unknown => trivial
  | scaled =>
    simp only [reduce]
    split
    · change y = A x at h
      rw [h, commute]
      rfl
    · trivial
  | translated =>
    simp only [reduce]
    split
    · exact const x y h
    · trivial
  | same =>
    change y = x + δ at h
    subst y
    by_cases hs : how = "sum"
    · subst how
      exact const _ _ (by simpa using hd : x + δ - x ∈ K)
    · simp only [reduce]
      split
      · exact same hs x
      · simp [hs, Acts]

end TensorEngine.Core.Equiv.Shift

namespace TensorEngine.Core.Equiv

/-- Content of the capped input degree at a coordinate along any affine
    input line. Parameters are fixed along the line. -/
def Degree (n : ℕ) (f : ℚ → ℚ) : Prop :=
  (n = 0 → ∀ t, f t = f 0) ∧ (n ≤ 1 → ∀ t, f t = f 0 + t * (f 1 - f 0))

theorem degree_add {n m : ℕ} {f g : ℚ → ℚ} (hf : Degree n f) (hg : Degree m g) :
    Degree (max n m) (fun t => f t + g t) := by
  constructor
  · intro h t
    dsimp only
    rw [hf.1 (by omega) t, hg.1 (by omega) t]
  · intro h t
    dsimp only
    rw [hf.2 (by omega) t, hg.2 (by omega) t]
    ring

theorem degree_mul {n m : ℕ} {f g : ℚ → ℚ} (hf : Degree n f) (hg : Degree m g) :
    Degree (min 2 (n+m)) (fun t => f t * g t) := by
  constructor
  · intro h t
    dsimp only
    rw [hf.1 (by omega) t, hg.1 (by omega) t]
  · intro h t
    dsimp only
    by_cases hn : n = 0
    · rw [hf.1 hn t, hf.1 hn 1, hg.2 (by omega) t]
      ring
    · have hm : m = 0 := by omega
      rw [hg.1 hm t, hg.1 hm 1, hf.2 (by omega) t]
      ring

theorem degree_sum {ι : Type*} (is : Finset ι) (n : ℕ) (f : ι → ℚ → ℚ)
    (hf : ∀ i ∈ is, Degree n (f i)) : Degree n (fun t => ∑ i ∈ is, f i t) := by
  classical
  induction is using Finset.induction_on with
  | empty => simp [Degree]
  | @insert i is fresh ih =>
    have tail := ih (fun j hj => hf j (Finset.mem_insert_of_mem hj))
    have total := degree_add (hf i (by simp)) tail
    simpa [fresh] using total

theorem degree_div {n : ℕ} {f g : ℚ → ℚ} (hf : Degree n f) (hg : Degree 0 g) :
    Degree n (fun t => f t / g t) := by
  have constant := hg.1 rfl
  constructor
  · intro hn t
    dsimp only
    rw [constant t, hf.1 hn t]
  · intro hn t
    dsimp only
    rw [constant t, constant 1, hf.2 hn t]
    ring

theorem coordinate_order (F : ℚ → ℚ) (mono : StrictMono F) (δ d : ℚ) (hd : 0 < d) :
    StrictMono (fun x => F (x - δ) / d) := by
  intro x y h
  exact (div_lt_div_iff_of_pos_right hd).mpr (mono (sub_lt_sub_right h δ))

theorem fixed_sum {ι : Type*} (is : Finset ι) (x : ι → ℚ) (h : ∑ i ∈ is, x i ≠ 0) :
    ∑ i ∈ is, x i / (∑ j ∈ is, x j) = 1 := by
  rw [← Finset.sum_div, div_self h]

/-- Reindexing a contracted coordinate acts by a bijection on its fibre. -/
theorem contract_permutation {ι : Type*} [Fintype ι] (π : ι ≃ ι) (x y : ι → ℚ) :
    ∑ i, x (π i) * y (π i) = ∑ i, x i * y i := π.sum_comp (fun i => x i * y i)

/-- Composition for a joint action on arbitrarily many operand tensors. -/
theorem joint {ι X Y : Type*} (P : ι → X → X) (Q : Y → Y) (F : (ι → X) → Y)
    (eq : ∀ x, F (fun i => P i (x i)) = Q (F x)) (x y : ι → X)
    (ins : ∀ i, y i = P i (x i)) : F y = Q (F x) := by
  rw [funext ins, eq]

end TensorEngine.Core.Equiv

namespace TensorEngine.Core.Equiv

/-- A fixed digit of a table can be reindexed arbitrarily along its fibre. -/
theorem constant_digit (cells : Array Rat) (n step : ℕ)
    (same : (List.range cells.size).all (fun j =>
      cells.getD j 0 == cells.getD (j - (j / step % n) * step) 0) = true)
    (a b : ℕ) (ha : a < cells.size) (hb : b < cells.size)
    (fibre : a - (a / step % n) * step = b - (b / step % n) * step) :
    cells.getD a 0 = cells.getD b 0 := by
  simp only [List.all_eq_true, List.mem_range, beq_iff_eq] at same
  exact (same a ha).trans ((congrArg (fun i => cells.getD i 0) fibre).trans (same b hb).symm)

/-- The window and tap lie in the padded interval. For nonpositive
    margins the selected index therefore lies in the original interval. -/
theorem crop_inside (n lo hi start tap extent : ℤ)
    (left : lo ≤ 0) (right : hi ≤ 0) (first : 0 ≤ start)
    (offset : 0 ≤ tap) (last : tap < extent) (window : start + extent ≤ n + lo + hi) :
    0 ≤ start + tap - lo ∧ start + tap - lo < n := by
  omega

/-- Repacking a tuple without changing its digits preserves every copy,
    not just a tensor constant on the entire packed axis. -/
theorem packed_copy {X Y V : Type*} (pack : X ≃ Y) (change : X → X) (x : X → V)
    (copies : ∀ i, x (change i) = x i) (j : Y) :
    (x ∘ pack.symm) (pack (change (pack.symm j))) = (x ∘ pack.symm) j := by
  simp [copies]

theorem contract_translation {ι : Type*} (is : Finset ι) (q k d : ι → ℚ) :
    ∑ i ∈ is, q i * (k i + d i) = (∑ i ∈ is, q i * k i) + ∑ i ∈ is, q i * d i := by
  simp [mul_add, Finset.sum_add_distrib]

/-- Every target is the same contraction if the source is copied and the
    weights sum to one. No independence of the weights is required. -/
theorem copied_contraction {ι : Type*} (is : Finset ι) (w v : ι → ℚ) (x : ℚ)
    (copies : ∀ j ∈ is, v j = x) (total : ∑ j ∈ is, w j = 1) :
    ∑ j ∈ is, w j * v j = x := by
  calc
    _ = ∑ j ∈ is, w j * x := Finset.sum_congr rfl fun j hj => by rw [copies j hj]
    _ = x := by rw [← Finset.sum_mul, total, one_mul]

/-- Without a fixed total the copy contraction is a scalar times the
    copied vector. Only totals on the same ray give positive rescalings. -/
theorem copied_scale {ι : Type*} (is : Finset ι) (a b v : ι → ℚ) (x : ℚ)
    (copies : ∀ j ∈ is, v j = x) (nz : (∑ j ∈ is, a j) ≠ 0)
    (ray : 0 < (∑ j ∈ is, b j) / ∑ j ∈ is, a j) :
    ∃ c : ℚ, 0 < c ∧ (∑ j ∈ is, b j * v j) = c * ∑ j ∈ is, a j * v j := by
  have factor (w : ι → ℚ) : ∑ j ∈ is, w j * v j = (∑ j ∈ is, w j) * x := by
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun j hj => by rw [copies j hj]
  refine ⟨_, ray, ?_⟩
  rw [factor b, factor a, ← mul_assoc, div_mul_cancel₀ _ nz]

theorem normalized_copy {ι : Type*} (is : Finset ι) (x : ℚ)
    (nz : x ≠ 0) (hn : (is.card : ℚ) ≠ 0) :
    x / (∑ _i ∈ is, x) = 1 / (is.card : ℚ) := by
  simp only [Finset.sum_const, nsmul_eq_mul]
  rw [div_eq_div_iff (mul_ne_zero hn nz) hn]
  ring

/-- The selected indices are held fixed only inside their rank cell. -/
theorem single_selection {ι : Type*} (is : Finset ι) (s v : ι → ℚ) (i : ι)
    (one : is = {i}) (nz : s i ≠ 0) :
    ∑ j ∈ is, s j / (∑ k ∈ is, s k) * v j = v i := by
  simp [one, div_self nz]

theorem selected_scale {ι : Type*} (is : Finset ι) (s v : ι → ℚ) (c : ℚ) (hc : 0 < c) :
    ∑ j ∈ is, (c * s j) / (∑ k ∈ is, c * s k) * v j =
      ∑ j ∈ is, s j / (∑ k ∈ is, s k) * v j := by
  rw [← Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by rw [mul_div_mul_left _ _ hc.ne']

/-- The equation used by the even-statistic slice rule. -/
theorem slice_statistic {ι : Type*} (is : Finset ι) (x s : ι → ℚ)
    (flip : ∀ i, s i = 1 ∨ s i = -1) (factor : ℚ → ℚ) (j : ι) :
    (s j * x j) * factor (∑ i ∈ is, (s i * x i)^2) =
      s j * (x j * factor (∑ i ∈ is, (x i)^2)) := by
  have same : ∑ i ∈ is, (s i * x i)^2 = ∑ i ∈ is, (x i)^2 := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rcases flip i with h | h <;> simp [h]
  rw [same, mul_assoc]

theorem local_pull {X Y Z : Type*} (f : X → Y) (loss : Y → Z)
    (a : X → X) (b : Y → Y) (x : X) (passes : f (a x) = b (f x))
    (invariant : ∀ y, loss (b y) = loss y) : loss (f (a x)) = loss (f x) := by
  rw [passes, invariant]

end TensorEngine.Core.Equiv

namespace TensorEngine.Core.Equiv.Weight

/-- Each slot not supplied by the call has log-factor zero. -/
lemma evaluate_filter (u : Logs) (keep : ℕ × ℚ → Bool)
    (neutral : ∀ j q, keep (j,q) = false → q * u j = 0) (f : Form) :
    evaluate u (f.filter keep) = evaluate u f := by
  induction f with
  | nil => rfl
  | cons a f ih =>
    obtain ⟨j,q⟩ := a
    unfold evaluate at *
    cases h : keep (j,q) <;> simp [h, ih, neutral]

lemma evaluate_collect (n : ℕ) (u : Logs) (outside : ∀ i, n ≤ i → u i = 0) (f : Form) :
    evaluate u (collect n f) = evaluate u f := by
  unfold collect
  rw [evaluate_filter u _ (by intro j q h; simp at h; simp [h])]
  have expand : ∀ g : Form, ∑ i ∈ (List.range n).toFinset, coeff g i * u i = evaluate u g := by
    intro g
    induction g with
    | nil => simp [evaluate, coeff]
    | cons a g ih =>
      obtain ⟨j,q⟩ := a
      have head (i : ℕ) : coeff ((j,q) :: g) i = (if i = j then q else 0) + coeff g i := by
        simp [coeff]
      simp only [head, add_mul, Finset.sum_add_distrib, ih, ite_mul, zero_mul, Finset.sum_ite_eq']
      by_cases hj : j < n
      · simp [hj, evaluate]
      · simp [hj, outside j (Nat.le_of_not_gt hj), evaluate]
  simpa [evaluate, List.sum_toFinset _ List.nodup_range, Function.comp_def] using expand f

def Vanishes (u : Logs) (ts : List Form) := ∀ f ∈ ts, evaluate u f = 0

lemma simplify_sound (u : Logs) (ts : List Form) (h : Vanishes u (simplify ts)) :
    Vanishes u ts := by
  have kept : ∀ f ∈ ts, evaluate u (substitute (pins ts) f) = 0 := by
    intro f hf
    by_cases empty : substitute (pins ts) f = []
    · simp [empty, evaluate]
    apply h
    exact List.mem_eraseDups.mpr (List.mem_filter.mpr ⟨List.mem_map_of_mem hf, by simp [empty]⟩)
  have fixed : ∀ i ∈ pins ts, u i = 0 := by
    intro i hi
    obtain ⟨f, hf, he⟩ := List.mem_filterMap.mp hi
    obtain _ | ⟨⟨j,q⟩, _ | ⟨a,as'⟩⟩ := f <;> simp at he
    have eq := kept [(j,q)] hf
    simp [substitute, evaluate] at eq
    obtain ⟨nz,rfl⟩ := he
    exact eq.resolve_left nz
  intro f hf
  have eq := kept f hf
  unfold substitute at eq
  split at eq
  · exact eq
  · rw [evaluate_filter] at eq
    · exact eq
    · intro j q dropped
      simp at dropped
      rw [fixed j dropped, mul_zero]

/-- Passing the emitted ties implies every equation accumulated on the
    expression, including the implicit state equation of a recurrence. -/
theorem equations_sound (n : ℕ) (w : Weight) (u : Logs) (outside : ∀ i, n ≤ i → u i = 0)
    (h : Vanishes u (equations n w)) : Admits w u := by
  let ties := (w.ties.map (collect n)).filter (!·.isEmpty)
  let iterate := fun (ts : List Form) (_ : ℕ) => simplify ts
  have lift : ∀ is : List ℕ, ∀ ts, Vanishes u (is.foldl iterate ts) → Vanishes u ts := by
    intro is
    induction is with
    | nil => exact fun _ h => h
    | cons j js ih => exact fun ts hs => simplify_sound u ts (ih _ hs)
  have ok : Vanishes u ties.reverse := by
    apply lift (List.range n)
    intro f hf
    have eq := h _ (List.mem_eraseDups.mpr (List.mem_map_of_mem hf))
    split at eq
    · simpa [evaluate_times] using eq
    · exact eq
  intro f hf
  rw [← evaluate_collect n u outside]
  by_cases empty : collect n f = []
  · simp [empty, evaluate]
  exact ok _ (List.mem_reverse.mpr (List.mem_filter.mpr ⟨List.mem_map_of_mem hf, by simp [empty]⟩))

end TensorEngine.Core.Equiv.Weight
