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

theorem quotient_invariant (hf : x.Sound A f) (hg : y.Sound B g)
    (div : U → V → W) (eq : ∀ q a b, div (A q a) (B q b) = div a b)
    (u : Logs) (hx : x.Admits u) (hy : y.Admits u)
    (same : evaluate u x.degree = evaluate u y.degree) :
    div (f u) (g u) = div (f 0) (g 0) := by
  rw [hf u hx, hg u hy, same, eq]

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
