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

/-- A simultaneous permutation acts on the entire evaluation state (including
    inputs and storage). A kernel step appends one value to this state. Its
    contract is naturality for arbitrary relabellings respecting its local
    indices, or matching the stored and used actions on a port. -/
def Respects (axis : Nat) : Action → Prop
  | .symmetric => True
  | .indexed axes => axis ∉ axes
  | .port s u => (s = axis ↔ u = axis)
  | .table a rows => a = axis → Same rows
  | .pair a n ids => a = axis → ∀ σ : Nat → Nat, (∀ i < n, σ i < n) → (∀ i < n, ∀ j < n, σ i = σ j → i = j) →
      ∀ i < n, ∀ j < n, entry n ids (σ i) (σ j) = entry n ids i j

/-- A table that passes `jointlySymmetric` is fixed by every permutation of its two axes taken together. -/
theorem jointlySymmetric_sound {n : Nat} {ids : List Nat} (h : jointlySymmetric n ids)
    {σ : Nat → Nat} (into : ∀ i < n, σ i < n) (inj : ∀ i < n, ∀ j < n, σ i = σ j → i = j)
    {i j : Nat} (hi : i < n) (hj : j < n) : entry n ids (σ i) (σ j) = entry n ids i j := by
  simp only [jointlySymmetric, Bool.and_eq_true] at h
  obtain ⟨⟨-, hd⟩, ho⟩ := h
  have off {a b : Nat} (ha : a < n) (hb : b < n) (ne : a ≠ b) : entry n ids a b ∈ offDiagonal n ids :=
    List.mem_flatMap.mpr ⟨a, List.mem_range.mpr ha,
      List.mem_map.mpr ⟨b, List.mem_filter.mpr ⟨List.mem_range.mpr hb, by simpa using Ne.symm ne⟩, rfl⟩⟩
  by_cases e : i = j
  · subst e
    exact same hd _ (List.mem_map.mpr ⟨σ i, List.mem_range.mpr (into i hi), rfl⟩) _
      (List.mem_map.mpr ⟨i, List.mem_range.mpr hi, rfl⟩)
  · exact same ho _ (off (into i hi) (into j hj) fun h => e (inj i hi j hj h)) _ (off hi hj e)

private theorem respects_of_allows {axis : Nat} {a : Action} (h : allows axis a) : Respects axis a := by
  cases a with
  | symmetric => trivial
  | indexed axes => simpa [allows, Respects] using h
  | port s u => simpa [allows, Respects] using h
  | table b rows =>
    intro eq
    simp only [allows, eq, bne_self_eq_false, Bool.false_or] at h
    exact same h
  | pair b n ids =>
    intro eq σ into inj i hi j hj
    simp only [allows, eq, bne_self_eq_false, Bool.false_or] at h
    exact jointlySymmetric_sound h into inj hi hj

theorem permute_sound (axis : Nat) (π : A → A) (ops : List (Action × (A → A)))
    (law : ∀ op ∈ ops, Respects axis op.1 → ∀ x, op.2 (π x) = π (op.2 x))
    (ok : (ops.map Prod.fst).all (allows axis)) (x : A) :
    ops.foldl (fun a op => op.2 a) (π x) = π (ops.foldl (fun a op => op.2 a) x) := by
  induction ops generalizing x with
  | nil => rfl
  | cons op ops ih =>
    simp only [List.map_cons, List.all_cons, Bool.and_eq_true] at ok
    simp only [List.foldl_cons, law op (by simp) (respects_of_allows ok.1)]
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
    operands stay fixed in both derivatives. `ns` is not tied to `t`: no evidence for `copies`' encoding, so not in
    its `proved` entry. -/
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
