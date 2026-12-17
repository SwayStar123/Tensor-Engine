/- Soundness of the slot projection ('slots'). X is the varying slot or the product of all slots.
   A is the common padded tensor space. Fixed coefficients include the actual draw; raw nonlinear
   parameter maps and lookup ids are functions, not linear projections. As in ScalarAffine the
   interpretation of kernel instructions (including the activation registry) is the trust boundary. -/
import Mathlib.LinearAlgebra.BilinearMap
import TensorEngine.Core.Slots

namespace TensorEngine.Core.Slots

variable {R X A : Type} [CommRing R] [AddCommGroup X] [Module R X] [AddCommGroup A] [Module R A]

def D.Holds (R : Type) [CommRing R] [Module R X] [Module R A] : D → (X → A) → Prop
  | .fixed, f => ∀ x y, f x = f y
  | .linear, f => ∃ L : X →ₗ[R] A, ∀ x, f x = L x
  | .odd, f => ∀ x, f (-x) = -f x
  | .even, f => ∀ x, f (-x) = f x
  | .unknown, _ => True

variable {d b : D} {f g : X → A}

theorem D.sum_sound (hf : Holds R d f) (hg : Holds R b g) (L M : A →ₗ[R] A) :
    Holds R (d.sum b) (fun x => L (f x) + M (g x)) := by
  cases d <;> cases b <;> simp only [sum, Holds] at * <;> try trivial
  · intro x y
    rw [hf x y, hg x y]
  · intro x
    rw [hf (-x) x, hg]
  · obtain ⟨F, h⟩ := hf
    obtain ⟨G, k⟩ := hg
    exact ⟨L.comp F + M.comp G, fun x => by simp [h, k]⟩
  · obtain ⟨F, h⟩ := hf
    simp [h, hg, add_comm]
  · obtain ⟨G, k⟩ := hg
    simp [hf, k, add_comm]
  · simp [hf, hg, add_comm]
  · intro x
    rw [hf, hg (-x) x]
  · simp [hf, hg]

theorem D.product_sound (hf : Holds R d f) (hg : Holds R b g) (M : A →ₗ[R] A →ₗ[R] A) :
    Holds R (d.product b) (fun x => M (f x) (g x)) := by
  cases d <;> cases b <;> simp only [product, Holds] at * <;> try trivial
  · intro x y
    rw [hf x y, hg x y]
  · obtain ⟨G, h⟩ := hg
    exact ⟨(M (f 0)).comp G, fun x => by rw [hf x 0, h]; rfl⟩
  · intro x
    rw [hf (-x) x, hg, map_neg]
  · intro x
    rw [hf (-x) x, hg]
  · obtain ⟨F, h⟩ := hf
    exact ⟨(M.flip (g 0)).comp F, fun x => by rw [hg x 0, h]; rfl⟩
  all_goals
    try obtain ⟨F, h⟩ := hf
    try obtain ⟨G, k⟩ := hg
    first
    | (simp_all; done)
    | intro x; rw [hg (-x) x, hf] <;> simp

theorem D.apply_sound (hf : Holds R d f) (u : A → A) {o : Bool}
    (hu : o = true → ∀ a, u (-a) = -u a) : Holds R (apply o d) (fun x => u (f x)) := by
  cases d <;> cases o <;> simp only [apply, Holds, ↓reduceIte, Bool.false_eq_true] at * <;> try trivial
  all_goals try exact fun x y => congrArg u (hf x y)
  · obtain ⟨F, h⟩ := hf
    simp [h, hu]
  all_goals simp [hf, hu]

/-- Kernel laws of the slot expression. Each use of a scan body may have different projections
    (the row at this position); the number of steps is arbitrary, not bounded by the analysis. -/
def Run (R : Type) [CommRing R] [Module R X] [Module R A] (active : Nat → Bool)
    (s : X → A) : Expr → (X → A) → Prop
  | .unknown, _ => True
  | .fixed, v => ∀ x y, v x = v y
  | .leaf i, v => if active i then ∃ L : X →ₗ[R] A, ∀ x, v x = L x else ∀ x y, v x = v y
  | .state, v => v = s
  | .sum a c, v => ∃ (f g : X → A) (L M : A →ₗ[R] A), Run R active s a f ∧ Run R active s c g ∧
      v = fun x => L (f x) + M (g x)
  | .mul a c, v => ∃ (f g : X → A) (M : A →ₗ[R] A →ₗ[R] A), Run R active s a f ∧ Run R active s c g ∧
      v = fun x => M (f x) (g x)
  | .fn o a, v => ∃ (f : X → A) (u : A → A), Run R active s a f ∧ (o = true → ∀ x, u (-x) = -u x) ∧ v = fun x => u (f x)
  | .scan step out, v => ∃ (states : Nat → X → A) (n : Nat), states 0 = 0 ∧
      (∀ j, j < n → Run R active (states j) step (states (j+1))) ∧ Run R active (states n) out v

theorem degree_sound {a : Expr} {active : Nat → Bool} {s : X → A}
    (h : Run R active s a f) (hs : D.Holds R d s) : D.Holds R (a.degree active d) f := by
  induction a generalizing s d f with
  | fixed | unknown => exact h
  | state => rw [show f = s from h]; exact hs
  | leaf i => cases hi : active i <;> simp [Run, Expr.degree, hi, D.Holds] at h ⊢ <;> exact h
  | sum _ _ l r =>
    obtain ⟨_, _, L, M, u, v, rfl⟩ := h
    exact D.sum_sound (l u hs) (r v hs) L M
  | mul _ _ l r =>
    obtain ⟨_, _, M, u, v, rfl⟩ := h
    exact D.product_sound (l u hs) (r v hs) M
  | fn _ _ ih =>
    obtain ⟨_, u, v, hu, rfl⟩ := h
    exact D.apply_sound (ih v hs) u hu
  | scan step out ih io =>
    obtain ⟨states, n, start, next, read⟩ := h
    have inv (k : D) (hz : D.Holds R k (0 : X → A)) (hk : step.degree active k = k) :
        D.Holds R (out.degree active k) f := by
      apply io read
      have loop (j : Nat) (hj : j ≤ n) : D.Holds R k (states j) := by
        induction j with
        | zero => rwa [start]
        | succ j ind => exact hk ▸ ih (next j hj) (ind (Nat.le_of_succ_le hj))
      exact loop n (Nat.le_refl n)
    simp only [Expr.degree, beq_iff_eq]
    split
    · exact inv .fixed (fun _ _ => rfl) ‹_›
    split
    · exact inv .linear ⟨0, fun _ => rfl⟩ ‹_›
    trivial

theorem individual_sound {p : Scalar.Program} {e : Evidence} {i : Nat}
    (h : Run R (· == i) (0 : X → A) (expression p e) f) :
    D.Holds R (individual (expression p e) i) f := degree_sound h (d := .unknown) trivial

theorem joint_sound {p : Scalar.Program} {e : Evidence}
    (h : Run R (fun _ => true) (0 : X → A) (expression p e) f)
    (hj : joint (expression p e) = true) : ∀ x, f (-x) = -f x := by
  have hh := degree_sound h (d := .unknown) trivial
  rw [joint, beq_iff_eq] at hj
  rw [hj] at hh
  obtain ⟨L, hl⟩ := hh
  simp [hl]

theorem negates_sound {p : Scalar.Program} {e : Evidence} {i : Nat}
    (h : Run R (· == i) (0 : X → A) (expression p e) f)
    (ho : (individual (expression p e) i).negates = true) : ∀ x, f (-x) = -f x := by
  have hh := individual_sound h
  cases hd : individual (expression p e) i <;> rw [hd] at hh ho <;> try contradiction
  · obtain ⟨L, hl⟩ := hh
    simp [hl]
  · exact hh

/-- Under the readout-coherence premise, the own term additionally needs a one-signed or odd
    activation. In particular this guard never infers that extra premise from monotonicity alone. -/
theorem keepsSign_sound {p : Scalar.Program} {e : Evidence} {shift own : Bool}
    (h : Run R (· == 0) (0 : X → A) (expression p e) f)
    (ok : keepsSign e shift (expression p e) own = true) :
    (e.matrix = true ∧ e.mapped = false) ∨ (shift = true ∧ own = false) ∨
    (e.monotone = true ∧ (own = false ∨ e.oneSigned = true ∨ ∀ x, f (-x) = -f x)) := by
  simp [keepsSign, or_assoc] at ok
  exact ok.imp_right (Or.imp_right (And.imp_right (Or.imp_right (Or.imp_right (negates_sound h)))))

/-- Slice transport used by 'carry' and 'joint': if a coordinate reads only its matching input
    slices, flipping them together has the same effect there as flipping the full slot product.
    The read witness, as in Core.Slices, is external (axis links and locality). -/
theorem slice_sound {B : Type} [AddCommGroup B] {flip : X → X} {hit : Bool}
    (odd : ∀ x, f (-x) = -f x) (coord : A →+ B)
    (locality : ∀ x, coord (f (flip x)) = coord (f (if hit then -x else x))) :
    ∀ x, coord (f (flip x)) = if hit then -coord (f x) else coord (f x) := by
  intro x
  rw [locality]
  cases hit <;> simp [odd]

#print axioms individual_sound
#print axioms negates_sound
#print axioms joint_sound
#print axioms keepsSign_sound
#print axioms slice_sound
end TensorEngine.Core.Slots
