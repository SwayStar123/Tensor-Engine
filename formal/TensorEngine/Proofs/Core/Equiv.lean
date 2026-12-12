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
