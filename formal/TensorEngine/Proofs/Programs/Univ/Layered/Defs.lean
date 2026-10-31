/- Layered programs (task 41): no input of a use of matrix m depends on matrix m. Defines `Layered`, proves that the
   G-var of instruction k then depends on the matrices only through the blocks w ≤ mat k
   (`gvarsR_indep_block`). -/
import TensorEngine.Proofs.Programs.Defs

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M : ℕ}

/-- The nonlinearity of every instruction k < K reads only G-vars of earlier matrices (mat s < mat k). -/
def Layered (mat : ℕ → Fin M) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ) : Prop :=
  ∀ k < K, ∀ u u' : Fin k → ℝ, (∀ s : Fin k, mat s < mat k → u s = u' s) → φ k u = φ k u'

section Structure

variable (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (n : ℕ)

/-- The first k G-vars of a longer execution are those of the k-step execution. -/
lemma gvarsR_castLE {k K : ℕ} (h : k ≤ K) (Ws : Idx M n → ℝ) (i : Fin n) (s : Fin k) :
    gvarsR mat σ φ n K Ws i (Fin.castLE h s) = gvarsR mat σ φ n k Ws i s := by
  induction K, h using Nat.le_induction with
  | base => rfl
  | succ K hK ih =>
      have : Fin.castLE (hK.trans K.le_succ) s = (Fin.castLE hK s).castSucc := rfl
      rw [this, gvarsR]
      beta_reduce
      rw [Fin.snoc_castSucc, ih]

/-- G-var k as computed by instruction k from the earlier G-vars. -/
lemma gvarsR_apply {k K : ℕ} (hk : k < K) (Ws : Idx M n → ℝ) (i : Fin n) :
    gvarsR mat σ φ n K Ws i ⟨k, hk⟩
      = Ops.linear (σ k / Real.sqrt n) (blk Ws (mat k)) (fun j => φ k (gvarsR mat σ φ n k Ws j)) i := by
  have : (⟨k, hk⟩ : Fin K) = Fin.castLE hk (Fin.last k) := rfl
  rw [this, gvarsR_castLE mat σ φ n hk, gvarsR]
  beta_reduce
  rw [Fin.snoc_last]

variable {mat φ}

/-- In a layered program the G-var of instruction k < K depends on the matrices only through the blocks w ≤ mat k. -/
theorem gvarsR_indep_block {K : ℕ} (hL : Layered mat φ K) :
    ∀ (k : ℕ) (hk : k < K) (Ws Ws' : Idx M n → ℝ), (∀ w ≤ mat k, ∀ i j, Ws (w, i, j) = Ws' (w, i, j)) →
      ∀ i, gvarsR mat σ φ n K Ws i ⟨k, hk⟩ = gvarsR mat σ φ n K Ws' i ⟨k, hk⟩ := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
  intro hk Ws Ws' hW i
  rw [gvarsR_apply, gvarsR_apply]
  have hblk : blk Ws (mat k) = blk Ws' (mat k) := funext fun a => funext fun b => hW _ le_rfl a b
  have hx : ∀ j, φ k (gvarsR mat σ φ n k Ws j) = φ k (gvarsR mat σ φ n k Ws' j) := by
    intro j
    refine hL k hk _ _ fun s hs => ?_
    have hsK : (s : ℕ) < K := s.isLt.trans hk
    have h1 := gvarsR_castLE mat σ φ n hk.le Ws j s
    have h2 := gvarsR_castLE mat σ φ n hk.le Ws' j s
    rw [← h1, ← h2]
    exact ih s s.isLt hsK Ws Ws' (fun w hw => hW w (hw.trans hs.le)) j
  simp only [hblk, hx]

end Structure

end TensorEngine.Programs.Univ
