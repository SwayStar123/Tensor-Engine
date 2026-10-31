/- Layered programs (task 41): no input of a use of matrix m depends on matrix m. Defines `Layered`, proves that the
   G-var of instruction k then depends on the matrices only through the blocks w ≤ mat k
   (`gvarsR_indep_block`), and shows that feed-forward networks on a batch (MLP, skip connections) are layered. -/
import TensorEngine.Proofs.Programs.Defs
import TensorEngine.OpsReal

open Finset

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

/-! ### Examples: feed-forward programs

Instructions come in blocks of B: matrix l (of L) is used by the instructions lB, ..., lB + B - 1 (one use per input of a
batch of B). -/

/-- The matrix of instruction k when each matrix is used by B consecutive instructions. -/
def blockMat (L B : ℕ) [NeZero L] (k : ℕ) : Fin L := Fin.ofNat L (k / B)

/-- Instructions before a batch-block boundary: the blocks of two instructions of a program with L·B uses are ordered
    by their quotients. -/
lemma blockMat_lt {L B : ℕ} [NeZero L] {s k : ℕ} (hs : s < L * B) (hk : k < L * B) :
    blockMat L B s < blockMat L B k ↔ s / B < k / B := by
  have h1 : s / B < L := Nat.div_lt_of_lt_mul (by rw [mul_comm]; exact hs)
  have h2 : k / B < L := Nat.div_lt_of_lt_mul (by rw [mul_comm]; exact hk)
  simp [blockMat, Fin.lt_def, Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2]

/-- A program with L matrices, each used by B consecutive instructions, is layered when the nonlinearity of
    instruction k reads only instructions of earlier blocks. -/
theorem layered_blockMat {L B : ℕ} [NeZero L] {K : ℕ} (hK : K ≤ L * B) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)
    (hφ : ∀ k < K, ∀ u u' : Fin k → ℝ, (∀ s : Fin k, (s : ℕ) / B < k / B → u s = u' s) → φ k u = φ k u') :
    Layered (blockMat L B) φ K := fun k hk u u' h =>
  hφ k hk u u' fun s hs =>
    h s ((blockMat_lt (s.isLt.trans (hk.trans_le hK)) (hk.trans_le hK)).2 hs)

/-- A depth-L MLP on a batch of B inputs: use (l, b) = instruction lB + b of matrix l; its input is `act` of the
    output of use (l - 1, b), and the inputs of layer 0 are the constants `x0`. -/
def mlpPhi (B : ℕ) (act : ℝ → ℝ) (x0 : ℕ → ℝ) (k : ℕ) (u : Fin k → ℝ) : ℝ :=
  if h : 0 < B ∧ B ≤ k then act (u ⟨k - B, by omega⟩) else x0 k

/-- Reading j blocks back is a strictly earlier block. -/
lemma sub_div_lt {B k j : ℕ} (hB : 0 < B) (hj : 0 < j) (h : B * j ≤ k) : (k - B * j) / B < k / B := by
  have := (Nat.le_div_iff_mul_le hB).2 (by rwa [mul_comm] at h : j * B ≤ k)
  rw [Nat.sub_mul_div]
  omega

theorem layered_mlp {L B : ℕ} [NeZero L] (act : ℝ → ℝ) (x0 : ℕ → ℝ) :
    Layered (blockMat L B) (mlpPhi B act x0) (L * B) := by
  refine layered_blockMat le_rfl _ fun k _ u u' h => ?_
  unfold mlpPhi
  split_ifs with hB
  · have := sub_div_lt (k := k) (j := 1) hB.1 one_pos (by omega)
    rw [mul_one] at this
    rw [h ⟨k - B, by omega⟩ this]
  · rfl

/-- A residual network on a batch of B inputs: the input of use (l, b) is `act` of the output of use (l - 1, b) plus the
    output of use (l - 2, b) (a skip connection over one layer). -/
def resPhi (B : ℕ) (act : ℝ → ℝ) (x0 : ℕ → ℝ) (k : ℕ) (u : Fin k → ℝ) : ℝ :=
  if h : 0 < B ∧ B ≤ k then
    act (u ⟨k - B, by omega⟩) + (if h2 : 2 * B ≤ k then u ⟨k - 2 * B, by omega⟩ else 0)
  else x0 k

theorem layered_res {L B : ℕ} [NeZero L] (act : ℝ → ℝ) (x0 : ℕ → ℝ) :
    Layered (blockMat L B) (resPhi B act x0) (L * B) := by
  refine layered_blockMat le_rfl _ fun k _ u u' h => ?_
  unfold resPhi
  split_ifs with hB hB2
  · have h1 := sub_div_lt (k := k) (j := 1) hB.1 one_pos (by omega)
    have h2 := sub_div_lt (k := k) (j := 2) hB.1 two_pos (by omega)
    rw [mul_one] at h1
    rw [h ⟨k - B, by omega⟩ h1, h ⟨k - 2 * B, by omega⟩ (by rwa [mul_comm] at h2)]
  · have h1 := sub_div_lt (k := k) (j := 1) hB.1 one_pos (by omega)
    rw [mul_one] at h1
    rw [h ⟨k - B, by omega⟩ h1]
  · rfl

/-- One matrix used on a batch of B constant inputs (a single layer) is layered. -/
theorem layered_const {B : ℕ} (x0 : ℕ → ℝ) :
    Layered (fun _ => (0 : Fin 1)) (fun k _ => x0 k) B := fun _ _ _ _ _ => rfl

end TensorEngine.Programs.Univ
