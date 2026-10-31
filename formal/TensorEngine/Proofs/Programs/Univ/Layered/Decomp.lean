/- The last block of a layered program (task 41). If the instructions K0, ..., K0 + B - 1 use the matrix m and the
   earlier ones use matrices < m, then in the family `join m a ω` (block m = a, the other matrices = ω) the G-vars
   of the first K0 instructions and the inputs X_j of the last B uses depend on ω only, and the row i of the whole
   program is `Fin.append (prefix row) (rowS X (a i))`. -/
import TensorEngine.OpsReal
import TensorEngine.Proofs.Programs.Univ.Layered.Defs
import TensorEngine.Proofs.Programs.Univ.Layered.Rows

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M : ℕ} {mat : ℕ → Fin M} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

/-- Instructions K0, ..., K0 + B - 1 use block m, the earlier ones use smaller blocks. -/
structure IsBlock (mat : ℕ → Fin M) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K0 B : ℕ) (m : Fin M) : Prop where
  layered : Layered mat φ (K0 + B)
  use_eq : ∀ b : Fin B, mat (K0 + b) = m
  before_lt : ∀ s, s < K0 → mat s < m

/-- A prefix row padded with zeros to length k. -/
def ext (K0 k : ℕ) (r : Fin K0 → ℝ) : Fin k → ℝ := fun s => if h : (s : ℕ) < K0 then r ⟨s, h⟩ else 0

/-- The scaled input of use b of the block: (σ_k / √n) φ_k(g^0_j, ..., g^{k-1}_j), k = K0 + b. -/
def inpX (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K0 B n : ℕ) (Ws : Idx M n → ℝ)
    (j : Fin n) : Fin B → ℝ :=
  fun b => σ (K0 + b) / Real.sqrt n * φ (K0 + b) (gvarsR mat σ φ n (K0 + b) Ws j)

variable {K0 B n : ℕ} {m : Fin M}

lemma Layered.mono {K k : ℕ} (hL : Layered mat φ K) (hk : k ≤ K) : Layered mat φ k :=
  fun j hj => hL j (hj.trans_le hk)

/-- Matrices that agree outside block m. -/
def AgreeOff (m : Fin M) (Ws Ws' : Idx M n → ℝ) : Prop := ∀ w, w ≠ m → ∀ i j, Ws (w, i, j) = Ws' (w, i, j)

lemma gvarsR_eq_of_lt {K : ℕ} (hL : Layered mat φ K) (hlt : ∀ s, s < K → mat s < m) {Ws Ws' : Idx M n → ℝ}
    (h : AgreeOff m Ws Ws') (i : Fin n) : gvarsR mat σ φ n K Ws i = gvarsR mat σ φ n K Ws' i := by
  funext s
  exact gvarsR_indep_block σ n hL s s.isLt Ws Ws' (fun w hw i' j => h w (ne_of_lt (hw.trans_lt (hlt s s.isLt))) i' j) i

lemma prefix_eq (hB : IsBlock mat φ K0 B m) {Ws Ws' : Idx M n → ℝ} (h : AgreeOff m Ws Ws') (i : Fin n) :
    gvarsR mat σ φ n K0 Ws i = gvarsR mat σ φ n K0 Ws' i :=
  gvarsR_eq_of_lt (hB.layered.mono (Nat.le_add_right _ _)) hB.before_lt h i

/-- The input of use b depends on the earlier G-vars only (layeredness). -/
lemma phi_eq_ext (hB : IsBlock mat φ K0 B m) (b : Fin B) (Ws : Idx M n → ℝ) (j : Fin n) :
    φ (K0 + b) (gvarsR mat σ φ n (K0 + b) Ws j) = φ (K0 + b) (ext K0 (K0 + b) (gvarsR mat σ φ n K0 Ws j)) := by
  refine hB.layered (K0 + b) (by omega) _ _ fun s hs => ?_
  rw [hB.use_eq b] at hs
  have hs0 : (s : ℕ) < K0 := by
    by_contra hc
    have := hB.use_eq ⟨s - K0, by omega⟩
    simp only [Nat.add_sub_cancel' (not_lt.1 hc)] at this
    exact absurd hs (not_lt.2 this.ge)
  have h1 := gvarsR_castLE mat σ φ n (Nat.le_add_right K0 b) Ws j ⟨s, hs0⟩
  simp only [ext, hs0, dite_true]
  rw [← h1]
  rfl

lemma inpX_eq (hB : IsBlock mat φ K0 B m) {Ws Ws' : Idx M n → ℝ} (h : AgreeOff m Ws Ws') (j : Fin n) :
    inpX mat σ φ K0 B n Ws j = inpX mat σ φ K0 B n Ws' j := by
  funext b
  simp only [inpX]
  rw [phi_eq_ext hB b, phi_eq_ext hB b Ws', prefix_eq hB h j]


/-- The row i of the program on `join m a ω`: the prefix row of ω, then `rowS X (a i)`. -/
theorem gvarsR_block (hB : IsBlock mat φ K0 B m) (a : Fin n → Fin n → ℝ) (ω : Rest M n m → ℝ) (i : Fin n) :
    gvarsR mat σ φ n (K0 + B) (join m a ω) i = Fin.append (gvarsR mat σ φ n K0 (join m 0 ω) i)
      (rowS (inpX mat σ φ K0 B n (join m 0 ω)) (a i)) := by
  have hag : AgreeOff m (join m a ω) (join m 0 ω) := fun w hw i j => by simp [join, hw]
  funext k
  refine Fin.addCases (fun s => ?_) (fun b => ?_) k
  · rw [Fin.append_left]
    exact (gvarsR_castLE mat σ φ n (Nat.le_add_right K0 B) (join m a ω) i s).trans
      (congrFun (prefix_eq hB hag i) s)
  · rw [Fin.append_right]
    have hk : (Fin.natAdd K0 b : Fin (K0 + B)) = ⟨K0 + b, by omega⟩ := rfl
    rw [hk, gvarsR_apply, Ops.linear_apply, rowS, Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hblk : blk (join m a ω) (mat (K0 + b)) i j = a i j := by simp [blk, join, hB.use_eq b]
    rw [hblk, inpX, phi_eq_ext hB b, phi_eq_ext hB b (join m 0 ω), prefix_eq hB hag j]
    ring

end TensorEngine.Programs.Univ
