/- Basic facts about the executed program `gvarsT` used by the a-priori moment bounds: the entry read by row α of
   instruction k, the last coordinate and every coordinate as an explicit sum, prefix stability, dependence only on
   the first k instructions, and smoothness in the matrix entries. -/
import TensorEngine.OpsReal
import TensorEngine.Proofs.Programs.Transpose.Defs

open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {n : ℕ}

/-- The entry of matrix `mat k` that connects row α to the input coordinate β in instruction k. -/
def entryT (mat : ℕ → Fin M) (tr : ℕ → Bool) (k : ℕ) {n : ℕ} (α β : Fin n) : Idx M n :=
  if tr k then (mat k, β, α) else (mat k, α, β)

theorem gvarsT_succ (k : ℕ) (W : Idx M n → ℝ) (α : Fin n) :
    gvarsT mat tr σ φ n (k + 1) W α = Fin.snoc (α := fun _ => ℝ) (gvarsT mat tr σ φ n k W α)
      ((if tr k then Ops.linearT (σ k / Real.sqrt n) (blk W (mat k)) (fun j => φ k (gvarsT mat tr σ φ n k W j))
        else Ops.linear (σ k / Real.sqrt n) (blk W (mat k)) (fun j => φ k (gvarsT mat tr σ φ n k W j))) α) :=
  rfl

theorem gvarsT_castSucc (k : ℕ) (W : Idx M n → ℝ) (α : Fin n) (s : Fin k) :
    gvarsT mat tr σ φ n (k + 1) W α s.castSucc = gvarsT mat tr σ φ n k W α s := by
  rw [gvarsT_succ, Fin.snoc_castSucc]

theorem gvarsT_last (n k : ℕ) (W : Idx M n → ℝ) (α : Fin n) :
    gvarsT mat tr σ φ n (k + 1) W α (Fin.last k)
      = σ k / Real.sqrt n * ∑ β, W (entryT mat tr k α β) * φ k (gvarsT mat tr σ φ n k W β) := by
  rw [gvarsT_succ, Fin.snoc_last]
  by_cases h : tr k
  · simp [entryT, h, blk, mul_comm]
  · simp [entryT, h, blk, mul_comm]

theorem gvarsT_castLE {k k' : ℕ} (h : k ≤ k') (W : Idx M n → ℝ) (α : Fin n) (s : Fin k) :
    gvarsT mat tr σ φ n k' W α (Fin.castLE h s) = gvarsT mat tr σ φ n k W α s := by
  induction k', h using Nat.le_induction with
  | base => rfl
  | succ k' h ih =>
    rw [show Fin.castLE (h.trans k'.le_succ) s = (Fin.castLE h s).castSucc from rfl, gvarsT_castSucc, ih]

theorem gvarsT_coord {K : ℕ} (s : Fin K) (W : Idx M n → ℝ) (i : Fin n) :
    gvarsT mat tr σ φ n K W i s
      = σ s / Real.sqrt n * ∑ j, W (entryT mat tr s i j) * φ s (gvarsT mat tr σ φ n s W j) := by
  have h := gvarsT_castLE (mat := mat) (tr := tr) (σ := σ) (φ := φ) (Nat.succ_le_of_lt s.2) W i (Fin.last s)
  rw [gvarsT_last] at h
  exact (congrArg _ (Fin.ext rfl : s = Fin.castLE (Nat.succ_le_of_lt s.2) (Fin.last s))).trans h

theorem gvarsT_congr {mat' : ℕ → Fin M} {tr' : ℕ → Bool} {σ' : ℕ → ℝ} {φ' : (k : ℕ) → (Fin k → ℝ) → ℝ} {k : ℕ}
    (h : ∀ s < k, mat' s = mat s ∧ tr' s = tr s ∧ σ' s = σ s ∧ φ' s = φ s) :
    gvarsT mat' tr' σ' φ' n k = gvarsT mat tr σ φ n k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    obtain ⟨h1, h2, h3, h4⟩ := h k k.lt_succ_self
    have := ih fun s hs => h s (hs.trans k.lt_succ_self)
    funext W α
    simp only [gvarsT, this, h1, h2, h3, h4]

theorem contDiff_gvarsT (hφ : ∀ k, ContDiff ℝ ∞ (φ k)) (k : ℕ) (α : Fin n) (s : Fin k) :
    ContDiff ℝ ∞ (fun W : Idx M n → ℝ => gvarsT mat tr σ φ n k W α s) := by
  induction k generalizing α with
  | zero => exact s.elim0
  | succ k ih =>
    induction s using Fin.lastCases with
    | cast s => simpa only [gvarsT_castSucc] using ih α s
    | last =>
      simp only [gvarsT_last]
      refine contDiff_const.mul (ContDiff.sum fun β _ => (contDiff_apply ℝ ℝ _).mul ?_)
      exact (hφ k).comp (contDiff_pi.2 fun s => ih β s)

end TensorEngine.Programs.Univ
