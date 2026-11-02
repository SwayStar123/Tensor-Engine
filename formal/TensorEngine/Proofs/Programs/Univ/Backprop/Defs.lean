/- The explicit backprogram of a NETSOR⊤ program (Golikov–Yang K.2, K.5): 2K instructions, the first K the program,
   instruction K + t computing the backward variable v^(K-1-t). This file has its definitions (`matB`, `trB`, `σB`,
   `φB`, `bwdIn`), the PolySmooth closure of `φB`, and the identities of the backward variables `v` and the
   adjoint inputs `ū` in terms of the forward program (`gvarsTB_eq`, `vB_eq`, `uBar_eq`). -/
import TensorEngine.Proofs.Programs.Univ.Apriori.PolyOps
import TensorEngine.Proofs.Programs.Univ.Apriori.Program

open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M : ℕ}

/-- Entry `a` of a row, 0 past its end (so no index proofs are needed to read a prefix). -/
def rd {j : ℕ} (u : Fin j → ℝ) (a : ℕ) : ℝ := if h : a < j then u ⟨a, h⟩ else 0

/-- Matrix of instruction j of the backprogram: the program's own for j < K, the mirrored one afterwards. -/
def matB (K : ℕ) (mat : ℕ → Fin M) (j : ℕ) : Fin M := if j < K then mat j else mat (2 * K - 1 - j)

/-- Transposition flag of the backprogram: flipped on the mirrored instructions. -/
def trB (K : ℕ) (tr : ℕ → Bool) (j : ℕ) : Bool := if j < K then tr j else !tr (2 * K - 1 - j)

/-- Scale of the backprogram. -/
def σB (K : ℕ) (σ : ℕ → ℝ) (j : ℕ) : ℝ := if j < K then σ j else σ (2 * K - 1 - j)

/-- The input ū^s of the instruction computing v^s: ∂ψ/∂g^s plus the later uses of g^s, each weighted by the
    backward variable v^k read from the row (v^k sits at position 2K-1-k). -/
def bwdIn (K : ℕ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (ψ : (Fin K → ℝ) → ℝ) (s : Fin K) {j : ℕ} (u : Fin j → ℝ) :
    ℝ :=
  pdv ψ s (fun i => rd u i) + ∑ k : Fin K,
    if h : s.val < k.val then pdv (φ k) ⟨s, h⟩ (fun i => rd u i) * rd u (2 * K - 1 - k) else 0

/-- Nonlinearity of instruction j of the backprogram. -/
def φB (K : ℕ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (ψ : (Fin K → ℝ) → ℝ) (j : ℕ) (u : Fin j → ℝ) : ℝ :=
  if hK : j < K then φ j u else if h : j < 2 * K then bwdIn K φ ψ ⟨2 * K - 1 - j, by omega⟩ u else 0

variable {K n : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
  {ψ : (Fin K → ℝ) → ℝ}

/-- The adjoint input ū^s of row i, read from the backprogram. -/
def uBar (K : ℕ) (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)
    (ψ : (Fin K → ℝ) → ℝ) (n : ℕ) (s : Fin K) (W : Idx M n → ℝ) (i : Fin n) : ℝ :=
  φB K φ ψ (2 * K - 1 - s) (gvarsT (matB K mat) (trB K tr) (σB K σ) (φB K φ ψ) n (2 * K - 1 - s) W i)

/-- The backward variable v^s of row i. -/
def vB (K : ℕ) (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)
    (ψ : (Fin K → ℝ) → ℝ) (n : ℕ) (s : Fin K) (W : Idx M n → ℝ) (i : Fin n) : ℝ :=
  rd (gvarsT (matB K mat) (trB K tr) (σB K σ) (φB K φ ψ) n (2 * K) W i) (2 * K - 1 - s)

theorem rd_row {a j : ℕ} (h : a ≤ j) (u : Fin j → ℝ) : (fun i : Fin a => rd u i) = restr h u := by
  funext i
  simp only [rd, restr, i.2.trans_le h, dite_true]
  rfl

theorem polySmooth_rd {j : ℕ} (a : ℕ) : PolySmooth (fun u : Fin j → ℝ => rd u a) := by
  by_cases h : a < j
  · simpa only [rd, h, ↓reduceDIte] using polySmooth_coord (⟨a, h⟩ : Fin j)
  · simpa only [rd, h, ↓reduceDIte] using polySmooth_const (k := j) 0

theorem polySmooth_φB (hφ : ∀ k, PolySmooth (φ k)) (hψ : PolySmooth ψ) (j : ℕ) :
    PolySmooth (φB K φ ψ j) := by
  by_cases hK : j < K
  · have : φB K φ ψ j = φ j := funext fun u => by simp [φB, hK]
    rw [this]
    exact hφ j
  by_cases h2 : j < 2 * K
  · have : φB K φ ψ j = fun u => bwdIn K φ ψ ⟨2 * K - 1 - j, by omega⟩ u := funext fun u => by simp [φB, hK, h2]
    rw [this]
    simp only [bwdIn]
    refine PolySmooth.add ?_ (PolySmooth.sum _ fun k _ => ?_)
    · simpa only [rd_row (not_lt.1 hK)] using (hψ.pdv _).comp_restr (not_lt.1 hK)
    · by_cases h : (⟨2 * K - 1 - j, by omega⟩ : Fin K).val < k.val
      · simp only [h, ↓reduceDIte]
        refine PolySmooth.mul ?_ (polySmooth_rd _)
        have hkj : (k : ℕ) ≤ j := by omega
        simpa only [rd_row hkj] using ((hφ k).pdv _).comp_restr hkj
      · simpa only [h, ↓reduceDIte] using polySmooth_const (k := j) 0
  · have : φB K φ ψ j = fun _ => 0 := funext fun u => by simp [φB, hK, h2]
    rw [this]
    exact polySmooth_const 0

theorem rd_gvarsT_mono {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {j j' a : ℕ}
    (h : j ≤ j') (ha : a < j) (W : Idx M n → ℝ) (i : Fin n) :
    rd (gvarsT mat tr σ φ n j' W i) a = rd (gvarsT mat tr σ φ n j W i) a := by
  simp only [rd, ha, ha.trans_le h, ↓reduceDIte]
  exact gvarsT_castLE h W i ⟨a, ha⟩

theorem gvarsTB_eq (hk : k ≤ K) :
    gvarsT (matB K mat) (trB K tr) (σB K σ) (φB K φ ψ) n k = gvarsT mat tr σ φ n k := by
  refine gvarsT_congr fun s hs => ?_
  have hsK : s < K := hs.trans_le hk
  exact ⟨by simp [matB, hsK], by simp [trB, hsK], by simp [σB, hsK], funext fun u => by simp [φB, hsK]⟩

/-- A prefix of a row of the backprogram, read through `rd`, is the same prefix of the program. -/
theorem row_gvarsTB {a j : ℕ} (ha : a ≤ K) (hj : a ≤ j) (W : Idx M n → ℝ) (i : Fin n) :
    (fun x : Fin a => rd (gvarsT (matB K mat) (trB K tr) (σB K σ) (φB K φ ψ) n j W i) x)
      = gvarsT mat tr σ φ n a W i := by
  rw [rd_row hj]
  funext x
  rw [restr, gvarsT_castLE, gvarsTB_eq ha]

theorem matB_bwd (s : Fin K) : matB K mat (2 * K - 1 - s) = mat s := by
  simp only [matB, show ¬(2 * K - 1 - s : ℕ) < K by omega, ↓reduceIte]
  congr 1
  omega

theorem trB_bwd (s : Fin K) : trB K tr (2 * K - 1 - s) = !tr s := by
  simp only [trB, show ¬(2 * K - 1 - s : ℕ) < K by omega, ↓reduceIte]
  congr 2
  omega

theorem σB_bwd (s : Fin K) : σB K σ (2 * K - 1 - s) = σ s := by
  simp only [σB, show ¬(2 * K - 1 - s : ℕ) < K by omega, ↓reduceIte]
  congr 1
  omega

theorem φB_bwd (s : Fin K) {j : ℕ} (hj : j = 2 * K - 1 - s) (u : Fin j → ℝ) : φB K φ ψ j u = bwdIn K φ ψ s u := by
  subst hj
  simp only [φB, show ¬(2 * K - 1 - s : ℕ) < K by omega, show 2 * K - 1 - s < 2 * K by omega, ↓reduceDIte]
  congr 2
  omega

/-- F2(b): the backward variable is the transposed use of the adjoint inputs. -/
theorem vB_eq (s : Fin K) (W : Idx M n → ℝ) (i : Fin n) :
    vB K mat tr σ φ ψ n s W i = σ s / Real.sqrt n *
      ∑ β, W (entryT mat tr s β i) * uBar K mat tr σ φ ψ n s W β := by
  have hj : 2 * K - 1 - s + 1 ≤ 2 * K := by omega
  have h1 := gvarsT_castLE (mat := matB K mat) (tr := trB K tr) (σ := σB K σ) (φ := φB K φ ψ) hj W i
    (Fin.last (2 * K - 1 - s))
  rw [vB, rd]
  simp only [show 2 * K - 1 - s < 2 * K by omega, ↓reduceDIte]
  refine h1.trans ?_
  rw [gvarsT_last, σB_bwd]
  congr 1
  refine Finset.sum_congr rfl fun β _ => ?_
  by_cases ht : tr s <;> simp [entryT, matB_bwd, trB_bwd, ht, uBar]

/-- F2(c): the adjoint input is ∂ψ/∂g^s plus the later uses of g^s weighted by their backward variables. -/
theorem uBar_eq (s : Fin K) (W : Idx M n → ℝ) (i : Fin n) :
    uBar K mat tr σ φ ψ n s W i = pdv ψ s (gvarsT mat tr σ φ n K W i) + ∑ k : Fin K,
      if h : s.val < k.val then pdv (φ k) ⟨s, h⟩ (gvarsT mat tr σ φ n k W i) * vB K mat tr σ φ ψ n k W i
      else 0 := by
  rw [uBar, φB_bwd s rfl, bwdIn, row_gvarsTB le_rfl (by omega)]
  congr 1
  refine Finset.sum_congr rfl fun k _ => ?_
  by_cases h : s.val < k.val
  · simp only [h, ↓reduceDIte]
    rw [row_gvarsTB k.2.le (by omega), vB, rd_gvarsT_mono (j := 2 * K - 1 - s) (j' := 2 * K) (by omega) (by omega)]
  · simp only [h, ↓reduceDIte]

end TensorEngine.Programs.Univ
