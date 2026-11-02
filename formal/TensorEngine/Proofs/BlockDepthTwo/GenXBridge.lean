/- Exact forward execution by GenX; this does not invoke a training-program limit theorem. -/
import TensorEngine.Proofs.BlockDepthTwo.Causal
import TensorEngine.Proofs.BlockDepthTwo.Gradient
import TensorEngine.Proofs.Programs.General.X.MlpNet

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Finset Programs

variable {n L : ℕ}

def programRead {k : ℕ} (G : Fin n → Fin k → ℝ) (j : ℕ) (i : Fin n) : ℝ :=
  if h : j < k then G i ⟨j, h⟩ else 0

/-- Two instructions per block: A reads the residual stream, then B reads A's output. -/
def forwardInput (c : ℝ) (u : ∀ n, Vec n) : GenX.InMap := fun {n} k G i =>
  if k % 2 = 0 then u n i + c * ∑ j ∈ range (k / 2), programRead G (2 * j + 1) i
  else programRead G (k - 1) i

lemma forwardInput_meas (c : ℝ) (u : ∀ n, Vec n) : GenX.Meas (forwardInput c u) := by
  intro n k
  apply Measurable.of_eval
  intro i
  have hr (j : ℕ) : Measurable fun G : Fin n → Fin k → ℝ => programRead G j i := by
    unfold programRead
    split_ifs <;> fun_prop
  dsimp only [forwardInput]
  split_ifs
  · exact measurable_const.add ((Finset.measurable_sum _ fun j _ => hr (2 * j + 1)).const_mul c)
  · exact hr (k - 1)

def forwardMat (L : ℕ) (hL : 0 < L) (k : ℕ) : Fin (2 * L) :=
  ⟨k % (2 * L), Nat.mod_lt _ (by omega)⟩

def forwardG (c : ℝ) (u : ∀ n, Vec n) (L : ℕ) (hL : 0 < L) (W : Idx (2 * L) n → ℝ)
    (K : ℕ) : Fin n → Fin K → ℝ :=
  GenX.gvarsT (forwardMat L hL) (fun _ => false) (forwardInput c u) n K W

lemma programRead_restrict (c : ℝ) (u : ∀ n, Vec n) (hL : 0 < L) (W : Idx (2 * L) n → ℝ)
    {k K j : ℕ} (hk : k ≤ K) (hj : j < k) (i : Fin n) :
    programRead (forwardG c u L hL W k) j i = programRead (forwardG c u L hL W K) j i := by
  simp only [programRead, dite_eq_left hj, dite_eq_left (hj.trans_le hk)]
  exact (congrFun (congrFun (GenX.gvarsT_restrict (forwardMat L hL) (fun _ => false)
    (forwardInput c u) W hk) i) ⟨j, hj⟩).symm

lemma forward_input_full (c : ℝ) (u : ∀ n, Vec n) (hL : 0 < L) (W : Idx (2 * L) n → ℝ)
    {k K : ℕ} (hk : k ≤ K) (i : Fin n) :
    GenX.xin (forwardInput c u) (forwardG c u L hL W k) k i =
      if k % 2 = 0 then u n i + c * ∑ j ∈ range (k / 2),
        programRead (forwardG c u L hL W K) (2 * j + 1) i
      else programRead (forwardG c u L hL W K) (k - 1) i := by
  simp only [GenX.xin, dite_eq_left le_rfl, Fin.castLE_refl, forwardInput]
  split_ifs with he
  · congr 2
    apply sum_congr rfl
    intro j hj
    exact programRead_restrict c u hL W hk (by simp only [mem_range] at hj; omega) i
  · exact programRead_restrict c u hL W hk (by omega) i

lemma program_col (c : ℝ) (u : ∀ n, Vec n) (hL : 0 < L) (W : Idx (2 * L) n → ℝ)
    {k : ℕ} (hk : k < 2 * L) :
    (fun i => programRead (forwardG c u L hL W (2 * L)) k i) =
      mv (fun i j => W (⟨k, hk⟩, i, j) / Real.sqrt n)
        (GenX.xin (forwardInput c u) (forwardG c u L hL W k) k) := by
  funext i
  simp only [programRead, dite_eq_left hk, forwardG]
  rw [GenX.gvarsT_col (forwardMat L hL) (fun _ => false) (forwardInput c u) W hk i]
  simp only [Bool.false_eq_true, ↓reduceIte, Ops.linear_apply, forwardMat, Nat.mod_eq_of_lt hk,
    blk, mv, div_eq_mul_inv, one_mul, Finset.sum_mul]
  exact sum_congr rfl fun j _ => by ring

/-- All initial stream values are row functions of the actual GenX execution. -/
theorem netX_eq_GenX (c : ℝ) (u : ∀ n, Vec n) (hL : 0 < L) (W : Idx (2 * L) n → ℝ) :
    ∀ l ≤ L, netX c (gaussA W) (gaussB W) (u n) l =
      fun i => u n i + c * ∑ j ∈ range l, programRead (forwardG c u L hL W (2 * L)) (2 * j + 1) i
  | 0, _ => by simp [netX, stack]
  | l + 1, hl => by
    have hla : 2 * l < 2 * L := by omega
    have hlb : 2 * l + 1 < 2 * L := by omega
    have hx : GenX.xin (forwardInput c u) (forwardG c u L hL W (2 * l)) (2 * l) =
        netX c (gaussA W) (gaussB W) (u n) l := by
      funext i
      rw [forward_input_full c u hL W hla.le i, netX_eq_GenX c u hL W l (by omega)]
      simp
    have ha : (fun i => programRead (forwardG c u L hL W (2 * L)) (2 * l) i) =
        mv (gaussA W l) (netX c (gaussA W) (gaussB W) (u n) l) := by
      rw [program_col c u hL W hla, hx]
      congr 1
      ext i j
      simp [gaussA, DepthRay.wOf, hla, blk]
    have hy : GenX.xin (forwardInput c u) (forwardG c u L hL W (2 * l + 1)) (2 * l + 1) =
        fun i => programRead (forwardG c u L hL W (2 * L)) (2 * l) i := by
      funext i
      rw [forward_input_full c u hL W hlb.le i]
      simp
    have hb : (fun i => programRead (forwardG c u L hL W (2 * L)) (2 * l + 1) i) =
        branch (gaussA W l) (gaussB W l) (netX c (gaussA W) (gaussB W) (u n) l) := by
      rw [program_col c u hL W hlb, hy, ha]
      unfold branch
      congr 1
      ext i j
      simp [gaussB, DepthRay.wOf, hlb, blk]
    rw [netX_succ, block_eq, netX_eq_GenX c u hL W l (by omega)]
    funext i
    rw [sum_range_succ]
    have hbi := congrFun hb i
    rw [netX_eq_GenX c u hL W l (by omega)] at hbi
    rw [hbi]
    ring

/-- Encode arbitrary effective matrices in GenX's raw-matrix coordinates. -/
def programWeights (A B : ℕ → Mat n) : Idx (2 * L) n → ℝ := fun p =>
  Real.sqrt n * if (p.1 : ℕ) % 2 = 0 then A ((p.1 : ℕ) / 2) p.2.1 p.2.2
    else B ((p.1 : ℕ) / 2) p.2.1 p.2.2

lemma gaussA_programWeights (hn : 0 < n) (A B : ℕ → Mat n) {l : ℕ} (hl : l < L) :
    gaussA (programWeights (L := L) A B) l = A l := by
  have hs : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.2 hn)).ne'
  ext i j
  simp [gaussA, DepthRay.wOf, show 2 * l < 2 * L by omega, blk, programWeights, hs]

lemma gaussB_programWeights (hn : 0 < n) (A B : ℕ → Mat n) {l : ℕ} (hl : l < L) :
    gaussB (programWeights (L := L) A B) l = B l := by
  have hs : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.2 hn)).ne'
  ext i j
  simp [gaussB, DepthRay.wOf, show 2 * l + 1 < 2 * L by omega, blk, programWeights, hs,
    show (2 * l + 1) / 2 = l by omega]

/-- The executor equality also applies to matrices after training, without a Gaussian-law assertion. -/
theorem normalized_netX_eq_GenX (hn : 0 < n) (c : ℝ) (u : ∀ n, Vec n) (hL : 0 < L)
    (A B : ℕ → Mat n) {l : ℕ} (hl : l ≤ L) :
    netX c A B (u n) l = fun i => u n i + c * ∑ j ∈ range l,
      programRead (forwardG c u L hL (programWeights A B) (2 * L)) (2 * j + 1) i := by
  calc
    netX c A B (u n) l = netX c (gaussA (programWeights (L := L) A B))
        (gaussB (programWeights (L := L) A B)) (u n) l := by
        apply netX_congr
        intro k hk
        exact ⟨(gaussA_programWeights hn A B (hk.trans_le hl)).symm,
          (gaussB_programWeights hn A B (hk.trans_le hl)).symm⟩
    _ = _ := netX_eq_GenX c u hL (programWeights A B) l hl

/-- Forward evaluation after the explicit hidden-matrix SGD update is a GenX execution.
    The updated weights are inputs here; this is not a Tensor Program for computing the training step. -/
theorem trained_eq_GenX (hn : 0 < n) (c η χ : ℝ) (u : ∀ n, Vec n) (hL : 0 < L)
    (A B : ℕ → Mat n) (v : Vec n) :
    let A' := fun l i j => A l i j - η * gradA c χ (B l) (netX c A B (u n) l)
      (downstream c L A B v l) i j
    let B' := fun l i j => B l i j - η * gradB c χ (A l) (netX c A B (u n) l)
      (downstream c L A B v l) i j
    trained c (η * c) χ L A B (u n) v L = fun i => u n i + c * ∑ j ∈ range L,
      programRead (forwardG c u L hL (programWeights A' B') (2 * L)) (2 * j + 1) i := by
  dsimp only
  rw [trained_eq_sgd]
  exact normalized_netX_eq_GenX hn c u hL _ _ le_rfl

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.netX_eq_GenX
#print axioms TensorEngine.BlockDepthTwo.trained_eq_GenX
